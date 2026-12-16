"""EXPLORATORY: training-free segmentation by dense feature matching (no gradient step at all).

The pretraining objective makes the pixel features equivariant to spatial transforms, i.e. good for
dense correspondence. So: take the FROZEN pretrained backbone, embed the labelled images, keep a bank
of labelled pixel features, and label every test pixel by similarity to that bank.
Heads: `proto` (cosine to the class-mean feature) and `knn` (mean of the top-k cosine similarities per class).
Evaluation = the official test loader, same resampling / Dice code as evaluate_pix2repv2.py (no post-processing).

usage: python -m scripts.cardiac.experiments.explore_knn_seg --backbone pretrain_CAMUS_fovfull_cap512 \
          --pct 1 --seed 42 --overrides pretraining.backbone.params.max_channels=512 ... [--max_test N] [--cap N]
"""
import argparse, json, os, time
import numpy as np
import torch
import monai.metrics
from scipy.ndimage import binary_fill_holes
from einops import rearrange
from lightning import seed_everything
from loguru import logger

from pix2repv2.data import camus
from pix2repv2.data.acdc import build_patch_loader
from pix2repv2.data.camus import CAMUSPatchSupervised, CAMUSSupervisedEval
from pix2repv2.finetuning_module import Pix2Repv2FinetuningModule
from pix2repv2.utils import utils
from pix2repv2.utils.utils import Config


def cone_mask(imgs):  # (B,1,W,H) -> (B,W,H) bool: ultrasound sector (outside is exactly 0; holes filled)
    v = imgs[:, 0]  # outside the sector = the image's constant minimum (0 at test, a per-image constant in training crops)
    x = (v > v.flatten(1).min(1).values[:, None, None] + 1e-2).cpu().numpy()
    return torch.from_numpy(np.stack([binary_fill_holes(m) for m in x])).to(imgs.device)


CONE_CH = False  # --cone_channel: the sector comes from the data.camus.mask_channel input channel (needed with fill_outside)


def split_cone(imgs):  # (B,C,W,H) -> image channels, cone (B,W,H) bool
    if not CONE_CH:
        return imgs, cone_mask(imgs)
    from scipy.ndimage import binary_dilation
    m = (imgs[:, -1] > 0.5).cpu().numpy()  # sector mask eroded by 2 px in _apply_fill: dilate back, fill holes
    m = np.stack([binary_fill_holes(binary_dilation(x, iterations=2)) for x in m])
    return imgs[:, :-1], torch.from_numpy(m).to(imgs.device)


def norm_feats(f):  # (B,F,W,H) -> (B,F,W,H) L2-normalised over F
    return torch.nn.functional.normalize(f.float(), dim=1)


@torch.no_grad()
def build_bank(backbone, ds, device, draws, cap, n_classes, seed, incone=False):
    g = torch.Generator().manual_seed(seed)
    per = [[] for _ in range(n_classes)]
    for _ in range(draws):
        loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
        for batch in loader:
            imgs, masks = batch[0], batch[1]
            imgs = rearrange(imgs, "B C W H 1 -> B C W H").to(device)
            masks = rearrange(masks, "B C W H 1 -> B C W H").long().to(device)
            imgs, cone = split_cone(imgs)
            f = norm_feats(backbone(imgs))  # B,F,W,H
            f = rearrange(f, "B F W H -> (B W H) F")
            m = masks.reshape(-1)
            if incone:  # background pixels outside the sector are left out of the bank (label -1)
                m = torch.where(cone.reshape(-1) | (m != 0), m, torch.full_like(m, -1))
            for c in range(n_classes):
                idx = (m == c).nonzero(as_tuple=True)[0]
                if len(idx):
                    idx = idx[torch.randperm(len(idx), generator=g)[:4000].to(idx.device)]
                    per[c].append(f[idx].half())
    bank = []
    for c in range(n_classes):
        b = torch.cat(per[c]) if per[c] else torch.zeros(1, f.shape[1], device=device, dtype=torch.half)
        if len(b) > cap:
            b = b[torch.randperm(len(b), generator=g)[:cap].to(b.device)]
        bank.append(b)
    return bank


@torch.no_grad()
def classify(feats, bank, head, k, temp):
    """feats: (D,F,W,H) normalised -> scores (D,C,W,H)"""
    D, F_, W, H = feats.shape
    x = rearrange(feats, "D F W H -> (D W H) F").half()
    if head == "proto":
        P = torch.stack([torch.nn.functional.normalize(b.float().mean(0), dim=0) for b in bank]).half()  # C,F
        s = x @ P.T
    else:
        cols = []
        for b in bank:
            best = []
            for i in range(0, len(x), 16384):
                sim = x[i:i + 16384] @ b.T
                best.append(sim.topk(min(k, sim.shape[1]), dim=1).values.float().mean(1))
            cols.append(torch.cat(best))
        s = torch.stack(cols, 1)
    s = rearrange(s, "(D W H) C -> D C W H", D=D, W=W, H=H)
    return s.float() * temp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True); ap.add_argument("--ckpt_name", default="best")
    ap.add_argument("--pct", type=float, required=True); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--heads", default="proto,knn"); ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--cap", type=int, default=20000); ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--max_test", type=int, default=0); ap.add_argument("--temp", type=float, default=30.0)
    ap.add_argument("--out", default="output/explore_knn")
    ap.add_argument("--incone", action="store_true", help="bank without outside-sector background; test pixels outside the sector -> background")
    ap.add_argument("--overrides", nargs="*", default=[])
    # EXPLORATORY retrieval-augmented inference: fuse the kNN in-context probabilities with a fine-tuned model's
    # probabilities in the original image space, p = (1-w) p_ft + w p_knn, for several w (pick w on --split validation)
    ap.add_argument("--fuse_ft", default="", help="fine-tuning exp name (best.ckpt restored from HF if missing)")
    ap.add_argument("--fuse_overrides", nargs="*", default=[], help="config overrides of the fine-tuned model")
    ap.add_argument("--fuse_w", default="0,0.1,0.2,0.3,0.4,0.5,0.6")
    ap.add_argument("--split", default="testing")
    ap.add_argument("--cone_channel", action="store_true", help="sector from the mask channel (use with data.camus.mask_channel=true, e.g. with fill_outside)")
    a = ap.parse_args()
    global CONE_CH
    CONE_CH = a.cone_channel
    cfg = Config(overrides=[f"finetuning.num_patients={a.pct:g}", f"data.random_seed={a.seed}"] + a.overrides).cfg
    seed_everything(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = f"output/lightning_logs/pretraining/cardiac/{a.backbone}/checkpoints/{a.ckpt_name}.ckpt"
    model = Pix2Repv2FinetuningModule.load_from_checkpoint(path, cfg=cfg, strict=False)
    backbone = model.backbone.eval().to(device)
    n_classes = cfg.finetuning.n_classes

    selected = camus.select_nested_patient_ids(cfg)
    ds = CAMUSPatchSupervised(cfg=cfg, is_resampled=True, apply_augmentations=False, apply_elastic_transform=False,
                              selected_patients=selected, split="training")
    t0 = time.time()
    bank = build_bank(backbone, ds, device, a.draws, a.cap, n_classes, a.seed, incone=a.incone)
    logger.info(f"bank built in {time.time()-t0:.0f}s: {[len(b) for b in bank]} px/class from {len(ds)} labelled images ({len(selected)} patients)")

    test_ds = CAMUSSupervisedEval(cfg=cfg, is_resampled=True, split=a.split)
    loader = build_patch_loader(test_ds, batch_size=1, shuffle=False)
    heads = a.heads.split(",")
    ft, ft_iter, ws = None, None, []
    if a.fuse_ft:
        ck = f"output/lightning_logs/finetuning/cardiac/{a.fuse_ft}/checkpoints/best.ckpt"
        if not os.path.exists(ck):
            import subprocess, sys
            subprocess.run([sys.executable, "scripts/cardiac/experiments/hf_restore.py", a.fuse_ft], check=True)
        ft_cfg = Config(overrides=[f"data.random_seed={a.seed}"] + a.fuse_overrides).cfg
        ft = Pix2Repv2FinetuningModule.load_from_checkpoint(ck, cfg=ft_cfg, strict=True).eval().to(device)
        ft_ds = CAMUSSupervisedEval(cfg=ft_cfg, is_resampled=True, split=a.split)
        assert [len(test_ds)] == [len(ft_ds)]
        ft_iter = iter(build_patch_loader(ft_ds, batch_size=1, shuffle=False))
        ws = [float(x) for x in a.fuse_w.split(",")]
        heads = ["knn"]
        fdice = {w: monai.metrics.DiceMetric(include_background=False, reduction="mean", num_classes=n_classes) for w in ws}
        fpcd = {w: monai.metrics.DiceMetric(include_background=False, reduction="mean_batch", num_classes=n_classes) for w in ws}
    dice = {h: monai.metrics.DiceMetric(include_background=False, reduction="mean", num_classes=n_classes) for h in heads}
    pcd = {h: monai.metrics.DiceMetric(include_background=False, reduction="mean_batch", num_classes=n_classes) for h in heads}
    n = 0
    with torch.no_grad():
        for i, (imgs, masks, pid, orig_spacing, actual_spacing_out) in enumerate(loader):
            if a.max_test and i >= a.max_test:
                break
            imgs = rearrange(imgs, "1 C W H D -> D C W H").to(device)
            imgs, cone = split_cone(imgs)
            feats = norm_feats(backbone(imgs))
            sw, sh, sd = (orig_spacing[j].item() for j in range(3))
            aso = tuple(actual_spacing_out[j].item() for j in range(3))
            masks = masks.int().to(device)
            for h in heads:
                logits = classify(feats, bank, h, a.k, a.temp)
                if a.incone:  # outside the sector is always background
                    out = ~cone[:, None]
                    logits = torch.where(out, torch.full_like(logits, -1e4), logits)
                    logits[:, 0][out[:, 0]] = 1e4
                logits = rearrange(logits, "D C W H -> C W H D")
                softmax = torch.nn.Softmax(dim=0)(logits)
                softmax, _ = utils.resample(softmax, spacing_in=aso, spacing_out=(sw, sh, sd), mode="bicubic")
                pred = torch.argmax(softmax, dim=0, keepdim=True).unsqueeze(0)
                assert pred.shape == masks.shape, (pred.shape, masks.shape)
                dice[h](pred, masks); pcd[h](pred, masks)
                if ft is not None:
                    fimgs, fmasks, _, fos, faso = next(ft_iter)
                    assert torch.equal(fmasks.int().to(device), masks), "fine-tune / kNN test order mismatch"
                    fimgs = rearrange(fimgs, "1 C W H D -> D C W H").to(device)
                    fl = rearrange(ft(fimgs), "D C W H -> C W H D")
                    fsm, _ = utils.resample(torch.softmax(fl.float(), 0), spacing_in=tuple(faso[j].item() for j in range(3)),
                                            spacing_out=(sw, sh, sd), mode="bicubic")
                    for w in ws:
                        fp = torch.argmax((1 - w) * fsm + w * softmax, dim=0, keepdim=True).unsqueeze(0)
                        fdice[w](fp, masks); fpcd[w](fp, masks)
            n += 1
    res = {"backbone": a.backbone, "pct": a.pct, "seed": a.seed, "n_labelled_images": len(ds), "n_test": n,
           "k": a.k, "cap": a.cap, "incone": a.incone, "cone_channel": a.cone_channel, "draws": a.draws, "bank_px_per_class": [len(b) for b in bank]}
    for h in heads:
        res[h] = {"mean_dice": float(dice[h].aggregate().item()), "per_class": [float(x) for x in pcd[h].aggregate()]}
        logger.info(f"{h}: mean Dice {res[h]['mean_dice']*100:.1f}  per class {[round(x*100,1) for x in res[h]['per_class']]}")
    if ft is not None:
        res["fuse_ft"] = a.fuse_ft; res["split"] = a.split
        res["fusion"] = {str(w): {"mean_dice": float(fdice[w].aggregate().item()), "per_class": [float(x) for x in fpcd[w].aggregate()]} for w in ws}
        logger.info("fusion: " + "  ".join(f"w={w}: {res['fusion'][str(w)]['mean_dice']*100:.2f}" for w in ws))
    os.makedirs(a.out, exist_ok=True)
    fn = f"{a.out}/{a.backbone}_{a.pct:g}pct_seed{a.seed}" + (f"_{a.split}" if a.split != "testing" else "") + ".json"
    json.dump(res, open(fn, "w"), indent=1)
    logger.info(f"saved {fn} ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
