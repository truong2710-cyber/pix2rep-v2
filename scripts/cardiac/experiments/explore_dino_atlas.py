"""EXPLORATORY: atlas registration with MERGED features = Pix2Rep dense features (sharp localisation, equivariant) +
frozen DINO patch features (semantic, robust). Similarity used by the registration is the cosine of the concatenation
[wp * f_pix , wd * f_dino] (each part L2-normalised first). Training-free. Tuning is done on the VALIDATION patients
(--split validation), the official test set is only used for the final number.

usage: python -m scripts.cardiac.experiments.explore_dino_atlas --backbone pretrain_CAMUS_fovfull_cap512 --pct 1 --seed 42 \
       --split validation --max_test 40 --wp 1 --wd 1 --dino facebook/dinov2-base --overrides <cap512 overrides>
"""
import argparse, json, os, time
import torch
import torch.nn.functional as F
import monai.metrics
from einops import rearrange
from lightning import seed_everything
from loguru import logger

from pix2repv2.data import camus
from pix2repv2.data.acdc import build_patch_loader
from pix2repv2.data.camus import CAMUSSupervisedEval
from pix2repv2.finetuning_module import Pix2Repv2FinetuningModule
from pix2repv2.utils import utils
from pix2repv2.utils.utils import Config
from scripts.cardiac.experiments.explore_atlas_reg import register

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@torch.no_grad()
def dino_map(dino, x, A, B, scale=2.0):
    """x: (1,1,A,B) in [0,1] -> L2-normalised DINO patch features resampled to (1,Fd,A,B)."""
    ps = dino.config.patch_size  # 14 (DINOv2) or 16 (DINOv3)
    skip = 1 + int(getattr(dino.config, "num_register_tokens", 0) or 0)  # CLS + register tokens (DINOv3)
    h, w = int(round(A * scale / ps)) * ps, int(round(B * scale / ps)) * ps
    xi = F.interpolate(x.expand(1, 3, A, B), size=(h, w), mode="bilinear", align_corners=False)
    xi = (xi - MEAN.to(x.device)) / STD.to(x.device)
    tok = dino(pixel_values=xi).last_hidden_state[:, skip:]  # 1, hp*wp, Fd
    f = rearrange(tok, "1 (h w) c -> 1 c h w", h=h // ps, w=w // ps)
    return F.normalize(F.interpolate(f.float(), size=(A, B), mode="bilinear", align_corners=True), dim=1)


@torch.no_grad()
def merged(backbone, dino, img, device, wp, wd):
    x = rearrange(img, "C W H D -> D C W H").to(device)
    A, B = x.shape[2:]
    parts = []
    if wp > 0:
        parts.append(wp * F.normalize(backbone(x).float(), dim=1))
    if wd > 0:
        parts.append(wd * dino_map(dino, x, A, B))
    return F.normalize(torch.cat(parts, 1), dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True); ap.add_argument("--ckpt_name", default="best")
    ap.add_argument("--pct", type=float, required=True); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", default="validation"); ap.add_argument("--max_test", type=int, default=0)
    ap.add_argument("--wp", type=float, default=1.0); ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--dino", default="facebook/dinov2-base")
    ap.add_argument("--K", type=int, default=5); ap.add_argument("--steps_aff", type=int, default=60)
    ap.add_argument("--steps_def", type=int, default=200); ap.add_argument("--ctrl", type=int, default=24)
    ap.add_argument("--lam", type=float, default=5.0); ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--out", default="output/explore_dino_atlas"); ap.add_argument("--tag", default="")
    ap.add_argument("--overrides", nargs="*", default=[])
    a = ap.parse_args()
    cfg = Config(overrides=[f"finetuning.num_patients={a.pct:g}", f"data.random_seed={a.seed}"] + a.overrides).cfg
    seed_everything(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = f"output/lightning_logs/pretraining/cardiac/{a.backbone}/checkpoints/{a.ckpt_name}.ckpt"
    model = Pix2Repv2FinetuningModule.load_from_checkpoint(path, cfg=cfg, strict=False)
    backbone = model.backbone.eval().to(device)
    dino = None
    if a.wd > 0:
        from transformers import AutoModel
        dino = AutoModel.from_pretrained(a.dino).eval().to(device)
    for m in (backbone, dino):
        if m is not None:
            for p in m.parameters():
                p.requires_grad_(False)
    n_classes = cfg.finetuning.n_classes
    selected = camus.select_nested_patient_ids(cfg)
    atlas_ds = CAMUSSupervisedEval(cfg=cfg, is_resampled=True, split="training", selected_patients=selected)
    atlas_f, atlas_y, atlas_d = [], [], []
    t0 = time.time()
    for i in range(len(atlas_ds)):
        img, gt, iid, osp, aso = atlas_ds[i]
        f = merged(backbone, dino, img, device, a.wp, a.wd)
        oh = F.one_hot(gt[0, :, :, 0].long().clamp(0, n_classes - 1), n_classes).permute(2, 0, 1).float()[None]
        atlas_f.append(f.half()); atlas_y.append(F.interpolate(oh, size=f.shape[2:], mode="bilinear", align_corners=True).to(device).half())
        atlas_d.append(F.normalize(f.mean((2, 3)), dim=1))
    atlas_d = torch.cat(atlas_d)
    logger.info(f"{len(atlas_f)} atlases, feat dim {atlas_f[0].shape[1]} ({time.time()-t0:.0f}s)")

    loader = build_patch_loader(CAMUSSupervisedEval(cfg=cfg, is_resampled=True, split=a.split), batch_size=1, shuffle=False)
    names = ["top1", "fuse"]
    dice = {h: monai.metrics.DiceMetric(include_background=False, reduction="mean", num_classes=n_classes) for h in names}
    pcd = {h: monai.metrics.DiceMetric(include_background=False, reduction="mean_batch", num_classes=n_classes) for h in names}
    n = 0
    for i, (imgs, masks, pid, orig_spacing, actual_spacing_out) in enumerate(loader):
        if a.max_test and i >= a.max_test:
            break
        with torch.no_grad():
            ft = merged(backbone, dino, imgs[0], device, a.wp, a.wd)
            order = (atlas_d @ F.normalize(ft.mean((2, 3)), dim=1).T).squeeze(1).topk(min(a.K, len(atlas_f))).indices.tolist()
        probs, sims = [], []
        for k in order:
            g, s = register(ft, atlas_f[k].float(), a.steps_aff, a.steps_def, a.ctrl, a.lam)
            with torch.no_grad():
                probs.append(F.grid_sample(atlas_y[k].float(), g, mode="bilinear", padding_mode="border", align_corners=True))
            sims.append(s)
        with torch.no_grad():
            w = torch.softmax(torch.tensor(sims, device=device) / a.tau, 0)
            fused = sum(wi * p for wi, p in zip(w, probs))
            best = probs[int(torch.tensor(sims).argmax())]
            sw, sh, sd = (orig_spacing[j].item() for j in range(3))
            aso = tuple(actual_spacing_out[j].item() for j in range(3))
            m = masks.int().to(device)
            for h, pr in (("top1", best), ("fuse", fused)):
                prob, _ = utils.resample(rearrange(pr[0], "C W H -> C W H 1"), spacing_in=aso, spacing_out=(sw, sh, sd), mode="bicubic")
                pred = torch.argmax(prob, dim=0, keepdim=True).unsqueeze(0)
                dice[h](pred, m); pcd[h](pred, m)
        n += 1
        if n % 10 == 0:
            logger.info(f"{n} imgs, fuse {float(dice['fuse'].aggregate())*100:.1f} ({time.time()-t0:.0f}s)")
    res = {"backbone": a.backbone, "pct": a.pct, "seed": a.seed, "split": a.split, "n_eval": n, "wp": a.wp, "wd": a.wd,
           "dino": a.dino, "K": a.K, "ctrl": a.ctrl, "steps_def": a.steps_def, "lam": a.lam}
    for h in names:
        res[h] = {"mean_dice": float(dice[h].aggregate().item()), "per_class": [float(x) for x in pcd[h].aggregate()]}
        logger.info(f"{h}: mean Dice {res[h]['mean_dice']*100:.1f} per class {[round(x*100,1) for x in res[h]['per_class']]}")
    os.makedirs(a.out, exist_ok=True)
    fn = f"{a.out}/{a.split}_{a.backbone}_{a.pct:g}pct_seed{a.seed}_wp{a.wp:g}_wd{a.wd:g}{a.tag}.json"
    json.dump(res, open(fn, "w"), indent=1)
    logger.info(f"saved {fn} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
