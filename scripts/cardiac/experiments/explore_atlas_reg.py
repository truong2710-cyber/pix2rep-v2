"""EXPLORATORY: training-free segmentation by REGISTERING the labelled images onto the test image with the pretrained features.

The pixel-wise Barlow Twins objective makes the features equivariant to spatial transforms, so they should be a good
similarity for dense correspondence. Per-pixel nearest-neighbour matching (explore_knn_seg.py) ignores anatomy and
reaches ~72-75 Dice. Here instead, for every test image, the K most similar labelled images ("atlases") are warped onto it
by optimising an affine + smooth non-rigid displacement field that maximises the cosine similarity between the test
feature map and the warped atlas feature map. The atlas label maps are warped with the same field and fused.
No network weight is ever trained; only the transform (a few hundred numbers) is optimised per test image.

usage: python -m scripts.cardiac.experiments.explore_atlas_reg --backbone pretrain_CAMUS_fovfull_cap512 --pct 1 --seed 42 \
          --overrides pretraining.backbone.params.max_channels=512 pretraining.backbone.params.out_channels_repr=512 [--max_test N]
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


def feats_of(backbone, img, device):
    x = rearrange(img, "C W H D -> D C W H").to(device)
    return F.normalize(backbone(x).float(), dim=1)  # 1,F,A,B


def register(ft, fa, steps_aff, steps_def, ctrl, lam, lr=0.02):
    """Optimise theta (affine) then theta + residual field so that warp(fa) matches ft. Returns grid, final mean cosine."""
    A, B = ft.shape[2:]
    dev = ft.device
    theta = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]], device=dev).unsqueeze(0).requires_grad_(True)
    disp = torch.zeros(1, 2, ctrl, ctrl, device=dev, requires_grad=True)

    def grid_of():
        g = F.affine_grid(theta, (1, 1, A, B), align_corners=True)  # 1,A,B,2 (x,y)
        d = F.interpolate(disp, size=(A, B), mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
        return g + d

    def sim_of(g):
        w = F.grid_sample(fa, g, mode="bilinear", padding_mode="border", align_corners=True)
        return (ft * w).sum(1).mean()

    opt = torch.optim.Adam([theta], lr=lr * 0.5)
    for _ in range(steps_aff):
        opt.zero_grad(); loss = -sim_of(grid_of()); loss.backward(); opt.step()
    opt = torch.optim.Adam([theta, disp], lr=lr)
    for _ in range(steps_def):
        opt.zero_grad()
        smooth = (disp[:, :, 1:] - disp[:, :, :-1]).pow(2).mean() + (disp[:, :, :, 1:] - disp[:, :, :, :-1]).pow(2).mean()
        loss = -sim_of(grid_of()) + lam * smooth + 0.1 * lam * disp.pow(2).mean()
        loss.backward(); opt.step()
    with torch.no_grad():
        g = grid_of()
        return g, float(sim_of(g))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True); ap.add_argument("--ckpt_name", default="best")
    ap.add_argument("--pct", type=float, required=True); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--K", type=int, default=5); ap.add_argument("--steps_aff", type=int, default=60)
    ap.add_argument("--steps_def", type=int, default=100); ap.add_argument("--ctrl", type=int, default=12)
    ap.add_argument("--lam", type=float, default=50.0); ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--max_test", type=int, default=0)
    ap.add_argument("--out", default="output/explore_atlas")
    ap.add_argument("--overrides", nargs="*", default=[])
    a = ap.parse_args()
    cfg = Config(overrides=[f"finetuning.num_patients={a.pct:g}", f"data.random_seed={a.seed}"] + a.overrides).cfg
    seed_everything(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = f"output/lightning_logs/pretraining/cardiac/{a.backbone}/checkpoints/{a.ckpt_name}.ckpt"
    model = Pix2Repv2FinetuningModule.load_from_checkpoint(path, cfg=cfg, strict=False)
    backbone = model.backbone.eval().to(device)
    for p in backbone.parameters():
        p.requires_grad_(False)
    n_classes = cfg.finetuning.n_classes
    selected = camus.select_nested_patient_ids(cfg)

    # ---- atlas bank: full labelled images at model resolution (features + one-hot labels)
    atlas_ds = CAMUSSupervisedEval(cfg=cfg, is_resampled=True, split="training", selected_patients=selected)
    atlas_f, atlas_y, atlas_d = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for i in range(len(atlas_ds)):
            img, gt, iid, osp, aso = atlas_ds[i]
            f = feats_of(backbone, img, device)
            oh = F.one_hot(gt[0, :, :, 0].long().clamp(0, n_classes - 1), n_classes).permute(2, 0, 1).float()[None]  # 1,C,W0,H0
            y = F.interpolate(oh, size=f.shape[2:], mode="bilinear", align_corners=True).to(device)
            atlas_f.append(f.half()); atlas_y.append(y.half())
            atlas_d.append(F.normalize(f.mean((2, 3)), dim=1))
    atlas_d = torch.cat(atlas_d)
    logger.info(f"{len(atlas_f)} atlases from {len(selected)} patients ({time.time()-t0:.0f}s)")

    loader = build_patch_loader(CAMUSSupervisedEval(cfg=cfg, is_resampled=True), batch_size=1, shuffle=False)
    names = ["top1", "fuse"]
    dice = {h: monai.metrics.DiceMetric(include_background=False, reduction="mean", num_classes=n_classes) for h in names}
    pcd = {h: monai.metrics.DiceMetric(include_background=False, reduction="mean_batch", num_classes=n_classes) for h in names}
    n = 0
    for i, (imgs, masks, pid, orig_spacing, actual_spacing_out) in enumerate(loader):
        if a.max_test and i >= a.max_test:
            break
        with torch.no_grad():
            ft = feats_of(backbone, imgs[0], device)
            desc = F.normalize(ft.mean((2, 3)), dim=1)
            order = (atlas_d @ desc.T).squeeze(1).topk(min(a.K, len(atlas_f))).indices.tolist()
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
                prob = rearrange(pr[0], "C W H -> C W H 1")
                prob, _ = utils.resample(prob, spacing_in=aso, spacing_out=(sw, sh, sd), mode="bicubic")
                pred = torch.argmax(prob, dim=0, keepdim=True).unsqueeze(0)
                dice[h](pred, m); pcd[h](pred, m)
        n += 1
        if n % 20 == 0:
            logger.info(f"{n} test images, running fuse Dice {float(dice['fuse'].aggregate())*100:.1f} ({time.time()-t0:.0f}s)")
    res = {"backbone": a.backbone, "pct": a.pct, "seed": a.seed, "n_atlases": len(atlas_f), "n_test": n, "K": a.K,
           "steps_aff": a.steps_aff, "steps_def": a.steps_def, "ctrl": a.ctrl, "lam": a.lam}
    for h in names:
        res[h] = {"mean_dice": float(dice[h].aggregate().item()), "per_class": [float(x) for x in pcd[h].aggregate()]}
        logger.info(f"{h}: mean Dice {res[h]['mean_dice']*100:.1f} per class {[round(x*100,1) for x in res[h]['per_class']]}")
    os.makedirs(a.out, exist_ok=True)
    fn = f"{a.out}/{a.backbone}_{a.pct:g}pct_seed{a.seed}.json"
    json.dump(res, open(fn, "w"), indent=1)
    logger.info(f"saved {fn} ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
