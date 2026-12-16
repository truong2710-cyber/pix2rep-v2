"""EXPLORATORY: test-time ensembling + anatomical clean-up on an already fine-tuned model (no training, no label).

For each image: predict at several spacings (multi-scale) and/or several gamma variants of the [0, 1] input, resample
each probability map back to the original grid (exactly as evaluate_pix2repv2.py), average, argmax.
Optional clean-up ("pp"): per structure keep the largest connected component (removed pixels -> background), then fill
holes inside the LV cavity and the LA (not the myocardium: it is open at the base).
Variant "s0.6" with no clean-up must reproduce the published metrics (same loader, model, resampling and Dice).

usage: python -m scripts.cardiac.experiments.explore_tta --exp finetune_CAMUS_1pct_finetune_fovfull_cap512maskrescaled \
         --split validation
"""
import argparse, json, os, time

import monai.metrics
import numpy as np
import torch
from einops import rearrange
from scipy import ndimage

from pix2repv2.data.camus import CAMUSSupervisedEval
from pix2repv2.finetuning_module import Pix2Repv2FinetuningModule
from pix2repv2.utils import utils
from pix2repv2.utils.utils import Config

CAP = ["pretraining.backbone.params.max_channels=512", "pretraining.backbone.params.out_channels_repr=512"]
SCALES = (0.5, 0.55, 0.6, 0.65, 0.7)
GAMMAS = (0.8, 1.25)
VARIANTS = {  # name -> list of (spacing, gamma) members averaged
    "s0.6": [(0.6, 1.0)],
    "ms3": [(0.5, 1.0), (0.6, 1.0), (0.7, 1.0)],
    "ms5": [(s, 1.0) for s in SCALES],
    "gamma3": [(0.6, 1.0)] + [(0.6, g) for g in GAMMAS],
    "ms3_gamma3": [(s, g) for s in (0.5, 0.6, 0.7) for g in (1.0,) + GAMMAS],
    "ms5_gamma3": [(s, g) for s in SCALES for g in (1.0,) + GAMMAS],
}


def cleanup(pred: np.ndarray) -> np.ndarray:
    """pred (W, H) int labels 0..3 -> largest component per class, holes of LV (1) and LA (3) filled."""
    out = pred.copy()
    for c in (1, 2, 3):
        m = out == c
        lab, n = ndimage.label(m)
        if n > 1:
            sizes = ndimage.sum(m, lab, range(1, n + 1))
            out[m & (lab != (1 + int(np.argmax(sizes))))] = 0
    for c in (1, 3):
        filled = ndimage.binary_fill_holes(out == c)
        out[filled & (out == 0)] = c
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--split", default="validation", choices=["validation", "testing"])
    ap.add_argument("--ckpt_dir", default="output/ttt/ckpts")
    ap.add_argument("--out", default="output/tta/results")
    a = ap.parse_args()
    cfg = Config(overrides=CAP).cfg
    device = torch.device("cuda")
    model = Pix2Repv2FinetuningModule.load_from_checkpoint(f"{a.ckpt_dir}/{a.exp}.ckpt", cfg=cfg, strict=True).eval().to(device)
    dss = {s: CAMUSSupervisedEval(cfg=cfg, is_resampled=True, target_spacing=s, split=a.split) for s in SCALES}
    n = len(dss[0.6])
    nc = cfg.finetuning.n_classes
    metrics = {f"{v}{pp}": (monai.metrics.DiceMetric(include_background=False, reduction="mean", num_classes=nc),
                            monai.metrics.DiceMetric(include_background=False, reduction="mean_batch", num_classes=nc))
               for v in VARIANTS for pp in ("", "_pp")}
    t0 = time.time()
    with torch.no_grad():
        for i in range(n):
            probs, mask = {}, None
            for s, ds in dss.items():
                img, m, pid, osp, asp = ds[i]
                mask = m if mask is None else mask
                x = rearrange(img, "C W H D -> D C W H").to(device)
                for g in (1.0,) + GAMMAS:
                    if not any((s, g) in mem for mem in VARIANTS.values()):
                        continue
                    xg = x.clamp(0, 1) ** g if g != 1.0 else x
                    sm = torch.softmax(rearrange(model(xg), "D C W H -> C W H D"), dim=0)
                    sm, _ = utils.resample(sm, spacing_in=tuple(asp), spacing_out=tuple(float(v) for v in osp), mode="bicubic")
                    probs[(s, g)] = sm
            gt = mask.int().unsqueeze(0).to(device)  # (1, 1, W, H, 1)
            for v, mem in VARIANTS.items():
                p = torch.stack([probs[k] for k in mem]).mean(0)
                pred = torch.argmax(p, dim=0, keepdim=True).unsqueeze(0)
                for pp in ("", "_pp"):
                    pr = pred
                    if pp:
                        pr = torch.from_numpy(cleanup(pred[0, 0, :, :, 0].cpu().numpy()))[None, None, :, :, None].to(device)
                    gd, pcd = metrics[f"{v}{pp}"]
                    gd(pr, gt); pcd(pr, gt)
            if i % 50 == 0:
                print(f"{i}/{n} {time.time() - t0:.0f}s", flush=True)
    res = {k: {"mean_dice": gd.aggregate().item(), "per_class": [float(x) for x in pcd.aggregate()]} for k, (gd, pcd) in metrics.items()}
    os.makedirs(a.out, exist_ok=True)
    json.dump({"exp": a.exp, "split": a.split, "n": n, "results": res}, open(f"{a.out}/{a.exp}_{a.split}.json", "w"), indent=1)
    for k, r in res.items():
        print(f"{k:16s} {100 * r['mean_dice']:.2f}  " + " ".join(f"{100 * x:.1f}" for x in r["per_class"]))


if __name__ == "__main__":
    main()
