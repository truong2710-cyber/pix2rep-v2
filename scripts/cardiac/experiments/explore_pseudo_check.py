"""EXPLORATORY check before any self-training: how good are the 1% model's pseudo-labels on the UNLABELLED training
patients, and can its own confidence find the good ones? Nothing is trained.

For every ED/ES image of the training patients NOT in the model's labelled set: predict exactly like
evaluate_pix2repv2.py (0.6 mm, softmax resampled back, argmax), then Dice vs the real label (used ONLY to measure)
and three label-free confidence scores:
  maxprob = mean max-softmax over predicted-foreground pixels
  entropy = minus the mean softmax entropy over predicted-foreground pixels
  flip    = mean Dice between the prediction and the prediction on the left-right flipped image (flipped back)
Output: output/pseudo_check/<exp>.json (per image) + printed summary.

usage: python -m scripts.cardiac.experiments.explore_pseudo_check --exp finetune_CAMUS_1pct_finetune_fovfull_cap512maskrescaled
"""
import argparse, json, os

import numpy as np
import torch
from einops import rearrange
from monai.metrics import compute_dice

from pix2repv2.data.camus import CAMUSSupervisedEval, read_camus_split
from pix2repv2.finetuning_module import Pix2Repv2FinetuningModule
from pix2repv2.utils import utils
from pix2repv2.utils.utils import Config

CAP = ["pretraining.backbone.params.max_channels=512", "pretraining.backbone.params.out_channels_repr=512"]


def probs_native(model, imgs, aso, orig, flip=False):
    x = rearrange(imgs, "1 C W H D -> D C W H")
    if flip:
        x = torch.flip(x, dims=[2])
    logits = model(x)
    if flip:
        logits = torch.flip(logits, dims=[2])
    sm = torch.softmax(rearrange(logits, "D C W H -> C W H D"), dim=0)
    sm, _ = utils.resample(sm, spacing_in=tuple(s.item() for s in aso), spacing_out=tuple(s.item() for s in orig), mode="bicubic")
    return sm


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True)
    a = ap.parse_args()
    seed = int(a.exp.rsplit("_seed", 1)[1]) if "_seed" in a.exp else 42
    cfg = Config(overrides=CAP + [f"data.random_seed={seed}"]).cfg
    dev = "cuda"
    model = Pix2Repv2FinetuningModule.load_from_checkpoint(f"output/ttt/ckpts/{a.exp}.ckpt", cfg=cfg, strict=True, map_location="cpu").eval().to(dev)
    sp = f"output/lightning_logs/finetuning/cardiac/{a.exp}/checkpoints/selected_patients.json"
    d = json.load(open(sp)); labelled = set(d if isinstance(d, list) else d.get("training", d.get("selected_patients", [])))
    assert len(labelled) == 4, (sp, d)
    pids = [p for p in read_camus_split(os.environ["CAMUS_DATASET_FOLDER"], "training") if p not in labelled]
    ds = CAMUSSupervisedEval(cfg=cfg, split="training", selected_patients=pids)
    out = []
    with torch.no_grad():
        for imgs, masks, pid, orig, aso in torch.utils.data.DataLoader(ds, batch_size=1):
            imgs = imgs.to(dev); m = masks.int().to(dev)
            sm = probs_native(model, imgs, aso, orig)
            pred = sm.argmax(0, keepdim=True)[None]
            smf = probs_native(model, imgs, aso, orig, flip=True)
            predf = smf.argmax(0, keepdim=True)[None]
            dice = compute_dice(pred, m, include_background=False, num_classes=4)[0].cpu().numpy()
            flipd = compute_dice(pred, predf.int(), include_background=False, num_classes=4)[0].cpu().numpy()
            fg = pred[0, 0] > 0
            mp = sm.max(0).values
            ent = -(sm * torch.log(sm.clamp_min(1e-8))).sum(0)
            out.append({"id": "".join(pid), "dice": [float(x) for x in dice],
                        "maxprob": float(mp[fg].mean()) if fg.any() else 0.0,
                        "entropy": float(-ent[fg].mean()) if fg.any() else -9.0,
                        "flip": float(np.nanmean(flipd))})
    os.makedirs("output/pseudo_check", exist_ok=True)
    json.dump(out, open(f"output/pseudo_check/{a.exp}.json", "w"), indent=0)
    D = np.array([np.nanmean(o["dice"]) for o in out]) * 100
    print(f"{a.exp}: {len(out)} unlabelled training images, pseudo-label Dice mean {D.mean():.1f} "
          f"(LV/MYO/LA {np.nanmean([o['dice'] for o in out], 0).round(3) * 100})", flush=True)
    from scipy.stats import spearmanr
    for k in ("maxprob", "entropy", "flip"):
        c = np.array([o[k] for o in out]); r = spearmanr(c, D).correlation
        order = np.argsort(-c)
        tops = " ".join(f"top{q}% {D[order[:max(1, int(len(D) * q / 100))]].mean():.1f}" for q in (10, 25, 50))
        print(f"  {k:8s} rank corr with Dice {r:.2f} | {tops} | all {D.mean():.1f} | oracle top25% {np.sort(D)[::-1][:len(D) // 4].mean():.1f}", flush=True)


if __name__ == "__main__":
    main()
