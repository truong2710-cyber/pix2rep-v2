"""EXPLORATORY: temporal test-time ensembling. ED is frame 0 and ES the last frame of the half sequence (checked: identical
pixels), and both are turning points of the cardiac cycle where the heart barely moves. So the neighbouring frames are
almost the same view with independent speckle: predict them too and average the probability maps (in the original grid
of the annotated frame; the frames share it). No label of the test patient is used.

Each frame is processed exactly like CAMUSSupervisedEval (resampled to the spacing, 1-99 percentile rescale to [0, 1]).
Variant "t0" must reproduce the published metrics.

usage: python -m scripts.cardiac.experiments.explore_ttemp --exp finetune_CAMUS_1pct_finetune_fovfull_cap512maskrescaled --split validation
"""
import argparse, json, os, time

import monai.metrics
import nibabel as nib
import numpy as np
import torch
import torchio as tio
from einops import rearrange

from pix2repv2.data.camus import CAMUSSupervisedEval, _load_frame, _resolve_nifti, _spacing_2d
from pix2repv2.finetuning_module import Pix2Repv2FinetuningModule
from pix2repv2.utils import utils
from pix2repv2.utils.utils import Config

CAP = ["pretraining.backbone.params.max_channels=512", "pretraining.backbone.params.out_channels_repr=512"]
VARIANTS = {  # name -> (weights by frame offset 0, 1, 2, ..., spacings)
    "t0": ((1.0,), (0.6,)),
    "t01": ((1.0, 1.0), (0.6,)),
    "t01w": ((1.0, 0.5), (0.6,)),
    "t012": ((1.0, 1.0, 1.0), (0.6,)),
    "t012w": ((1.0, 0.5, 0.25), (0.6,)),
    "t0123w": ((1.0, 0.7, 0.5, 0.3), (0.6,)),
    "t012_ms3": ((1.0, 1.0, 1.0), (0.5, 0.6, 0.7)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--split", default="validation", choices=["validation", "testing"])
    ap.add_argument("--ckpt_dir", default="output/ttt/ckpts")
    ap.add_argument("--out", default="output/tta/temporal")
    a = ap.parse_args()
    cfg = Config(overrides=CAP).cfg
    dev = torch.device("cuda")
    model = Pix2Repv2FinetuningModule.load_from_checkpoint(f"{a.ckpt_dir}/{a.exp}.ckpt", cfg=cfg, strict=True).eval().to(dev)
    ds = CAMUSSupervisedEval(cfg=cfg, is_resampled=True, split=a.split)
    rescale = tio.RescaleIntensity(out_min_max=(0, 1), percentiles=(1, 99))
    nc = cfg.finetuning.n_classes
    met = {k: (monai.metrics.DiceMetric(include_background=False, reduction="mean", num_classes=nc),
               monai.metrics.DiceMetric(include_background=False, reduction="mean_batch", num_classes=nc)) for k in VARIANTS}
    max_off = max(len(w) for w, _ in VARIANTS.values())
    spacings = sorted({s for _, ss in VARIANTS.values() for s in ss})
    t0 = time.time()
    with torch.no_grad():
        for i, (img_path, gt_path, item_id) in enumerate(ds.slice_indices):
            gt = torch.tensor(rearrange(np.rint(_load_frame(gt_path, None)), "W H -> 1 1 W H 1"), dtype=torch.int32).to(dev)
            base = os.path.basename(img_path).split(".")[0]  # {pid}_{view}_{ED|ES}
            pid, view, instant = base.split("_")
            seq_path = _resolve_nifti(os.path.join(os.path.dirname(img_path), f"{pid}_{view}_half_sequence"))
            T = nib.load(seq_path).shape[-1]
            osp = _spacing_2d(nib.load(img_path, mmap=True))
            assert tuple(_spacing_2d(nib.load(seq_path, mmap=True))) == tuple(osp)
            ref = _load_frame(img_path, None)
            # the annotated frame is one end of the half sequence (usually ED first, but some sequences are reversed)
            start = 0 if np.array_equal(_load_frame(seq_path, 0), ref) else T - 1
            assert np.array_equal(_load_frame(seq_path, start), ref), img_path
            frames = [k if start == 0 else T - 1 - k for k in range(max_off)]
            probs = {}
            for off, f in enumerate(frames):
                x0 = torch.tensor(rearrange(_load_frame(seq_path, f), "W H -> 1 W H 1"), dtype=torch.float32)
                for s in spacings:
                    x, asp = utils.resample(img=x0, spacing_in=osp, spacing_out=(s, s, 1.0), mode="bicubic")
                    x = rescale(tio.Subject(image=tio.ScalarImage(tensor=x)))["image"].data
                    sm = torch.softmax(rearrange(model(rearrange(x, "C W H D -> D C W H").to(dev)), "D C W H -> C W H D"), 0)
                    probs[(off, s)], _ = utils.resample(sm, spacing_in=tuple(asp), spacing_out=tuple(osp), mode="bicubic")
            for k, (w, ss) in VARIANTS.items():
                p = sum(w[o] * probs[(o, s)] for o in range(len(w)) for s in ss)
                pr = torch.argmax(p, dim=0, keepdim=True).unsqueeze(0)
                met[k][0](pr, gt); met[k][1](pr, gt)
            if i % 50 == 0:
                print(f"{i} {time.time() - t0:.0f}s", flush=True)
    res = {k: {"mean_dice": g.aggregate().item(), "per_class": [float(v) for v in p.aggregate()]} for k, (g, p) in met.items()}
    os.makedirs(a.out, exist_ok=True)
    json.dump({"exp": a.exp, "split": a.split, "results": res}, open(f"{a.out}/{a.exp}_{a.split}.json", "w"), indent=1)
    for k, r in res.items():
        print(f"{k:10s} {100 * r['mean_dice']:.2f}  " + " ".join(f"{100 * v:.1f}" for v in r["per_class"]))


if __name__ == "__main__":
    main()
