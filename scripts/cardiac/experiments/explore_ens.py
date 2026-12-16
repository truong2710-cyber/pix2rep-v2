"""EXPLORATORY: ensemble several fine-tuned models trained on the SAME labelled patients (same data.random_seed).

Members' probability maps (each resampled back to the original grid, as in evaluate_pix2repv2.py) are averaged, at 0.6 mm
only ("s0.6") or over 5 spacings 0.5..0.7 mm ("ms5"). Also scores every member alone at 0.6 mm (must match its metrics).

usage: python -m scripts.cardiac.experiments.explore_ens --name ens3_seed42 --split testing \
         --members finetune_CAMUS_1pct_finetune_fovfull_cap512maskrescaled finetune_..._ens101 finetune_..._ens102
"""
import argparse, json, os, time

import monai.metrics
import torch
from einops import rearrange

from pix2repv2.data.camus import CAMUSSupervisedEval
from pix2repv2.finetuning_module import Pix2Repv2FinetuningModule
from pix2repv2.utils import utils
from pix2repv2.utils.utils import Config

CAP = ["pretraining.backbone.params.max_channels=512", "pretraining.backbone.params.out_channels_repr=512"]
SCALES = (0.5, 0.55, 0.6, 0.65, 0.7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="testing", choices=["validation", "testing"])
    ap.add_argument("--ckpt_dir", default="output/ttt/ckpts")
    ap.add_argument("--out", default="output/tta/ens")
    a = ap.parse_args()
    cfg = Config(overrides=CAP).cfg
    dev = torch.device("cuda")
    models = [Pix2Repv2FinetuningModule.load_from_checkpoint(f"{a.ckpt_dir}/{m}.ckpt", cfg=cfg, strict=True).eval().to(dev)
              for m in a.members]
    dss = {s: CAMUSSupervisedEval(cfg=cfg, is_resampled=True, target_spacing=s, split=a.split) for s in SCALES}
    nc = cfg.finetuning.n_classes
    keys = [f"member{i}" for i in range(len(models))] + ["ens_s0.6", "ens_ms5"]
    met = {k: (monai.metrics.DiceMetric(include_background=False, reduction="mean", num_classes=nc),
               monai.metrics.DiceMetric(include_background=False, reduction="mean_batch", num_classes=nc)) for k in keys}
    t0 = time.time()
    with torch.no_grad():
        for i in range(len(dss[0.6])):
            probs = {}  # (member, spacing) -> softmax in original grid
            for s, ds in dss.items():
                img, m, pid, osp, asp = ds[i]
                if s == 0.6:
                    gt = m.int().unsqueeze(0).to(dev)
                x = rearrange(img, "C W H D -> D C W H").to(dev)
                for j, model in enumerate(models):
                    sm = torch.softmax(rearrange(model(x), "D C W H -> C W H D"), dim=0)
                    probs[(j, s)], _ = utils.resample(sm, spacing_in=tuple(asp), spacing_out=tuple(float(v) for v in osp), mode="bicubic")
            preds = {f"member{j}": probs[(j, 0.6)] for j in range(len(models))}
            preds["ens_s0.6"] = torch.stack([probs[(j, 0.6)] for j in range(len(models))]).mean(0)
            preds["ens_ms5"] = torch.stack(list(probs.values())).mean(0)
            for k, p in preds.items():
                pr = torch.argmax(p, dim=0, keepdim=True).unsqueeze(0)
                met[k][0](pr, gt); met[k][1](pr, gt)
            if i % 50 == 0:
                print(f"{i} {time.time() - t0:.0f}s", flush=True)
    res = {k: {"mean_dice": g.aggregate().item(), "per_class": [float(v) for v in p.aggregate()]} for k, (g, p) in met.items()}
    os.makedirs(a.out, exist_ok=True)
    json.dump({"name": a.name, "members": a.members, "split": a.split, "results": res},
              open(f"{a.out}/{a.name}_{a.split}.json", "w"), indent=1)
    for k, r in res.items():
        print(f"{k:10s} {100 * r['mean_dice']:.2f}  " + " ".join(f"{100 * v:.1f}" for v in r["per_class"]))


if __name__ == "__main__":
    main()
