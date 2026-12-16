"""EXPLORATORY: predict the best fine-tuning patch size WITHOUT labels, from the frozen pretrained backbone.

Idea: at test time the network sees the whole image; during fine-tuning it sees p x p crops. For a pixel, the
features computed from a crop differ from the features computed from the whole image as long as the crop cuts
context the network uses. Measure that "context gap" for each p:
    gap(p) = 1 - mean over crop pixels of cos(f_crop(x), f_full(x))
with crops placed like the fine-tuning sampler (zero-padded when the image is smaller than p).
Only images are read (no label). Curves for CAMUS (0.6 mm) and ACDC (1.0 mm) are compared with the measured Dice optima.

PRE-REGISTERED rule (written before the first run, Dec 11 02:40): predicted optimum = smallest p at which 90% of the
total drop of gap(p) between the smallest size and the whole image has happened.

usage: python -m scripts.cardiac.experiments.explore_context --dataset CAMUS|ACDC [--n_images 100] [--crops 4]
"""
import argparse, json, os, time

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

from pix2repv2.finetuning_module import Pix2Repv2FinetuningModule
from pix2repv2.utils.utils import Config

CAP = ["pretraining.backbone.params.max_channels=512", "pretraining.backbone.params.out_channels_repr=512"]
BB = {
    "CAMUS": "output/lightning_logs/pretraining/cardiac/pretrain_CAMUS_fovfull_cap512mask_rescaled/checkpoints/best.ckpt",
    "ACDC": "output/lightning_logs/pretraining/cardiac/pretrain_ACDC_cap512/checkpoints/best.ckpt",
}
SIZES = {"CAMUS": (64, 96, 128, 160, 192, 224, 256, 288, 320), "ACDC": (64, 96, 128, 160, 192, 224, 256, 288, 320, 384)}
MEASURED = {  # fine-tuning Dice (test, mean of 3 seeds) at few labels, for the report only
    "CAMUS": {128: 85.70, 160: 85.63, 192: 86.63, 224: 86.47, 256: 86.20, 320: 85.43},
    "ACDC": {64: 39.35, 80: 34.74, 96: 74.46, 112: 74.22, 128: 80.20, 160: 80.94, 192: 81.86, 224: 81.64, 256: 81.66, 288: 80.97},
}


def images(name, n, cfg):
    """Yields (1, W, H) float images at the fine-tuning spacing, intensity-rescaled like at test. Labels unused."""
    if name == "CAMUS":
        from pix2repv2.data.camus import CAMUSSupervisedEval
        ds = CAMUSSupervisedEval(cfg=cfg, is_resampled=True, target_spacing=0.6, split="validation")
        idx = np.random.default_rng(0).permutation(len(ds))[:n]
        for i in idx:
            yield ds[int(i)][0][..., 0]
    else:
        from pix2repv2.data.acdc import ACDCSupervisedEval
        ds = ACDCSupervisedEval(cfg=cfg, data_folder_path=os.environ["ACDC_DATASET_FOLDER"], split="testing", target_spacing=1.0)
        rng = np.random.default_rng(0)
        out = 0
        for i in rng.permutation(len(ds)):
            vol = ds[int(i)][0]  # (1, W, H, D)
            for d in rng.permutation(vol.shape[-1])[:2]:  # 2 random slices per volume
                yield vol[..., int(d)]
                out += 1
                if out >= n:
                    return


def feats(bb, x):
    """x (1, W, H) -> (F, W, H) features, L2-normalised per pixel. Pads to a multiple of 32 (zeros) and crops back."""
    _, W, H = x.shape
    pw, ph = (-W) % 32, (-H) % 32
    xp = F.pad(x, (0, ph, 0, pw))
    f = bb(xp[None])[0][:, :W, :H]
    return F.normalize(f, dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["CAMUS", "ACDC"])
    ap.add_argument("--n_images", type=int, default=100)
    ap.add_argument("--crops", type=int, default=4)
    ap.add_argument("--out", default="output/context")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    cfg = Config(overrides=CAP).cfg
    dev = torch.device("cpu" if a.cpu else "cuda")
    bb = Pix2Repv2FinetuningModule.load_from_checkpoint(BB[a.dataset], cfg=cfg, strict=False).backbone.eval().to(dev)
    sizes = SIZES[a.dataset]
    rng = np.random.default_rng(1)
    gap = {p: [] for p in sizes}
    gap_valid = {p: [] for p in sizes}  # only pixels with signal (ultrasound sector / body), x > 0.01
    shapes = []
    t0 = time.time()
    with torch.no_grad():
        for k, x in enumerate(images(a.dataset, a.n_images, cfg)):
            x = x.float().to(dev)
            _, W, H = x.shape
            shapes.append((W, H))
            ff = feats(bb, x)
            valid = x[0] > 0.01
            for p in sizes:
                # zero-pad like the fine-tuning sampler when the image is smaller than the patch (centred padding)
                pw, ph = max(0, p - W), max(0, p - H)
                xp = F.pad(x, (ph // 2, ph - ph // 2, pw // 2, pw - pw // 2))
                fp = F.pad(ff, (ph // 2, ph - ph // 2, pw // 2, pw - pw // 2))
                vp = F.pad(valid, (ph // 2, ph - ph // 2, pw // 2, pw - pw // 2))
                inside = F.pad(torch.ones_like(valid), (ph // 2, ph - ph // 2, pw // 2, pw - pw // 2))
                Wp, Hp = xp.shape[1:]
                for _ in range(a.crops):
                    i0, j0 = int(rng.integers(0, Wp - p + 1)), int(rng.integers(0, Hp - p + 1))
                    fc = feats(bb, xp[:, i0:i0 + p, j0:j0 + p])
                    cos = (fc * fp[:, i0:i0 + p, j0:j0 + p]).sum(0)
                    m = inside[i0:i0 + p, j0:j0 + p]
                    mv = vp[i0:i0 + p, j0:j0 + p] & m
                    gap[p].append(1 - cos[m].mean().item())
                    if mv.any():
                        gap_valid[p].append(1 - cos[mv].mean().item())
            if k % 10 == 0:
                print(f"{k} images {time.time() - t0:.0f}s", flush=True)
    res = {"dataset": a.dataset, "n_images": len(shapes), "crops": a.crops,
           "median_image_shape": [float(np.median([s[0] for s in shapes])), float(np.median([s[1] for s in shapes]))],
           "gap": {p: float(np.mean(v)) for p, v in gap.items()},
           "gap_valid": {p: float(np.mean(v)) for p, v in gap_valid.items() if v}}
    g = res["gap"]
    lo, hi = g[sizes[0]], min(g.values())
    res["predicted_optimum_90pct"] = next(p for p in sizes if lo - g[p] >= 0.9 * (lo - hi))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(f"{a.out}/{a.dataset}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    for p in sizes:
        print(f"p={p:4d} gap {g[p]:.4f} gap_valid {res['gap_valid'].get(p, float('nan')):.4f}  measured Dice {MEASURED[a.dataset].get(p, '')}")


if __name__ == "__main__":
    main()
