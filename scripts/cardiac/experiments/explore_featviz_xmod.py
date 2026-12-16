"""EXPLORATORY: why do frozen ACDC (MRI) features separate CAMUS (ultrasound) classes poorly (kNN 56% vs 89% own)?
Tests two causes on the same CAMUS test pixels: (1) scale: run at 1.0 mm (ACDC pretraining spacing) instead of 0.6 mm;
(2) BatchNorm statistics: recalibrate BN on the CAMUS images (AdaBN, no labels, no weight change).
kNN accuracy as in explore_featviz.py (k=10, cosine, class-balanced, chance 25%), plus per class.
usage: python -m scripts.cardiac.experiments.explore_featviz_xmod
"""
import copy, json

import numpy as np
import torch
import torch.nn.functional as F

from pix2repv2.data.camus import CAMUSSupervisedEval
from pix2repv2.finetuning_module import Pix2Repv2FinetuningModule
from pix2repv2.models.registry import build_backbone
from pix2repv2.utils.utils import Config
from scripts.cardiac.experiments.explore_featviz import BB, CAP, feats, knn_acc


def camus(cfg, spacing, n=60):
    ds = CAMUSSupervisedEval(cfg=cfg, is_resampled=True, target_spacing=spacing, split="testing")
    for i in np.random.default_rng(0).permutation(len(ds))[:n]:
        it = ds[int(i)]
        x, g = it[0][..., 0].float(), it[1][..., 0].float()
        yield x, F.interpolate(g[None], size=x.shape[1:], mode="nearest")[0, 0].long()


def calibrate(bb, data, dev):
    bb = copy.deepcopy(bb)
    for m in bb.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.reset_running_stats(); m.momentum = None
    bb.train()
    with torch.no_grad():
        for x, _ in data:
            _, W, H = x.shape
            bb(F.pad(x, (0, (-H) % 32, 0, (-W) % 32))[None].to(dev))
    return bb.eval()


def main():
    cfg = Config(overrides=CAP).cfg
    dev = torch.device("cuda")
    torch.manual_seed(0)
    rand = build_backbone(cfg).to(dev)
    own = Pix2Repv2FinetuningModule.load_from_checkpoint(BB["CAMUS"], cfg=cfg, strict=False).backbone.eval().to(dev)
    acdc = Pix2Repv2FinetuningModule.load_from_checkpoint(BB["ACDC"], cfg=cfg, strict=False).backbone.eval().to(dev)
    res = {}
    for sp in (0.6, 1.0):
        data = list(camus(cfg, sp))
        rng = np.random.default_rng(2)
        picks = []
        for k, (x, g) in enumerate(data):
            valid, gf = (x[0] > 0.01).flatten(), g.flatten()
            for c in range(4):
                idx = torch.nonzero((gf == c) & (valid if c == 0 else torch.ones_like(valid))).flatten().numpy()
                if len(idx):
                    picks.append((k, rng.choice(idx, min(25, len(idx)), replace=False), c))
        y = np.concatenate([[c] * len(i) for _, i, c in picks])
        m = min(int((y == c).sum()) for c in range(4))
        keep = torch.as_tensor(np.concatenate([rng.choice(np.nonzero(y == c)[0], m, replace=False) for c in range(4)]), device=dev)
        yy = torch.as_tensor(y, device=dev)[keep]
        variants = {"random init (BN on CAMUS)": calibrate(rand, data, dev),
                    "CAMUS-pretrained": own,
                    "ACDC-pretrained": acdc,
                    "ACDC-pretrained + BN recalibrated on CAMUS": calibrate(acdc, data, dev)}
        for name, bb in variants.items():
            with torch.no_grad():
                Fs = []
                for k, (x, _) in enumerate(data):
                    f = feats(bb, x.to(dev)).flatten(1).T
                    Fs += [f[torch.as_tensor(i, device=dev)] for kk, i, _ in picks if kk == k]
                X = torch.cat(Fs)[keep]
                acc = knn_acc(X, yy)
                S = X @ X.T; S.fill_diagonal_(-2)
                pred = torch.mode(yy[S.topk(10, dim=1).indices], dim=1).values
                per = [round((pred[yy == c] == c).float().mean().item() * 100) for c in range(4)]
            res[f"{sp} mm | {name}"] = {"knn": acc, "per_class_bg_LV_MYO_LA": per, "per_class_n": m}
            print(f"{sp} mm | {name:45s} kNN {acc * 100:5.1f}%   per class bg/LV/MYO/LA {per}   ({m}/class)", flush=True)
    json.dump(res, open("output/featviz/xmod_checks.json", "w"), indent=1)


if __name__ == "__main__":
    main()
