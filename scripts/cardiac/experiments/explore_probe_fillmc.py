"""EXPLORATORY: kNN probe (cosine, k=10, balanced classes, chance 25%) of frozen CAMUS pixel features:
baseline best backbone (plain input) vs the fill + mask-channel backbone (filled image + sector mask), and the same
fill+mask backbone with the mask channel replaced by all ones / zeros (how much do features depend on the mask?)."""
import numpy as np, torch, torch.nn.functional as F
from pix2repv2.finetuning_module import Pix2Repv2FinetuningModule
from pix2repv2.utils.utils import Config
from pix2repv2.data.camus import CAMUSSupervisedEval
from scripts.cardiac.experiments.explore_featviz import knn_acc, feats
CAP = ["pretraining.backbone.params.max_channels=512", "pretraining.backbone.params.out_channels_repr=512"]
CK = "output/lightning_logs/pretraining/cardiac/{}/checkpoints/best.ckpt"
def data(cfg, n=40):
    ds = CAMUSSupervisedEval(cfg=cfg, is_resampled=True, target_spacing=0.6, split="testing")
    out = []
    for i in np.random.default_rng(0).permutation(len(ds))[:n]:
        it = ds[int(i)]; x, g = it[0][..., 0].float(), it[1][..., 0].float()
        out.append((x, F.interpolate(g[None], size=x.shape[1:], mode="nearest")[0, 0].long()))
    return out
cfg0 = Config(overrides=CAP).cfg
cfg1 = Config(overrides=CAP + ["data.camus.fill_outside=true", "data.camus.mask_channel=true", "pretraining.backbone.params.in_channels=2"]).cfg
d0, d1 = data(cfg0), data(cfg1)
rng = np.random.default_rng(2); picks = []
for k, (x, g) in enumerate(d0):
    valid = (x[0] > 0.01).flatten(); gf = g.flatten()
    for c in range(4):
        idx = torch.nonzero((gf == c) & (valid if c == 0 else torch.ones_like(valid))).flatten().numpy()
        if len(idx): picks.append((k, rng.choice(idx, min(25, len(idx)), replace=False), c))
y = torch.tensor(np.concatenate([[c] * len(i) for _, i, c in picks]))
m = min(int((y == c).sum()) for c in range(4))
keep = np.concatenate([rng.choice(np.nonzero(y.numpy() == c)[0], m, replace=False) for c in range(4)])
def probe(bb, dd, mod=None):
    Fs = []
    with torch.no_grad():
        for k, (x, _) in enumerate(dd):
            if mod is not None: x = torch.cat([x[:1], torch.full_like(x[1:], mod)])
            f = feats(bb, x).flatten(1).T
            Fs += [f[torch.as_tensor(i)] for kk, i, _ in picks if kk == k]
    return knn_acc(torch.cat(Fs)[torch.as_tensor(keep)], y[keep])
b0 = Pix2Repv2FinetuningModule.load_from_checkpoint(CK.format("pretrain_CAMUS_fovfull_cap512mask_rescaled"), cfg=cfg0, strict=False).backbone.eval()
b1 = Pix2Repv2FinetuningModule.load_from_checkpoint(CK.format("pretrain_CAMUS_fovfull_cap512mask_fillmc_rescaled"), cfg=cfg1, strict=False).backbone.eval()
assert d1[0][0].shape[0] == 2
print("baseline best backbone, plain input:", round(probe(b0, d0), 3), flush=True)
print("fill+mask backbone, filled + true mask:", round(probe(b1, d1), 3), flush=True)
print("fill+mask backbone, mask channel = 1:", round(probe(b1, d1, 1.0), 3), flush=True)
print("baseline best backbone on the FILLED image:", round(probe(b0, [(x[:1], g) for x, g in d1]), 3), flush=True)
