"""EXPLORATORY: how are the classes laid out in the frozen backbone's pixel-feature space?

For held-out test images, pixels are sampled per class (balanced; background only inside the ultrasound sector /
MR body, intensity > 0.01), their 512-d output features are taken from a frozen backbone, and
  * kNN accuracy (cosine, k=10, leave-one-out, balanced classes -> chance 25%) is computed in the full feature space,
  * a 2-D t-SNE (exact, torch, perplexity 30, same seed for every panel) is drawn.
Backbones per dataset: random init (BN statistics calibrated on the same images), own-modality pretraining,
other-modality pretraining. Rescaling is not shown separately: it preserves the backbone's function (BN-compensated),
so its features are identical to the unrescaled ones.

usage: python -m scripts.cardiac.experiments.explore_featviz [--n_images 60] [--per_class 25]
"""
import argparse, json, os, time

import numpy as np
import torch
import torch.nn.functional as F

from pix2repv2.finetuning_module import Pix2Repv2FinetuningModule
from pix2repv2.models.registry import build_backbone
from pix2repv2.utils.utils import Config

CAP = ["pretraining.backbone.params.max_channels=512", "pretraining.backbone.params.out_channels_repr=512"]
CK = "output/lightning_logs/pretraining/cardiac/{}/checkpoints/best.ckpt"
BB = {"CAMUS": CK.format("pretrain_CAMUS_fovfull_cap512mask_rescaled"), "ACDC": CK.format("pretrain_ACDC_cap512_rescaled")}
CLASSES = {"CAMUS": {0: "background", 1: "LV", 2: "myocardium", 3: "LA"},
           "ACDC": {0: "background", 1: "RV", 2: "myocardium", 3: "LV"}}


def samples(name, cfg, n):
    """Yields (image (1, W, H), label (W, H)) at the fine-tuning spacing (labels resized with nearest)."""
    if name == "CAMUS":
        from pix2repv2.data.camus import CAMUSSupervisedEval
        ds = CAMUSSupervisedEval(cfg=cfg, is_resampled=True, target_spacing=0.6, split="testing")
        for i in np.random.default_rng(0).permutation(len(ds))[:n]:
            it = ds[int(i)]
            x, g = it[0][..., 0].float(), it[1][..., 0].float()
            yield x, F.interpolate(g[None], size=x.shape[1:], mode="nearest")[0, 0].long()
    else:
        from pix2repv2.data.acdc import ACDCSupervisedEval
        ds = ACDCSupervisedEval(cfg=cfg, data_folder_path=os.environ["ACDC_DATASET_FOLDER"], split="testing", target_spacing=1.0)
        rng, out = np.random.default_rng(0), 0
        for i in rng.permutation(len(ds)):
            it = ds[int(i)]
            vol, gt = it[0].float(), it[1].float()  # (1, W, H, D)
            gt = F.interpolate(gt.permute(3, 0, 1, 2), size=vol.shape[1:3], mode="nearest").permute(1, 2, 3, 0)
            ds_ = [d for d in range(vol.shape[-1]) if (gt[0, ..., d] > 0).sum() > 200]  # slices with heart
            for d in rng.permutation(ds_)[:2]:
                yield vol[..., int(d)], gt[0, ..., int(d)].long()
                out += 1
                if out >= n:
                    return


def feats(bb, x):
    _, W, H = x.shape
    xp = F.pad(x, (0, (-H) % 32, 0, (-W) % 32))
    return F.normalize(bb(xp[None])[0][:, :W, :H], dim=0)


def tsne(X, perplexity=30.0, iters=1000, seed=0):
    """Exact t-SNE (van der Maaten 2008) in torch. X (N, D) -> (N, 2)."""
    N, dev = X.shape[0], X.device
    D = torch.cdist(X, X).pow(2)
    D.fill_diagonal_(float("inf"))
    target = np.log(perplexity)
    lo, hi = torch.full((N, 1), 1e-20, device=dev), torch.full((N, 1), 1e20, device=dev)
    beta = torch.ones(N, 1, device=dev)
    for _ in range(100):  # binary search of the precision per point
        P = torch.softmax(-D * beta, dim=1)
        H = -(P * torch.log(P.clamp_min(1e-30))).sum(1, keepdim=True)
        up = H > target  # entropy too high -> increase beta
        lo = torch.where(up, beta, lo); hi = torch.where(up, hi, beta)
        beta = torch.where(hi >= 1e19, beta * 2, (lo + hi) / 2)
    P = (P + P.T) / (2 * N)
    P = P.clamp_min(1e-12)
    g = torch.Generator(device="cpu").manual_seed(seed)
    Xc = X - X.mean(0)
    U, S, _ = torch.linalg.svd(Xc, full_matrices=False)
    Y = (U[:, :2] * S[:2]); Y = Y / Y[:, 0].std() * 1e-4
    Y = Y + 1e-6 * torch.randn(Y.shape, generator=g).to(dev)
    vel, gains, lr = torch.zeros_like(Y), torch.ones_like(Y), max(N / 12, 50)
    for t in range(iters):
        ex = 12.0 if t < 250 else 1.0
        mom = 0.5 if t < 250 else 0.8
        num = 1 / (1 + torch.cdist(Y, Y).pow(2))
        num.fill_diagonal_(0)
        Q = (num / num.sum()).clamp_min(1e-12)
        W = (ex * P - Q) * num
        grad = 4 * (W.sum(1, keepdim=True) * Y - W @ Y)
        gains = torch.where(torch.sign(grad) != torch.sign(vel), gains + 0.2, gains * 0.8).clamp_min(0.01)
        vel = mom * vel - lr * gains * grad
        Y = Y + vel
        Y = Y - Y.mean(0)
    return Y


def knn_acc(X, y, k=10):
    S = X @ X.T
    S.fill_diagonal_(-2)
    nb = y[S.topk(k, dim=1).indices]
    pred = torch.mode(nb, dim=1).values
    return float(np.mean([(pred[y == c] == c).float().mean().item() for c in y.unique()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_images", type=int, default=60)
    ap.add_argument("--per_class", type=int, default=25, help="pixels per class per image (fewer if the class is smaller)")
    ap.add_argument("--out", default="output/featviz")
    a = ap.parse_args()
    cfg = Config(overrides=CAP).cfg
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for ds in ("CAMUS", "ACDC"):
        other = "ACDC" if ds == "CAMUS" else "CAMUS"
        data = list(samples(ds, cfg, a.n_images))
        rng = np.random.default_rng(2)
        picks = []  # (image index, flat pixel indices, class)
        for k, (x, g) in enumerate(data):
            valid = (x[0] > 0.01).flatten()
            gf = g.flatten()
            for c in range(4):
                idx = torch.nonzero((gf == c) & (valid if c == 0 else torch.ones_like(valid))).flatten().numpy()
                if len(idx):
                    picks.append((k, rng.choice(idx, min(a.per_class, len(idx)), replace=False), c))
        y = torch.tensor(np.concatenate([[c] * len(i) for _, i, c in picks]))
        # balance classes exactly
        m = min(int((y == c).sum()) for c in range(4))
        keep = np.concatenate([rng.choice(np.nonzero(y.numpy() == c)[0], m, replace=False) for c in range(4)])
        torch.manual_seed(0)
        rand = build_backbone(cfg)
        for mod in rand.modules():
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                mod.reset_running_stats(); mod.momentum = None
        rand.to(dev).train()
        with torch.no_grad():
            for x, _ in data:
                _, W, H = x.shape
                rand(F.pad(x, (0, (-H) % 32, 0, (-W) % 32))[None].to(dev))
        models = {"random init": rand.eval(),
                  f"pretrained on {ds}": Pix2Repv2FinetuningModule.load_from_checkpoint(BB[ds], cfg=cfg, strict=False).backbone.eval().to(dev),
                  f"pretrained on {other}": Pix2Repv2FinetuningModule.load_from_checkpoint(BB[other], cfg=cfg, strict=False).backbone.eval().to(dev)}
        res[ds] = {"n_points": int(len(keep)), "per_class": m, "n_images": len(data), "panels": {}}
        for name, bb in models.items():
            t0 = time.time()
            with torch.no_grad():
                Fs = []
                for k, (x, _) in enumerate(data):
                    f = feats(bb, x.to(dev)).flatten(1).T  # (W*H, C)
                    Fs += [f[torch.as_tensor(i, device=dev)] for kk, i, _ in picks if kk == k]
                X = torch.cat(Fs)[torch.as_tensor(keep, device=dev)]
                yy = y[keep].to(dev)
                acc = knn_acc(X, yy)
                Y = tsne(X).cpu().numpy()
            res[ds]["panels"][name] = {"knn_acc": acc}
            np.savez(f"{a.out}/{ds}_{name.replace(' ', '_')}.npz", Y=Y, y=yy.cpu().numpy())
            print(f"{ds} | {name}: kNN acc {acc:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, open(f"{a.out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
