"""EXPLORATORY (user Dec 16: "Do like PCA but with continuous t-SNE color?").

Feature maps coloured like the PCA-RGB figure, but the 3 colour channels are a 3-D t-SNE embedding of the pixel features:
  1. in-sector pixel features of the shown test images (all images of one backbone embedded jointly, so colours are
     comparable between the two images), L2-normalised;
  2. 3-D t-SNE (Barnes-Hut, cosine) on a random subsample of those pixels;
  3. every in-sector pixel gets the similarity-weighted mean t-SNE position of its k nearest subsampled pixels;
  4. the 3 coordinates (rotated to principal axes, 2-98th percentile) are shown as RGB.
Also writes the PCA-RGB maps of the same images, for a side-by-side comparison.
usage: PYTHONPATH=<dir with scikit-learn> python -m scripts.cardiac.experiments.feat_tsne_rgb --out output/feat_tsne_rgb
"""
import argparse, os, pickle, time
import numpy as np
import torch
from einops import rearrange
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

import scripts.cardiac.experiments.explore_knn_seg as K
from pix2repv2.utils import utils
from pix2repv2.utils.utils import Config
from pix2repv2.data.camus import CAMUSSupervisedEval
from pix2repv2.finetuning_module import Pix2Repv2FinetuningModule

CAP = ["pretraining.backbone.params.max_channels=512", "pretraining.backbone.params.out_channels_repr=512",
       "finetuning.num_patients=1", "data.random_seed=42"]
BB = [("Unmasked", "pretrain_CAMUS_fovfull_cap512", [], False),
      ("Masked", "pretrain_CAMUS_fovfull_cap512mask", [], False),
      ("Fill", "pretrain_CAMUS_fovfull_cap512mask_fill_rescaled", ["data.camus.fill_outside=true", "data.camus.mask_channel=true"], True)]
INK, BG = "#14213D", "#F7F6F2"


def extract(show):
    out = {}
    for name, bb, ov, conech in BB:
        cfg = Config(overrides=CAP + ov).cfg
        net = Pix2Repv2FinetuningModule.load_from_checkpoint(
            f"output/lightning_logs/pretraining/cardiac/{bb}/checkpoints/best.ckpt", cfg=cfg, strict=False).backbone.eval()
        ds = CAMUSSupervisedEval(cfg=cfg, is_resampled=True, split="testing")
        K.CONE_CH = conech
        out[name] = {}
        for i in show:
            img, gt, pid, osp, asp = ds[i]
            x = rearrange(img, "C W H D -> D C W H")
            x, cone = K.split_cone(x)
            with torch.no_grad():
                f = K.norm_feats(net(x))[0]  # F,W,H
            g, _ = utils.resample(gt.float(), spacing_in=tuple(float(s) for s in osp), spacing_out=tuple(float(s) for s in asp), mode="nearest")
            g = g[0, :, :, 0].long()
            W = min(g.shape[0], f.shape[1]); H = min(g.shape[1], f.shape[2])
            out[name][i] = dict(f=f[:, :W, :H].numpy().astype(np.float32), cone=cone[0, :W, :H].numpy(),
                                img=x[0, 0, :W, :H].numpy(), gt=g[:W, :H].numpy(), pid=pid)
        print(name, "features", flush=True)
    return out


def to_rgb(P, inside):
    P = P - P[inside].mean(0)
    _, _, Vt = np.linalg.svd(P[inside], full_matrices=False)  # principal axes -> R, G, B
    P = P @ Vt.T
    lo, hi = np.percentile(P[inside], [2, 98], axis=0)
    return np.clip((P - lo) / (hi - lo), 0, 1)


def tsne_rgb(items, n_sub, k, perplexity, seed):
    rng = np.random.default_rng(seed)
    X = [rearrange(it["f"], "F W H -> (W H) F")[it["cone"].reshape(-1)] for it in items]
    sub = np.concatenate([x[rng.choice(len(x), min(n_sub, len(x)), replace=False)] for x in X])
    t0 = time.time()
    Z = TSNE(n_components=3, perplexity=perplexity, metric="cosine", init="pca", random_state=seed,
             method="barnes_hut", n_jobs=8).fit_transform(sub)
    print(f"  t-SNE on {len(sub)} px in {time.time()-t0:.0f}s", flush=True)
    S = torch.from_numpy(sub)
    maps = []
    for it, x in zip(items, X):
        emb = np.zeros((len(x), 3), np.float32)
        for a in range(0, len(x), 8192):  # out-of-sample: similarity-weighted mean of the k nearest subsampled pixels
            sim = torch.from_numpy(x[a:a + 8192]) @ S.T
            v, idx = sim.topk(k, dim=1)
            w = torch.softmax(v * 50, 1).numpy()
            emb[a:a + 8192] = (w[..., None] * Z[idx.numpy()]).sum(1)
        maps.append(emb)
    allemb = np.concatenate(maps)
    rgb_all = to_rgb(allemb, np.ones(len(allemb), bool))
    out, s = [], 0
    for it, e in zip(items, maps):
        W, H = it["cone"].shape
        img = np.full((W * H, 3), 0.93, np.float32)
        img[it["cone"].reshape(-1)] = rgb_all[s:s + len(e)]; s += len(e)
        out.append(img.reshape(W, H, 3))
    return out


def pca_rgb(it):
    W, H = it["cone"].shape
    ff = rearrange(it["f"], "F W H -> (W H) F"); c = it["cone"].reshape(-1)
    mu = ff[c].mean(0); _, _, Vt = np.linalg.svd(ff[c] - mu, full_matrices=False)
    P = (ff - mu) @ Vt[:3].T
    lo, hi = np.percentile(P[c], [2, 98], axis=0)
    P = np.clip((P - lo) / (hi - lo), 0, 1); P[~c] = 0.93
    return P.reshape(W, H, 3)


def figure(rows, cols, fn, titles):
    fig, axs = plt.subplots(len(rows), len(cols) + 1, figsize=(4.15 * (len(cols) + 1), 4.3 * len(rows)), facecolor=BG)
    axs = np.atleast_2d(axs)
    for r, (base, ims) in enumerate(rows):
        axs[r, 0].imshow(base["img"].T, cmap="gray")
        axs[r, 0].contour(base["gt"].T, levels=[0.5, 1.5, 2.5], colors=["#1F5FAD", "#D9822B", "#2A9D8F"], linewidths=1.2)
        for c, im in enumerate(ims, start=1):
            axs[r, c].imshow(im.transpose(1, 0, 2))
    for c, t in enumerate(["Image + ground truth"] + titles):
        axs[0, c].set_title(t, fontsize=17, color=INK)
    for ax in axs.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
    fig.tight_layout(); fig.savefig(fn, dpi=150, facecolor=BG); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output/feat_tsne_rgb"); ap.add_argument("--show", default="0,96")
    ap.add_argument("--n_sub", type=int, default=5000); ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--perplexity", type=float, default=50); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); torch.set_num_threads(8)
    show = [int(x) for x in a.show.split(",")]
    cache = f"{a.out}/feats_{a.show.replace(',', '_')}.pkl"
    feats = pickle.load(open(cache, "rb")) if os.path.exists(cache) else extract(show)
    pickle.dump(feats, open(cache, "wb"))
    T, Pm = {}, {}
    for name, *_ in BB:
        print(name, "t-SNE", flush=True)
        T[name] = tsne_rgb([feats[name][i] for i in show], a.n_sub, a.k, a.perplexity, a.seed)
        Pm[name] = [pca_rgb(feats[name][i]) for i in show]
    names = [n for n, *_ in BB]
    figure([(feats["Fill"][i], [T[n][r] for n in names]) for r, i in enumerate(show)], names, f"{a.out}/tsne_rgb.png", names)
    figure([(feats["Fill"][i], [Pm[n][r] for n in names] ) for r, i in enumerate(show)], names, f"{a.out}/pca_rgb.png", names)
    # side by side: PCA vs t-SNE colours per backbone, first shown image
    cols = sum(([f"{n} PCA", f"{n} t-SNE"] for n in names), [])
    figure([(feats["Fill"][i], sum(([Pm[n][r], T[n][r]] for n in names), [])) for r, i in enumerate(show)], cols,
           f"{a.out}/pca_vs_tsne.png", cols)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
