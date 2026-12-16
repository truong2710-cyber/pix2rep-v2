"""EXPLORATORY, label-free: pseudo-anatomy maps from frozen DINO features.

1) K-means (cosine) on DINO patch tokens of a sample of unlabelled SSL frames -> K cluster centroids.
2) Every SSL frame (training + validation split of the pretraining data) gets a per-pixel cluster id map
   (uint8, same resampled-frame geometry as CAMUSPatchSSL uses before the random patch crop).
The maps are meant to (a) re-weight the Barlow loss so that rare, thin structures (myocardium wall, atrium) are not
swamped by large homogeneous regions, and (b) steer JEPA-style block masking onto those structures. No labels are used.

usage: python -m scripts.cardiac.experiments.explore_dino_clusters --k 8 --out output/dino_clusters
"""
import argparse, os, time
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
from einops import rearrange
from loguru import logger

from pix2repv2.data import camus
from pix2repv2.data.camus import CAMUSPatchSSL, _load_frame, _spacing_2d, _resize_spacing
from pix2repv2.utils import utils
from pix2repv2.utils.utils import Config

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def prep(ds, path, t):
    frame = _load_frame(path, t)
    sp = _spacing_2d(nib.load(path, mmap=True))
    x = torch.tensor(rearrange(frame, "W H -> 1 W H 1"), dtype=torch.float32)
    resize_to = ds.camus_cfg.get("resize_to")
    out_sp = _resize_spacing(sp, x.shape[1], x.shape[2], int(resize_to)) if resize_to else (ds.target_spacing, ds.target_spacing, 1.0)
    x, _ = utils.resample(img=x, spacing_in=sp, spacing_out=out_sp, mode="bilinear")
    x = x[0, :, :, 0]
    lo, hi = torch.quantile(x.flatten()[::7], torch.tensor([0.01, 0.99]))
    return ((x - lo) / (hi - lo + 1e-6)).clamp(0, 1)  # (W, H) in [0,1]


@torch.no_grad()
def tokens(dino, x, device, scale=2.0):
    A, B = x.shape
    h, w = int(round(A * scale / 14)) * 14, int(round(B * scale / 14)) * 14
    xi = F.interpolate(x[None, None].expand(1, 3, A, B).to(device), size=(h, w), mode="bilinear", align_corners=False)
    xi = (xi - MEAN.to(device)) / STD.to(device)
    tok = dino(pixel_values=xi).last_hidden_state[:, 1:]
    return F.normalize(tok[0].float(), dim=1), (h // 14, w // 14)


def kmeans(x, k, iters=25, seed=0):
    g = torch.Generator(device=x.device).manual_seed(seed)
    c = x[torch.randperm(len(x), generator=g, device=x.device)[:k]].clone()
    for _ in range(iters):
        a = (x @ c.T).argmax(1)
        for j in range(k):
            m = a == j
            if m.any():
                c[j] = F.normalize(x[m].mean(0), dim=0)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=8); ap.add_argument("--fit_frames", type=int, default=1500)
    ap.add_argument("--dino", default="facebook/dinov2-base"); ap.add_argument("--out", default="output/dino_clusters")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--overrides", nargs="*", default=[])
    a = ap.parse_args()
    cfg = Config(overrides=a.overrides).cfg
    device = torch.device("cuda")
    from transformers import AutoModel
    dino = AutoModel.from_pretrained(a.dino).eval().to(device)
    os.makedirs(a.out, exist_ok=True)
    splits = {s: CAMUSPatchSSL(cfg=cfg, split=s) for s in ("training", "validation")}
    rng = np.random.default_rng(0)
    pool = []
    tr = splits["training"].slice_indices
    for i in rng.choice(len(tr), min(a.fit_frames, len(tr)), replace=False):
        path, t = tr[i]
        tk, _ = tokens(dino, prep(splits["training"], path, t), device)
        pool.append(tk[torch.randperm(len(tk), device=device)[:200]])
    cent = kmeans(torch.cat(pool), a.k)
    torch.save(cent.cpu(), f"{a.out}/centroids_k{a.k}.pt")
    logger.info(f"fitted K={a.k} centroids on {sum(len(p) for p in pool)} tokens")
    t0 = time.time(); cnt = np.zeros(a.k)
    for s, ds in splits.items():
        by_path = {}
        for path, t in ds.slice_indices:
            by_path.setdefault(path, []).append(t)
        for n, (path, ts) in enumerate(by_path.items()):
            fn = f"{a.out}/{os.path.basename(path).split('.')[0]}_k{a.k}.npy"
            if os.path.exists(fn):
                continue
            maps = []
            for t in ts[: a.limit or None]:
                x = prep(ds, path, t)
                tk, (hp, wp) = tokens(dino, x, device)
                lab = (tk @ cent.T).argmax(1).reshape(hp, wp)
                lab = F.interpolate(lab[None, None].float(), size=x.shape, mode="nearest")[0, 0].byte().cpu().numpy()
                cnt += np.bincount(lab.reshape(-1), minlength=a.k)
                maps.append(lab)
            np.save(fn, np.stack(maps))
            if n % 50 == 0:
                logger.info(f"{s}: {n}/{len(by_path)} sequences ({time.time()-t0:.0f}s)")
    np.save(f"{a.out}/cluster_freq_k{a.k}.npy", cnt / cnt.sum())
    logger.info(f"done; cluster frequencies {np.round(cnt/cnt.sum(),3).tolist()}")


if __name__ == "__main__":
    main()
