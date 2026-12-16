"""EXPLORATORY: choose WHICH training patients to label (cold start, no label used), from frozen Pix2Rep features.

Every official training patient is embedded with the frozen pretrained backbone: each of its 4 annotated-instant images
(2CH/4CH x ED/ES; only the IMAGES are read) is resampled to 0.6 mm and rescaled like at test, the per-pixel features are
averaged inside the ultrasound sector, ED/ES are averaged per view, each view vector is L2-normalised and the two views
are concatenated. Then n patients are picked:
  kmeans{s}: k-means (k = n, seed s) on the embeddings, the patient closest to each centroid
  fps{s}   : farthest-point sampling (cosine), starting from the patient closest to k-means seed s's first centroid
Writes output/select/{method}.json (list of patient ids) + the embeddings.
"""
import argparse, json, os

import numpy as np
import torch
import torchio as tio
from einops import rearrange

from pix2repv2.data.camus import CAMUS_INSTANTS, CAMUS_VIEWS, _load_frame, _patient_dir, _resolve_nifti, _spacing_2d, read_camus_split
from pix2repv2.finetuning_module import Pix2Repv2FinetuningModule
from pix2repv2.utils import utils
from pix2repv2.utils.utils import Config
import nibabel as nib

CAP = ["pretraining.backbone.params.max_channels=512", "pretraining.backbone.params.out_channels_repr=512"]
PRETRAIN = "output/lightning_logs/pretraining/cardiac/pretrain_CAMUS_fovfull_cap512mask_rescaled/checkpoints/best.ckpt"


def kmeans(x, k, seed, iters=100):
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), k, replace=False)]
    for _ in range(iters):
        a = ((x[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        c2 = np.stack([x[a == j].mean(0) if (a == j).any() else c[j] for j in range(k)])
        if np.allclose(c, c2):
            break
        c = c2
    return c, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", default="output/select")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    emb_path = f"{a.out}/embeddings.npz"
    root = os.environ["CAMUS_DATASET_FOLDER"]
    pids = read_camus_split(root, "training")
    if not os.path.exists(emb_path):
        cfg = Config(overrides=CAP).cfg
        dev = torch.device("cuda")
        bb = Pix2Repv2FinetuningModule.load_from_checkpoint(PRETRAIN, cfg=cfg, strict=False).backbone.eval().to(dev)
        rescale = tio.RescaleIntensity(out_min_max=(0, 1), percentiles=(1, 99))
        E = []
        with torch.no_grad():
            for i, pid in enumerate(pids):
                views = []
                for view in CAMUS_VIEWS:
                    vs = []
                    for inst in CAMUS_INSTANTS:
                        path = _resolve_nifti(os.path.join(_patient_dir(root, pid), f"{pid}_{view}_{inst}"))
                        x0 = torch.tensor(rearrange(_load_frame(path, None), "W H -> 1 W H 1"), dtype=torch.float32)
                        x, _ = utils.resample(img=x0, spacing_in=_spacing_2d(nib.load(path, mmap=True)), spacing_out=(0.6, 0.6, 1.0), mode="bicubic")
                        valid = (x[0, :, :, 0] > 1).to(dev)
                        x = rescale(tio.Subject(image=tio.ScalarImage(tensor=x)))["image"].data
                        f = bb(rearrange(x, "C W H D -> D C W H").to(dev))[0]  # (F, W, H)
                        vs.append(f[:, valid].mean(1))
                    v = torch.stack(vs).mean(0)
                    views.append(torch.nn.functional.normalize(v, dim=0))
                E.append(torch.cat(views).cpu().numpy())
                if i % 50 == 0:
                    print(i, flush=True)
        np.savez(emb_path, emb=np.stack(E), pids=np.array(pids))
    d = np.load(emb_path)
    X, P = d["emb"], list(d["pids"])
    assert P == list(pids)
    for s in range(3):
        c, assign = kmeans(X, a.n, seed=s)
        chosen = [P[int(((X - c[j]) ** 2).sum(1).argmin())] for j in range(a.n)]
        sizes = [int((assign == j).sum()) for j in range(a.n)]
        json.dump(chosen, open(f"{a.out}/kmeans{s}.json", "w"))
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
        idx = [P.index(chosen[0])]
        while len(idx) < a.n:
            sim = Xn @ Xn[idx].T
            idx.append(int(sim.max(1).argmin()))
        json.dump([P[i] for i in idx], open(f"{a.out}/fps{s}.json", "w"))
        print(f"seed {s}: kmeans {chosen} cluster sizes {sizes} | fps {[P[i] for i in idx]}")


if __name__ == "__main__":
    main()
