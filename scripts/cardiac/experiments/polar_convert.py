"""EXPLORATORY (idea 3): unfold every CAMUS image into the probe's own coordinates (beam angle x depth).

For each patient and view, the fan geometry is fitted on the scanned region (union of non-zero pixels of all frames):
the two straight edges are fitted as lines, their intersection is the apex, the edge slopes give the angle range and
the furthest scanned pixel gives the depth. Every image / label / sequence of that view is resampled on the polar grid
(angle, depth) -> stored as (W = angle, H = depth[, T]) with spacing (0.308, 0.308) like the originals:
  depth step = 1 native pixel; angle step = 1 native pixel of arc length at 60% of the depth (fan + 20 deg margins).
Images: cubic interpolation; labels: nearest. Geometry saved to geometry.json, so predictions can be folded back
(fold_back) and scored against the ORIGINAL labels.

usage: python -m scripts.cardiac.experiments.polar_convert --src data/CAMUS_processed --dst data/CAMUS_polar [--pids ...]
"""
import argparse, glob, json, os, shutil
from multiprocessing import Pool

import nibabel as nib
import numpy as np
from scipy import ndimage

VIEWS = ("2CH", "4CH")
PX = 0.308


def fit_geometry(mask):
    """mask: (W, H) bool scanned region (x = first axis, y = second axis = depth, apex at small y)."""
    lab, n = ndimage.label(mask)
    if n > 1:
        mask = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    mask = ndimage.binary_fill_holes(mask)
    ys = np.where(mask.any(0))[0]
    rows = [(y, *np.where(mask[:, y])[0][[0, -1]]) for y in ys]
    y_arr = np.array([r[0] for r in rows]); lo = np.array([r[1] for r in rows]); hi = np.array([r[2] for r in rows])
    width = hi - lo
    y_wide = y_arr[np.argmax(width)]
    sel = (y_arr > y_arr[0] + 0.05 * (y_wide - y_arr[0])) & (y_arr < y_arr[0] + 0.9 * (y_wide - y_arr[0]))
    a1, b1 = np.polyfit(y_arr[sel], lo[sel], 1)
    a2, b2 = np.polyfit(y_arr[sel], hi[sel], 1)
    y0 = (b2 - b1) / (a1 - a2)
    x0 = a1 * y0 + b1
    t_lo, t_hi = np.arctan(a1), np.arctan(a2)            # angle from the depth axis, towards +x
    # CAMUS labels often extend PAST the scanned fan (on average 14% of the myocardium lies where the image is black),
    # so the grid covers the fan plus a 20-degree margin on each side and 3% extra depth (outside the fan stays 0,
    # as in the Cartesian images). With this, under 0.2% of the myocardium on average falls outside the grid.
    pad = np.deg2rad(20.0)
    xx, yy = np.nonzero(mask)
    rmax = (float(np.sqrt((xx - x0) ** 2 + (yy - y0) ** 2).max()) + 2) * 1.03
    n_r = int(np.ceil(rmax)) + 1
    n_t = int(np.ceil((t_hi - t_lo + 2 * pad) * 0.6 * rmax)) + 1
    return {"x0": float(x0), "y0": float(y0), "t0": float(t_lo - pad), "t1": float(t_hi + pad), "n_t": n_t, "n_r": n_r}


def polar_coords(g):
    t = np.linspace(g["t0"], g["t1"], g["n_t"])
    r = np.arange(g["n_r"], dtype=np.float64)
    T, R = np.meshgrid(t, r, indexing="ij")
    return np.stack([g["x0"] + R * np.sin(T), g["y0"] + R * np.cos(T)])  # (2, n_t, n_r) source (x, y)


def to_polar(arr, g, order):
    """arr: (W, H) or (W, H, T) -> (n_t, n_r[, T])"""
    c = polar_coords(g)
    if arr.ndim == 2:
        return ndimage.map_coordinates(arr, c, order=order, mode="constant", cval=0)
    return np.stack([ndimage.map_coordinates(arr[..., k], c, order=order, mode="constant", cval=0) for k in range(arr.shape[-1])], -1)


def cart_coords(g, shape):
    """for every native (x, y): fractional (angle index, depth index) on the polar grid, and inside-grid flag."""
    xx, yy = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    dx, dy = xx - g["x0"], yy - g["y0"]
    r = np.sqrt(dx ** 2 + dy ** 2)
    t = np.arctan2(dx, dy)
    ti = (t - g["t0"]) / (g["t1"] - g["t0"]) * (g["n_t"] - 1)
    inside = (ti >= 0) & (ti <= g["n_t"] - 1) & (r <= g["n_r"] - 1) & (dy >= 0)
    return ti, r, inside


def fold_back(probs, g, shape):
    """probs: (C, n_t, n_r) polar class probabilities -> (C, W, H) on the native grid; outside the fan = background."""
    ti, r, inside = cart_coords(g, shape)
    out = np.stack([ndimage.map_coordinates(p, [ti, r], order=1, mode="nearest") for p in probs])
    out[:, ~inside] = 0
    out[0, ~inside] = 1
    return out


def load(p):
    n = nib.load(p)
    a = np.asarray(n.dataobj)
    if a.ndim == 3 and a.shape[-1] == 1 and "sequence" not in p:
        a = a[..., 0]
    return a, n


def save(arr, ref, path, label):
    hdr = ref.header.copy()
    hdr.set_data_dtype(np.uint8)  # images stored as uint8 like the source (float32 was 4x larger: 22 GB, quota hit)
    aff = np.diag([PX, PX, 1.0, 1.0])
    out = arr if label else np.clip(np.rint(arr), 0, 255)
    nib.save(nib.Nifti1Image(out.astype(np.uint8), aff, hdr), path)


def convert_patient(args):
    src, dst, pid = args
    sd, dd = f"{src}/database_nifti/{pid}", f"{dst}/database_nifti/{pid}"
    os.makedirs(dd, exist_ok=True)
    geo = {}
    for f in glob.glob(f"{sd}/*.cfg") + glob.glob(f"{sd}/*.md"):
        shutil.copy(f, dd)
    for v in VIEWS:
        seq, _ = load(f"{sd}/{pid}_{v}_half_sequence.nii")
        ed, _ = load(f"{sd}/{pid}_{v}_ED.nii"); es, _ = load(f"{sd}/{pid}_{v}_ES.nii")
        mask = (seq > 0).any(-1) | (ed > 0) | (es > 0)
        g = fit_geometry(mask); g["shape"] = list(seq.shape[:2]); geo[v] = g
        for name in (f"{pid}_{v}_ED", f"{pid}_{v}_ES", f"{pid}_{v}_half_sequence"):
            for lab in (False, True):
                p = f"{sd}/{name}{'_gt' if lab else ''}.nii"
                a, n = load(p)
                a = np.rint(a.astype(np.float32)) if lab else a.astype(np.float32)
                save(to_polar(a, g, 0 if lab else 3), n, f"{dd}/{name}{'_gt' if lab else ''}.nii", lab)
    json.dump(geo, open(f"{dd}/geometry.json", "w"))
    return pid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/CAMUS_processed"); ap.add_argument("--dst", default="data/CAMUS_polar")
    ap.add_argument("--pids", nargs="*"); ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(f"{a.dst}/database_nifti", exist_ok=True)
    if os.path.isdir(f"{a.src}/database_split") and not os.path.isdir(f"{a.dst}/database_split"):
        shutil.copytree(f"{a.src}/database_split", f"{a.dst}/database_split")
    pids = a.pids or sorted(os.listdir(f"{a.src}/database_nifti"))
    with Pool(a.procs) as pool:
        for i, pid in enumerate(pool.imap_unordered(convert_patient, [(a.src, a.dst, p) for p in pids])):
            if (i + 1) % 25 == 0 or i + 1 == len(pids):
                print(f"{i + 1}/{len(pids)}", flush=True)


if __name__ == "__main__":
    main()
