"""EXPLORATORY (idea 5): "fake hearts from masks". --texture synthetic (v1): rendered textures; --texture real (v2):
real background + real speckle quilted per structure (see render_real_texture). From each manual ED/ES label of the selected 1% patients, make
N synthetic (image, label) pairs: strongly deform the label (random affine + smooth elastic warp), then RENDER an
ultrasound-like image from the deformed label alone (random per-structure brightness, smooth tissue texture,
correlated speckle, depth attenuation, log compression), inside the real image's scanned fan. The real image's
pixels are never used, only its fan shape and pixel spacing.

Output: OUT/<pid>/<pid>_<view>_<ED|ES>_synth.nii and _synth_gt.nii, N frames each (W, H, N), same spacing as the source.
usage: python -m scripts.cardiac.experiments.explore_synth --out output/synth/v1 --n 10 --pids patient0037 ...
"""
import argparse, os

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

D = "data/CAMUS_processed/database_nifti"
PIDS = ["patient0037", "patient0457", "patient0120", "patient0096", "patient0479", "patient0028", "patient0326",
        "patient0205", "patient0296", "patient0498", "patient0088"]


def fan_of(img):
    m = img > 0
    m = ndi.binary_closing(m, iterations=3)
    lab, n = ndi.label(m)
    if n > 1:
        m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return ndi.binary_fill_holes(m)


def deform(gt, rng, sp):
    """Random affine (rotation +-20 deg, anisotropic scale 0.75-1.25, shear +-0.15, shift +-8 mm) about the heart
    centre + elastic field (smoothness ~12 mm, amplitude up to ~6 mm). Nearest-neighbour on the label."""
    W, H = gt.shape
    c = np.array(ndi.center_of_mass(gt > 0))
    a = np.deg2rad(rng.uniform(-20, 20))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    S = np.diag(rng.uniform(0.75, 1.25, 2)); Sh = np.array([[1, rng.uniform(-.15, .15)], [rng.uniform(-.15, .15), 1]])
    A = np.linalg.inv(R @ S @ Sh)  # output -> input
    shift = rng.uniform(-8, 8, 2) / sp
    xx, yy = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
    p = np.stack([xx - c[0] - shift[0], yy - c[1] - shift[1]])
    q = np.einsum("ij,jwh->iwh", A, p) + c[:, None, None]
    sig = 12 / sp; amp = rng.uniform(2, 6) / sp
    for k in range(2):
        f = ndi.gaussian_filter(rng.standard_normal((W, H)), sig)
        q[k] += f / (np.abs(f).max() + 1e-8) * amp
    return ndi.map_coordinates(gt, q, order=0, mode="constant", cval=0)


def render(gt, fan, rng, sp):
    W, H = gt.shape
    # per-structure mean brightness (0..1 before log compression): blood dark, myocardium bright, tissue in between
    tissue = rng.uniform(0.08, 0.35)
    myo = min(1.0, tissue * (rng.uniform(1.6, 3.2) if rng.random() < 0.8 else rng.uniform(0.9, 1.3)))  # usually brighter
    mean = {0: tissue, 1: rng.uniform(0.0, 0.1), 2: myo, 3: rng.uniform(0.0, 0.12)}
    base = np.vectorize(mean.get)(gt).astype(np.float32)
    if rng.random() < 0.6:  # bright pericardium just outside the myocardium
        myo_m = gt == 2
        rim = ndi.binary_dilation(myo_m, iterations=max(1, int(rng.uniform(0.8, 2.0) / sp))) & ~myo_m & (gt == 0)
        base[rim] = min(1.0, myo * rng.uniform(1.1, 1.6))
    base = ndi.gaussian_filter(base, rng.uniform(0.5, 2.0) / sp)  # soft edges
    # smooth tissue texture: low-frequency multiplicative field + a few bright reflectors outside the cavities
    tex = np.exp(rng.uniform(0.2, 0.5) * ndi.gaussian_filter(rng.standard_normal((W, H)), rng.uniform(1.5, 4) / sp) * 6)
    img = base * tex
    refl = (rng.random((W, H)) < rng.uniform(1e-4, 6e-4)) & (gt != 1) & (gt != 3)
    img += ndi.gaussian_filter(refl.astype(np.float32), 0.8 / sp) * rng.uniform(5, 20)
    # depth attenuation from the probe (top of the fan)
    ys = np.where(fan.any(0))[0]; y0 = ys.min()
    depth = np.clip((np.arange(H) - y0) * sp, 0, None)[None, :]
    img *= np.exp(-rng.uniform(0.0, 0.015) * depth) * (1 + rng.uniform(0, 0.5) * depth / max(depth.max(), 1))
    # correlated speckle: complex Gaussian noise blurred more laterally than axially, Rayleigh envelope
    sl, sa = rng.uniform(0.3, 0.7) / sp, rng.uniform(0.12, 0.3) / sp
    z = ndi.gaussian_filter(rng.standard_normal((W, H)), (sl, sa)) + 1j * ndi.gaussian_filter(rng.standard_normal((W, H)), (sl, sa))
    env = np.abs(z); env /= env.mean()
    w = rng.uniform(0.4, 0.9); env = (1 - w) + w * env  # softer speckle than a pure Rayleigh envelope
    img = img * env + rng.uniform(0.0, 0.03) * np.abs(rng.standard_normal((W, H)))
    k = rng.uniform(3, 30)
    img = np.log1p(k * img) / np.log1p(k * np.percentile(img[fan], 99.5))
    img = np.clip(img, 0, 1) * 255
    img[~fan] = 0
    return img.astype(np.float32)


def quilt(target, src, src_mask, rng, sp, patch_mm=6.0):
    """Fill `target` (bool mask) with small patches cut from `src` inside `src_mask`, overlap-added with a Hann window
    (random patch for every half-patch step), so the region gets real speckle/texture of that structure."""
    W, H = target.shape
    out = np.zeros((W, H), np.float32); wsum = np.zeros((W, H), np.float32)
    for mm in (patch_mm, patch_mm / 2, patch_mm / 4):
        P = max(4, int(round(mm / sp)) // 2 * 2)
        ok = ndi.binary_erosion(src_mask, np.ones((P, P), bool))
        cx, cy = np.nonzero(ok)
        if len(cx) >= 10: break
    if len(cx) < 10:  # tiny structure: fall back to its mean intensity
        out[target] = src[src_mask].mean() if src_mask.any() else 0
        return out
    from scipy.signal.windows import tukey
    win = (np.outer(tukey(P, 0.4), tukey(P, 0.4)) + 1e-3).astype(np.float32)  # flat top: little averaging
    xs, ys = np.nonzero(target)
    h = max(2, int(P * 0.75))
    for x0 in range(xs.min() - h, xs.max() + h + 1, h):
        for y0 in range(ys.min() - h, ys.max() + h + 1, h):
            k = rng.integers(len(cx)); sx, sy = cx[k] - h, cy[k] - h
            a0, a1, b0, b1 = max(0, x0), min(W, x0 + P), max(0, y0), min(H, y0 + P)
            if a0 >= a1 or b0 >= b1: continue
            pa = src[sx + (a0 - x0): sx + (a1 - x0), sy + (b0 - y0): sy + (b1 - y0)]
            ww = win[a0 - x0: a1 - x0, b0 - y0: b1 - y0]
            out[a0:a1, b0:b1] += pa * ww; wsum[a0:a1, b0:b1] += ww
    out = np.where(wsum > 1e-3, out / np.maximum(wsum, 1e-3), 0)
    return np.where(target, out, 0).astype(np.float32)


def detail_of(img, fan, sp):
    """Real speckle detail = image / its local (3 mm) mean, inside the fan: brightness-free, ~1 on average."""
    w = ndi.gaussian_filter(fan.astype(np.float32), 3 / sp)
    loc = ndi.gaussian_filter(img * fan, 3 / sp) / np.maximum(w, 1e-3)
    return np.clip(img / np.maximum(loc, 1.0), 0, 4).astype(np.float32)


def level(tgt, mean, rel_sd, rng, sp, scale_mm):
    """Smooth brightness field over a structure: its real mean x (1 + smooth random variation)."""
    f = ndi.gaussian_filter(rng.standard_normal(tgt.shape), scale_mm / sp)
    f /= np.abs(f).max() + 1e-8
    return np.clip(mean * (1 + rel_sd * f), 0, 255).astype(np.float32)


def render_real_texture(g, fan, srcs, rng, sp, own):
    """v2: background = the REAL source image itself (own = its (image, label, fan)); where its own heart was, and in
    every structure of the deformed label g, the image = smooth brightness (the structure's real mean, smoothly varied)
    x REAL speckle detail quilted from that structure in the source image (p=0.5) or another of the patient's 4 manual
    images (srcs). Seams between structures blurred by 0.5-1.5 mm."""
    oi, ol, of = own
    edge = rng.uniform(0.5, 1.5) / sp  # real echo edges are blurred: soften the seams between structures
    heart = ndi.binary_dilation(ol > 0, iterations=int(2 / sp))
    bgm = (ol == 0) & of & ~heart
    fill = level(heart, oi[bgm].mean(), 0.4, rng, sp, 8) * quilt(heart & fan, detail_of(oi, of, sp), bgm, rng, sp, 6.0)
    bg = np.where(heart, fill, oi)
    soft0 = ndi.gaussian_filter(((g == 0) & fan).astype(np.float32), edge)
    img = bg * soft0; wts = soft0.copy()
    for c in (1, 2, 3):
        tgt = g == c
        if not tgt.any(): continue
        si, sl, sf = own if rng.random() < 0.5 else srcs[rng.integers(len(srcs))]
        smask = (sl == c) & sf
        if smask.sum() < 50:
            si, sl, sf = own; smask = (sl == c) & sf
        m = si[smask].mean() * rng.uniform(0.8, 1.25)
        lev = level(tgt, m, 0.6 if c == 2 else 0.3, rng, sp, 6 if c == 2 else 10)  # walls: patchy, like real dropout
        soft = ndi.gaussian_filter(tgt.astype(np.float32), edge)
        img += lev * quilt(ndi.binary_dilation(tgt, iterations=3 + int(3 * edge)), detail_of(si, sf, sp), smask, rng, sp, 5.0 if c == 2 else 8.0) * soft
        wts += soft
    img = np.where(wts > 1e-3, img / np.maximum(wts, 1e-3), 0)
    img[~fan] = 0
    return np.clip(img, 0, 255).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--pids", nargs="*", default=PIDS); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--texture", default="synthetic", choices=["synthetic", "real"])
    a = ap.parse_args()
    for pid in a.pids:
        os.makedirs(f"{a.out}/{pid}", exist_ok=True)
        srcs = []  # the patient's own 4 manual (image, label, fan): texture sources for --texture real
        for v_ in ("2CH", "4CH"):
            for i_ in ("ED", "ES"):
                im_ = np.asarray(nib.load(f"{D}/{pid}/{pid}_{v_}_{i_}.nii").dataobj).squeeze().astype(np.float32)
                gt_ = np.rint(np.asarray(nib.load(f"{D}/{pid}/{pid}_{v_}_{i_}_gt.nii").dataobj).squeeze().astype(np.float32)).astype(np.int16)
                srcs.append((im_, gt_, fan_of(im_)))
        for view in ("2CH", "4CH"):
            for inst in ("ED", "ES"):
                ni = nib.load(f"{D}/{pid}/{pid}_{view}_{inst}.nii")
                img = np.asarray(ni.dataobj).squeeze().astype(np.float32)
                gt = np.rint(np.asarray(nib.load(f"{D}/{pid}/{pid}_{view}_{inst}_gt.nii").dataobj).squeeze().astype(np.float32)).astype(np.int16)
                sp = float(ni.header.get_zooms()[0]); fan = fan_of(img)
                rng = np.random.default_rng([a.seed, int(pid[-4:]), view == "4CH", inst == "ES"])
                ims, gts = [], []
                for _ in range(a.n):
                    g = deform(gt, rng, sp)
                    ims.append(render_real_texture(g, fan, srcs, rng, sp, (img, gt, fan)) if a.texture == "real" else render(g, fan, rng, sp))
                    gts.append(g.astype(np.uint8))
                aff = ni.affine
                nib.save(nib.Nifti1Image(np.stack(ims, -1), aff), f"{a.out}/{pid}/{pid}_{view}_{inst}_synth.nii")
                nib.save(nib.Nifti1Image(np.stack(gts, -1), aff), f"{a.out}/{pid}/{pid}_{view}_{inst}_synth_gt.nii")
        print(pid, "done", flush=True)


if __name__ == "__main__":
    main()
