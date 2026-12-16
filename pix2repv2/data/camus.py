"""CAMUS (2D echocardiography) datasets for Pix2Rep-v2.

Dataset layout (as distributed, or after `scripts/preprocessing/CAMUS/CAMUS_preprocess.py`):

    $CAMUS_DATASET_FOLDER/
        database_nifti/patientXXXX/
            patientXXXX_{2CH,4CH}_{ED,ES}.nii[.gz]                  (W, H)     2D image
            patientXXXX_{2CH,4CH}_{ED,ES}_gt.nii[.gz]               (W, H)     2D label map
            patientXXXX_{2CH,4CH}_half_sequence.nii[.gz]            (W, H, T)  ED -> ES frames
            patientXXXX_{2CH,4CH}_half_sequence_gt.nii[.gz]         (W, H, T)
            Info_{2CH,4CH}.cfg
        database_split/subgroup_{training,validation,testing}.txt  (400 / 50 / 50 patients)

Labels: 0 = background, 1 = LV endocardium (cavity), 2 = LV myocardium, 3 = left atrium.

Main differences with the cine-MRI datasets (ACDC, M&Ms, M&Ms-2):
    - Images are 2D (no slice dimension): ED/ES images are 2D NIfTIs, sequences are (W, H, T).
    - Native pixel spacing is very fine (0.308 mm, isotropic) and image sizes vary a lot
      (from ~320x290 to ~1180x970 pixels). All images are therefore resampled to a common
      spacing (`cfg.data.camus.target_spacing`, 0.6 mm by default), *including during
      pretraining*, so that 128x128 patches cover a similar anatomical extent at all stages.
    - Everything outside the ultrasound sector (cone) is exactly zero. Patches are sampled
      with their center inside the sector to avoid feeding empty patches to the network.
    - Ultrasound-specific photometric augmentation (multiplicative speckle-like noise) is added
      and intensity inversion is reduced/disabled (inverted B-mode images never occur in practice).
    - CAMUS ships an official train/val/test split, so no random slice-level validation split is used.
"""

import json
import math
import os
import random

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
import torchio as tio
from einops import rearrange
from loguru import logger
from scipy.ndimage import binary_erosion, binary_fill_holes, distance_transform_edt, gaussian_filter
from torch.utils.data import Dataset

from pix2repv2.utils import utils
from pix2repv2.utils.augmentations import (
    RandomInvert,
    RandomRescaleIntensity,
    RandomSpeckleNoise,
)

CAMUS_VIEWS = ("2CH", "4CH")
CAMUS_INSTANTS = ("ED", "ES")
CAMUS_SPLITS = ("training", "validation", "testing")
CAMUS_QUALITIES = ("Good", "Medium", "Poor")

PATCH_SIZE = 128
# Images are stored in [0, 255]; anything above this threshold is considered inside the sector.
SECTOR_THRESHOLD = 1.0


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _camus_cfg(cfg) -> dict:
    """Returns the CAMUS-specific config block (cfg.data.camus) with defaults filled in."""
    defaults = {
        "target_spacing": 0.6,
        # If set (e.g. 128): resize every full image to (resize_to, resize_to) instead of resampling
        # to `target_spacing` + cropping random patches (null = original pipeline).
        "resize_to": None,
        # Finetuning patch size (default 128). Set equal to resize_to (e.g. 224) to train on whole images.
        "patch_size": PATCH_SIZE,
        # Side of the square pretraining patch after resizing (default 128; e.g. 224 for 224x224 pretraining).
        "pretrain_patch_size": PATCH_SIZE,
        # Finetuning with near-whole crops as in pretraining (null = off): a square of side U(min, max) x the image's
        # shorter side is cut out and resized to `patch_size`; test images are rescaled to that same scale.
        "finetune_crop_min": None,
        "finetune_crop_max": None,
        "finetune_crop_p": None,  # EXPLORATORY mixed scale: with near-whole crops on, P(near-whole) per sample; else a plain patch (test at target_spacing)
        "fda_p": 0.0,  # EXPLORATORY: P(low-frequency Fourier amplitude mixed with an UNLABELLED training patient's image)
        "fda_beta": 0.05,
        "finetune_affine_rot": 0.0,  # EXPLORATORY: max random rotation (degrees) in fine-tuning (applied with the elastic grid)
        "finetune_affine_scale": 0.0,
        "finetune_flip_p": 0.0,
        "selected_patients_file": None,  # EXPLORATORY: json list of the labelled training patients (overrides the seed)  # EXPLORATORY: P(left-right mirror) of a fine-tuning patch (test images are never mirrored)  # EXPLORATORY: max anisotropic scaling, factors U(1 - s, 1 + s) per axis  # half-size of the swapped low-frequency window, as a fraction of the patch side
        "full_context": False,
        "full_context_augment": False,
        # EXPLORATORY: training split only (validation keeps ED/ES). `train_sequence_gt_dir` = folder of
        # {pid}/{pid}_{view}_half_sequence_gt.nii label files: train on every half-sequence frame with those labels.
        # `train_repeat` = repeat the training list (same images, more steps per epoch: a step-count control).
        "train_sequence_gt_dir": None,
        "train_repeat": 1,
        "train_synthetic_dir": None,  # EXPLORATORY (idea 5): synthetic pairs from explore_synth.py
        "train_synthetic_n": 0,
        "train_pseudo_list": None,  # EXPLORATORY: self-training pseudo-label list (explore_pseudo_write.py)
        "views": list(CAMUS_VIEWS),
        "use_half_sequence_gt": False,
        "speckle_noise_std": 0.15,
        "speckle_noise_p": 0.3,
        "pretraining_random_invert_p": 0.1,
        "finetuning_random_invert_p": 0.0,
    }
    user_cfg = cfg.data.get("camus", None) if "data" in cfg else None
    if user_cfg is not None:
        defaults.update({k: v for k, v in user_cfg.items()})
    return defaults


def _resize_spacing(
    spacing_in: tuple[float, float, float], W: int, H: int, size: int
) -> tuple[float, float, float]:
    """`spacing_out` that makes `utils.resample` return exactly a (size, size) image.

    Lets us "just resize" the full image to size x size while reusing `utils.resample`, whose
    returned `actual_spacing_out` is what the evaluation script uses to resample predictions back
    to the original grid.
    """
    return (
        spacing_in[0] * (W - 1) / (size - 1),
        spacing_in[1] * (H - 1) / (size - 1),
        1.0,
    )


def _resolve_nifti(path_without_ext: str) -> str:
    """Returns `<path>.nii` (preprocessed, uncompressed, mmap-able) if it exists, otherwise
    `<path>.nii.gz` (raw CAMUS release)."""
    for ext in (".nii", ".nii.gz"):
        if os.path.exists(path_without_ext + ext):
            return path_without_ext + ext
    raise FileNotFoundError(f"Neither {path_without_ext}.nii nor .nii.gz exists")


def _patient_dir(data_folder_path: str, pid: str) -> str:
    return os.path.join(data_folder_path, "database_nifti", pid)


def read_camus_split(data_folder_path: str, split: str) -> list[str]:
    """Reads the official CAMUS split file and returns the list of patient ids."""
    assert split in CAMUS_SPLITS, f"split must be one of {CAMUS_SPLITS}, got {split}"
    # Optional alternative split (e.g. CAMUS_SPLIT_VARIANT=m25: 300/100/100 patients, see
    # scripts/cardiac/experiments/make_m25_split.py). Default: the official 400/50/50 split.
    variant = os.environ.get("CAMUS_SPLIT_VARIANT", "")
    suffix = f"_{variant}" if variant else ""
    split_file = os.path.join(
        data_folder_path, "database_split", f"subgroup_{split}{suffix}.txt"
    )
    with open(split_file) as f:
        return sorted(line.strip() for line in f if line.strip())


def parse_camus_info_cfg(info_path: str) -> dict[str, str]:
    infos = {}
    with open(info_path) as f:
        for line in f:
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            infos[key.strip()] = value.strip()
    return infos


def _spacing_2d(nii: nib.Nifti1Image) -> tuple[float, float, float]:
    """In-plane spacing (sw, sh) + a dummy depth spacing of 1.0 to match the (C, W, H, D)
    convention used by `utils.resample` (the 3rd zoom of sequences is time, not space)."""
    zooms = nii.header.get_zooms()
    return (float(zooms[0]), float(zooms[1]), 1.0)


def _load_frame(path: str, t: int | None) -> np.ndarray:
    """Lazily loads a single 2D frame (W, H) from a 2D image or a (W, H, T) sequence."""
    nii = nib.load(path, mmap=True)
    if t is None:
        frame = np.asarray(nii.dataobj)
        if frame.ndim == 3:  # some writers keep a singleton 3rd dim
            frame = frame[..., 0]
    else:
        frame = np.asarray(nii.dataobj[:, :, t])
    return frame.astype(np.float32)


def _temporal_frames(img_path: str, n: int) -> np.ndarray:
    """EXPLORATORY (temporal input): the annotated ED/ES frame + its n-1 neighbours inside the half sequence, as
    (W, H, n) channels. ED/ES is one end of the half sequence, so the neighbours are taken towards its inside."""
    ref = _load_frame(img_path, None)
    pid, view, _ = os.path.basename(img_path).split(".")[0].split("_")
    seq_path = _resolve_nifti(os.path.join(os.path.dirname(img_path), f"{pid}_{view}_half_sequence"))
    T = nib.load(seq_path).shape[-1]
    start = 0 if np.array_equal(_load_frame(seq_path, 0), ref) else T - 1
    assert np.array_equal(_load_frame(seq_path, start), ref), img_path
    frames = [min(k, T - 1) if start == 0 else max(T - 1 - k, 0) for k in range(n)]
    return np.stack([ref] + [_load_frame(seq_path, f) for f in frames[1:]], axis=-1)


def _drop_myo(gt: torch.Tensor) -> torch.Tensor:
    """CAMUS labels {0 bg, 1 LV, 2 MYO, 3 LA} -> {0 bg + MYO, 1 LV, 2 LA}."""
    out = gt.clone()
    out[gt == 2] = 0
    out[gt == 3] = 2
    return out


def sector_mask(frame: torch.Tensor) -> torch.Tensor:
    """Binary mask of the ultrasound sector, from a (C, W, H, D) image in [0, 255].
    Pixels outside the cone are exactly zero; dark pixels inside the cone (e.g. blood pool)
    are recovered by hole filling."""
    mask = frame[0, :, :, 0].numpy() > SECTOR_THRESHOLD
    mask = binary_fill_holes(mask)
    return torch.from_numpy(mask).to(torch.int32)[None, :, :, None]


def fill_outside(img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """EXPLORATORY (data.camus.fill_outside): replaces everything outside the ultrasound sector by a smooth
    continuation of the image (push-pull pyramid fill: masked averages over a Gaussian-like pyramid, coarse levels
    fill the holes of finer ones), so the network never sees the sharp black cone edge.
    img (C, W, H, 1) float, mask (1, W, H, 1) {0, 1} -> (C, W, H, 1); inside the sector the image is unchanged."""
    x, m = img[..., 0].float(), mask[..., 0].float()
    xs, ms = [x * m], [m]
    while min(xs[-1].shape[1:]) > 2:
        xs.append(F.avg_pool2d(xs[-1][None], 2, ceil_mode=True)[0])
        ms.append(F.avg_pool2d(ms[-1][None], 2, ceil_mode=True)[0])
    cur = torch.where(ms[-1] > 0, xs[-1] / ms[-1].clamp_min(1e-8), xs[-1].sum() / ms[0].sum().clamp_min(1))
    for xl, ml in zip(reversed(xs[:-1]), reversed(ms[:-1])):
        up = F.interpolate(cur[None], size=xl.shape[1:], mode="bilinear", align_corners=False)[0]
        cur = ml * (xl / ml.clamp_min(1e-8)) + (1 - ml) * up
    return (m * x + (1 - m) * cur)[..., None].to(img.dtype)


def _apply_fill(camus_cfg, img: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """With data.camus.fill_outside, fills outside the sector; with data.camus.mask_channel, appends the sector
    mask as a last input channel (values 0/1) so the model still knows where the real boundary is.
    img (C, W, H, 1) in [0, 255] (before intensity rescaling)."""
    if not camus_cfg.get("fill_outside") and not camus_cfg.get("mask_channel"):
        return img
    if mask is None:
        mask = sector_mask(img)
    # resampling blends the outermost sector pixels with the black outside: drop that dark rim (2 px) before filling
    mask = torch.from_numpy(binary_erosion(mask[0, :, :, 0].numpy() > 0, iterations=2)).to(torch.int32)[None, :, :, None]
    out = img
    if camus_cfg.get("fill_outside"):
        out = fill_outside(img, mask)
        mode = camus_cfg.get("fill_mode", "pushpull")
        if mode == "random":  # EXPLORATORY (Dec 16): a different fill per call (per SSL view / per sample)
            mode = random.choice(["pushpull", "polar", "speckle"])
        if mode == "mirror":
            out = mirror_outside(img, mask, out)
        elif mode == "polar":
            out = polar_mirror_outside(img, mask, out)
        elif mode == "speckle":
            out = speckle_outside(img, mask, out)
        elif mode == "polar_speckle":
            out = speckle_outside(img, mask, polar_mirror_outside(img, mask, out), only_far=True)
    if camus_cfg.get("mask_channel"):
        mc = mask.to(out.dtype)
        sig = float(camus_cfg.get("mask_blur") or 0)
        if sig > 0:  # EXPLORATORY: soft mask channel (no sharp 0/1 step)
            mc = torch.from_numpy(gaussian_filter(mc[0, :, :, 0].numpy(), sig)).to(out.dtype)[None, :, :, None]
        out = torch.cat([out, mc], dim=0)
    return out


def mirror_outside(img: torch.Tensor, mask: torch.Tensor, smooth: torch.Tensor) -> torch.Tensor:
    """EXPLORATORY (data.camus.fill_mode=mirror): every pixel outside the sector takes the value of its mirror image
    across the nearest sector-boundary point (r = 2b - p), so the speckle texture continues across the border; where
    the mirror point falls outside the sector too, the smooth push-pull fill `smooth` is used, blended in between 8 and 24 px."""
    m = mask[0, :, :, 0].numpy() > 0
    dist, idx = distance_transform_edt(~m, return_indices=True)
    W, H = m.shape
    pi, pj = np.mgrid[0:W, 0:H]
    ri, rj = 2 * idx[0] - pi, 2 * idx[1] - pj
    ok = (ri >= 0) & (ri < W) & (rj >= 0) & (rj < H)
    ri, rj = np.clip(ri, 0, W - 1), np.clip(rj, 0, H - 1)
    ok &= m[ri, rj]
    x = img[..., 0].numpy()
    mir = x[:, ri, rj]
    w = np.clip(1.5 - dist / 16.0, 0, 1) * ok  # pure mirror up to 8 px, fades into the smooth fill by 24 px
    sm = smooth[..., 0].numpy()
    out = np.where(m[None], x, w[None] * mir + (1 - w[None]) * sm)
    return torch.from_numpy(out.astype(np.float32))[..., None].to(img.dtype)


def _sector_geometry(m: np.ndarray):
    """Apex (w0, h0) and polar coordinates of every pixel for a sector mask m (W, H) with the probe apex at small H.
    Returns r, theta (0 = straight down the depth axis), the sector's angular edges and its far radius per angle bin."""
    W, H = m.shape
    ws, hs = np.nonzero(m)
    h0 = hs.min(); top = ws[hs <= h0 + 2]; w0 = top.mean()
    pw, ph = np.mgrid[0:W, 0:H]
    r = np.hypot(pw - w0, ph - h0); th = np.arctan2(pw - w0, ph - h0)
    t_in = th[m]; lo, hi = np.percentile(t_in, 0.5), np.percentile(t_in, 99.5)
    nb = 180; bins = np.linspace(lo, hi, nb + 1)
    bi = np.clip(np.digitize(th, bins) - 1, 0, nb - 1)
    rmax = np.zeros(nb)
    np.maximum.at(rmax, bi[m], r[m])
    rmax = np.maximum(rmax, 1)
    return w0, h0, r, th, lo, hi, bins, rmax


def polar_mirror_outside(img: torch.Tensor, mask: torch.Tensor, smooth: torch.Tensor) -> torch.Tensor:
    """EXPLORATORY (data.camus.fill_mode=polar, Dec 16): reflection in polar coordinates around the probe apex, which
    follows the fan geometry: beyond a side edge, theta -> 2*edge - theta (same depth r); beyond the far arc,
    r -> 2*rmax(theta) - r (same angle). The depth profile (gain) and speckle orientation continue across the border.
    Where the reflected point is not in the sector (or the image), the smooth push-pull fill is used, with a soft blend."""
    from scipy.ndimage import map_coordinates
    m = mask[0, :, :, 0].numpy() > 0
    if m.sum() < 100:
        return smooth
    w0, h0, r, th, lo, hi, bins, rmax = _sector_geometry(m)
    t2 = np.where(th > hi, 2 * hi - th, np.where(th < lo, 2 * lo - th, th))
    bi = np.clip(np.digitize(t2, bins) - 1, 0, len(rmax) - 1)
    rm = rmax[bi]
    r2 = np.where(r > rm, 2 * rm - r, r)
    sw, sh = w0 + r2 * np.sin(t2), h0 + r2 * np.cos(t2)
    W, H = m.shape
    cw, ch = np.clip(sw, 0, W - 1), np.clip(sh, 0, H - 1)
    ok = (sw >= 0) & (sw <= W - 1) & (sh >= 0) & (sh <= H - 1) & (r2 > 0) & (np.abs(t2 - th) < (hi - lo))
    ok &= map_coordinates(m.astype(np.float32), [cw, ch], order=0) > 0.5
    x = img[..., 0].float().numpy()
    mir = np.stack([map_coordinates(c, [cw, ch], order=1) for c in x])
    okf = gaussian_filter(ok.astype(np.float32), 4) * ok  # soft edge where the reflection becomes invalid
    sm = smooth[..., 0].float().numpy()
    out = np.where(m[None], x, okf[None] * mir + (1 - okf[None]) * sm)
    return torch.from_numpy(out.astype(np.float32))[..., None].to(img.dtype)


def speckle_outside(img: torch.Tensor, mask: torch.Tensor, base: torch.Tensor, only_far: bool = False) -> torch.Tensor:
    """EXPLORATORY (data.camus.fill_mode=speckle, Dec 16): the outside becomes `base` (smooth fill) times synthetic
    speckle whose statistics match the sector near its border: multiplicative Gamma noise with the coefficient of
    variation of img/local-mean measured in a 16-px band inside the border, spatially correlated like the in-sector
    speckle (Gaussian blur sigma from the residual's lag-1 autocorrelation, 0.7-2.5 px). New noise on every call.
    only_far: keep `base` (e.g. a polar mirror) near the border and add speckle only further out."""
    m = mask[0, :, :, 0].numpy() > 0
    if m.sum() < 100:
        return base
    x = img[..., 0].float().numpy(); b = base[..., 0].float().numpy()
    sm = gaussian_filter(x[0] * m, 3) / np.maximum(gaussian_filter(m.astype(np.float32), 3), 1e-3)
    din = distance_transform_edt(m)
    band = m & (din < 16) & (sm > 5)
    rr = x[0] / np.maximum(sm, 1e-3) - 1
    cv = float(np.clip(rr[band].std(), 0.1, 1.2)) if band.sum() > 50 else 0.5
    rr = np.where(band, rr, 0)
    c1 = (rr[1:] * rr[:-1]).sum() / max((rr * rr).sum(), 1e-6)  # lag-1 autocorrelation along W
    sig = float(np.clip(np.sqrt(-1 / (4 * np.log(np.clip(c1, 0.05, 0.95)))), 0.7, 2.5))
    k = 1 / cv ** 2
    n = gaussian_filter(np.random.gamma(k, 1 / k, size=m.shape).astype(np.float32) - 1, sig)
    n = 1 + n * (cv / max(float(n.std()), 1e-6))
    dout = distance_transform_edt(~m)
    w = np.clip(dout / 6, 0, 1)  # fade in over 6 px so the border itself stays continuous
    if only_far:
        w = w * np.clip((dout - 12) / 12, 0, 1)
    fill = b * (1 + w[None] * (n[None] - 1))
    out = np.where(m[None], x, np.clip(fill, 0, 255))
    return torch.from_numpy(out.astype(np.float32))[..., None].to(img.dtype)


def _photo(camus_cfg, transform, x: torch.Tensor) -> torch.Tensor:
    """Intensity transform on the image channel(s) only; the mask channel (data.camus.mask_channel) is re-binarised
    (geometric resampling may have blurred it) and never photometrically augmented."""
    if not camus_cfg.get("mask_channel"):
        return transform(x)
    return torch.cat([transform(x[:-1]), (x[-1:] > 0.5).to(x.dtype)], dim=0)


def _us_aug(camus_cfg, x: torch.Tensor) -> torch.Tensor:
    """EXPLORATORY (data.camus.us_aug_p > 0, SSL views only): ultrasound-physics photometric augmentation, applied to
    each view independently on the image channel(s). With prob p each: (1) random time-gain-compensation curve, a
    smooth multiplicative gain exp(g(depth)) along the depth axis (H, apex at the top), g piecewise linear through
    4 control points ~ U(-0.4, 0.4); (2) multiplicative speckle, Gamma(k=10) noise (mean 1) smoothed with a 1-px
    Gaussian. Result clipped to [0, 1]. x: (C, W, H, 1)."""
    p = float(camus_cfg.get("us_aug_p") or 0)
    if p <= 0:
        return x
    nimg = x.shape[0] - (1 if camus_cfg.get("mask_channel") else 0)
    img = x[:nimg]
    H = img.shape[2]
    if np.random.rand() < p:
        ctrl = np.random.uniform(-0.4, 0.4, 4)
        g = np.interp(np.linspace(0, 3, H), np.arange(4), ctrl)
        img = img * torch.tensor(np.exp(g), dtype=img.dtype).view(1, 1, H, 1)
    if np.random.rand() < p:
        n = torch.distributions.Gamma(10.0, 10.0).sample(img.shape[:3]).unsqueeze(-1)
        n = torch.tensor(gaussian_filter(n.numpy(), sigma=(0, 1, 1, 0)), dtype=img.dtype)
        img = img * n / n.mean().clamp_min(1e-6)
    img = img.clamp(0, 1)
    return torch.cat([img, x[nimg:]], dim=0) if nimg < x.shape[0] else img


CONTEXT_CANVAS = 448  # same square canvas as pix2repv2/models/fusion_teacher.py


def _full_context(full: torch.Tensor, location, side: int, warp: torch.Tensor | None, augment=None):
    """EXPLORATORY (data.camus.full_context): the whole resampled frame for a frozen external model, plus the position
    of every patch pixel on it. `full` is (1, W, H, 1) before any padding, `location` the patch location in the padded
    subject, `warp` the (1, side, side, 2) align_corners=True grid of the elastic augmentation (None = no warp).
    Returns (upright canvas (1, 448, 448) in [0, 1], sampling grid (side, side, 2) for align_corners=False)."""
    _, w, h, _ = full.shape
    if augment is None:  # as at evaluation
        augment = tio.RescaleIntensity(out_min_max=(0, 1), percentiles=(1, 99))
    frame = augment(full)[..., 0]
    canvas_side = max(CONTEXT_CANVAS, w, h)
    top, left = (canvas_side - h) // 2, (canvas_side - w) // 2
    canvas = F.pad(frame.transpose(1, 2).float(), (left, canvas_side - w - left, top, canvas_side - h - top))
    if canvas_side != CONTEXT_CANVAS:
        canvas = F.interpolate(canvas[None], size=(CONTEXT_CANVAS,) * 2, mode="bilinear", align_corners=False)[0]
    if warp is None:
        src_w, src_h = torch.meshgrid(torch.arange(side).float(), torch.arange(side).float(), indexing="ij")
    else:  # grid_sample order: [..., 0] runs along H (last dim), [..., 1] along W
        src_w, src_h = (warp[0, ..., 1] + 1) / 2 * (side - 1), (warp[0, ..., 0] + 1) / 2 * (side - 1)
    u = int(location[0]) - max(0, side - w) // 2 + src_w
    v = int(location[1]) - max(0, side - h) // 2 + src_h
    grid = torch.stack([(u + left + 0.5) / canvas_side * 2 - 1, (v + top + 0.5) / canvas_side * 2 - 1], -1)
    return canvas, grid.float()


def _label_probs(bg) -> dict:
    """Fine-tuning LabelSampler centre-class probabilities: background 0.4 by default (EXPLORATORY: data.camus.finetune_bg_prob)."""
    if bg is None:  # default, exactly as before
        return {0: 0.4, 1: 0.2, 2: 0.2, 3: 0.2}
    bg = float(bg)
    return {0: bg, 1: (1 - bg) / 3, 2: (1 - bg) / 3, 3: (1 - bg) / 3}


def _pad_to_min_size(subject: tio.Subject, min_size: int) -> tio.Subject:
    """Zero-pads the (W, H) dims so that a (min_size, min_size) patch can always be extracted."""
    w, h, _ = subject.spatial_shape
    pad_w, pad_h = max(0, min_size - w), max(0, min_size - h)
    if pad_w == 0 and pad_h == 0:
        return subject
    padding = (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2, 0, 0)
    return tio.Pad(padding, padding_mode=0)(subject)


def _build_photometric_transform(cfg_transform, camus_cfg: dict, invert_p: float):
    """Same photometric pipeline as for cine-MRI, plus multiplicative speckle-like noise.
    The bias field is kept: it is a reasonable proxy for depth-dependent attenuation /
    time-gain-compensation inhomogeneities in B-mode images."""
    return tio.Compose(
        [
            tio.RandomBiasField(
                coefficients=cfg_transform.random_field_coef,
                p=cfg_transform.random_field_p,
            ),
            # out_min_max=(Imin, Imax) to reduce the gap between rescaling at the
            # patch-level (pretraining/finetuning) and rescaling at the image-level (inference/eval)
            RandomRescaleIntensity(
                Imin_range=(0.0, 0.3),
                Imax_range=(0.7, 1.0),
                percentiles=(1, 99),
            ),
            RandomSpeckleNoise(
                std=(0.0, camus_cfg["speckle_noise_std"]),
                p=camus_cfg["speckle_noise_p"],
            ),
            tio.RandomBlur(
                std=cfg_transform.random_blur_std,
                p=cfg_transform.random_blur_p,
            ),
            tio.RandomGamma(
                log_gamma=cfg_transform.log_gamma,
                p=cfg_transform.random_gamma_p,
            ),
            tio.RandomNoise(
                std=cfg_transform.random_noise_std,
                p=cfg_transform.random_noise_p,
            ),
            RandomInvert(p=invert_p),
        ]
    )


# --------------------------------------------------------------------------------------
# Pretraining
# --------------------------------------------------------------------------------------
class CAMUSPatchSSL(Dataset):
    """Patch-based SSL pretraining dataset for CAMUS.

    Every frame of the 2CH/4CH half sequences (ED -> ES) of the patients in `split` is used
    (~15.4k frames for the official training split). Labels are *not* used.
    Each frame is resampled to `target_spacing`, then a random square patch whose center lies
    inside the ultrasound sector is extracted (side = U(min, max) * min(W, H)), resized to
    (128, 128, 1), and two photometrically augmented views are generated.
    The grid to be applied for the geometric transform is also returned.
    """

    def __init__(
        self,
        cfg: dict,
        data_folder_path: str = os.environ.get("CAMUS_DATASET_FOLDER"),
        min_patch_size_factor: float | None = None,
        max_patch_size_factor: float | None = None,
        apply_augmentations: bool = True,
        apply_elastic_transform: bool = True,
        split: str = "training",
        target_spacing: float | None = None,
        views: list[str] | None = None,
    ):
        assert data_folder_path is not None, "Set CAMUS_DATASET_FOLDER"
        self.cfg = cfg
        self.camus_cfg = _camus_cfg(cfg)
        self.data_folder_path = data_folder_path
        self.min_patch_size_factor = (
            min_patch_size_factor
            if min_patch_size_factor is not None
            else self.cfg.pretraining.min_patch_size_factor
        )
        self.max_patch_size_factor = (
            max_patch_size_factor
            if max_patch_size_factor is not None
            else self.cfg.pretraining.max_patch_size_factor
        )
        self.apply_augmentations = apply_augmentations
        self.apply_elastic_transform = apply_elastic_transform
        self.split = split
        self.target_spacing = (
            target_spacing
            if target_spacing is not None
            else float(self.camus_cfg["target_spacing"])
        )
        self.views = list(views if views is not None else self.camus_cfg["views"])
        self.cluster_dir = str(self.cfg.pretraining.get("cluster_dir", "") or "")
        self.cluster_k = int(self.cfg.pretraining.get("cluster_k", 8))

        # Precompute all (sequence path, frame index) pairs
        self.slice_indices: list[tuple[str, int]] = list()
        self.seq_len: dict[str, int] = {}
        for pid in read_camus_split(data_folder_path, split):
            p_dir = _patient_dir(data_folder_path, pid)
            for view in self.views:
                seq_path = _resolve_nifti(
                    os.path.join(p_dir, f"{pid}_{view}_half_sequence")
                )
                T = nib.load(seq_path).shape[-1]
                self.slice_indices.extend([(seq_path, t) for t in range(T)])
                self.seq_len[seq_path] = T
        logger.info(f"CAMUS SSL ({split}): {len(self.slice_indices)} frames")

        self.resizer = tio.Resize(
            target_shape=(
                int(self.camus_cfg.get("pretrain_patch_size", PATCH_SIZE)),
                int(self.camus_cfg.get("pretrain_patch_size", PATCH_SIZE)),
                1,
            ),  # shape: (W, H, D); pretraining patches are resized to this side (default 128)
            image_interpolation="bspline",
        )
        self.intensity_rescaler = RandomRescaleIntensity(
            Imin_range=(0.0, 0.3),
            Imax_range=(0.7, 1.0),
            percentiles=(1, 99),
        )
        self.pretraining_transform = _build_photometric_transform(
            self.cfg.pretraining.pretraining_transform,
            self.camus_cfg,
            invert_p=self.camus_cfg["pretraining_random_invert_p"],
        )

    def __len__(self):
        return len(self.slice_indices)

    def __getitem__(self, idx) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        path, t = self.slice_indices[idx]
        frame = _load_frame(path, t)  # (W, H)
        spacing_in = _spacing_2d(nib.load(path, mmap=True))

        frame_tensor = torch.tensor(
            rearrange(frame, "W H -> 1 W H 1"), dtype=torch.float32
        )
        resize_to = self.camus_cfg.get("resize_to")
        if resize_to:
            spacing_out = _resize_spacing(
                spacing_in, frame_tensor.shape[1], frame_tensor.shape[2], int(resize_to)
            )
        else:
            spacing_out = (self.target_spacing, self.target_spacing, 1.0)
        frame_tensor, _ = utils.resample(
            img=frame_tensor,
            spacing_in=spacing_in,
            spacing_out=spacing_out,
            mode="bilinear",  # no overshoot outside the sector
        )  # shape: (C=1, W, H, D=1)

        sm = sector_mask(frame_tensor)  # before any fill (the filled frame has no zeros left)
        frame_tensor = _apply_fill(self.camus_cfg, frame_tensor, sm)
        # EXPLORATORY (temporal views): view 2 comes from a neighbouring frame (|dt| in 1..k) of the same half
        # sequence, same crop, own photometric draw -> natural speckle decorrelation, small real motion.
        k = int(self.camus_cfg.get("temporal_view_k") or 0)
        frame_b = None
        if k > 0:
            T = self.seq_len[path]
            cand = [t + d for d in range(-k, k + 1) if d != 0 and 0 <= t + d < T]
            tb = int(np.random.choice(cand)) if cand else t
            fb = torch.tensor(rearrange(_load_frame(path, tb), "W H -> 1 W H 1"), dtype=torch.float32)
            fb, _ = utils.resample(img=fb, spacing_in=spacing_in, spacing_out=spacing_out, mode="bilinear")
            frame_b = _apply_fill(self.camus_cfg, fb, sm)

        cluster = None
        if self.cluster_dir:  # EXPLORATORY: label-free DINO cluster map aligned with the resampled frame
            arr = np.load(
                os.path.join(self.cluster_dir, f"{os.path.basename(path).split('.')[0]}_k{self.cluster_k}.npy"),
                mmap_mode="r",
            )
            cluster = torch.tensor(np.asarray(arr[t]), dtype=torch.float32)[None, :, :, None]
            assert cluster.shape == frame_tensor.shape, (cluster.shape, frame_tensor.shape)

        if resize_to:
            # Full image already resized to (resize_to, resize_to): no extra random patch crop,
            # the geometric views (crop/zoom/rotation) come from the affine transform below.
            patch_data = frame_tensor
            patch_data_b = frame_b
            mask = sm
        else:
            subj_kwargs = dict(
                slice_2d=tio.ScalarImage(tensor=frame_tensor),
                sampling_map=tio.LabelMap(tensor=sm),
            )
            if frame_b is not None:
                subj_kwargs["slice_2d_b"] = tio.ScalarImage(tensor=frame_b)
            if cluster is not None:
                subj_kwargs["cluster"] = tio.LabelMap(tensor=cluster)
            subject = tio.Subject(**subj_kwargs)

            w, h, _ = subject.spatial_shape
            patch_size_factor = np.random.uniform(
                self.min_patch_size_factor,
                self.max_patch_size_factor,
            )
            side = max(16, round(min(h, w) * patch_size_factor))
            patch_size = (side, side, 1)

            # Patch center sampled inside the US sector. Fall back to uniform sampling if the
            # sector mask is empty / too close to the borders for the requested patch size.
            try:
                sampler = tio.data.WeightedSampler(
                    patch_size=patch_size, probability_map="sampling_map"
                )
                patch = next(sampler._generate_patches(subject, num_patches=1))
            except Exception:
                sampler = tio.data.UniformSampler(patch_size=patch_size)
                patch = next(sampler._generate_patches(subject, num_patches=1))

            resized_patch = self.resizer(patch)  # shape: (C=1, W=128, H=128, D=1)
            patch_data = resized_patch["slice_2d"].data
            patch_data_b = resized_patch["slice_2d_b"].data if frame_b is not None else None
            mask = resized_patch["sampling_map"].data  # label map: nearest-neighbour resize
            if cluster is not None:
                cluster = resized_patch["cluster"].data.float()

        # SSL photometric augmentations
        if self.apply_augmentations:
            view1 = _us_aug(self.camus_cfg, _photo(self.camus_cfg, self.pretraining_transform, patch_data))
            view2 = _us_aug(self.camus_cfg, _photo(self.camus_cfg, self.pretraining_transform, patch_data if frame_b is None else patch_data_b))
        else:
            view1 = _photo(self.camus_cfg, self.intensity_rescaler, patch_data)
            view2 = _photo(self.camus_cfg, self.intensity_rescaler, patch_data if frame_b is None else patch_data_b)
        assert view1.shape == view2.shape  # shape: (C=1, W=128, H=128, D=1)

        # Rigid geometric transforms for images and feature maps (equivariance)
        affine_matrix = utils.generate_single_affine_spatial_transform(
            is_rotated=self.cfg.pretraining.is_rotated,
            is_cropped=self.cfg.pretraining.is_cropped,
            is_flipped=self.cfg.pretraining.is_flipped,
            is_translation=self.cfg.pretraining.is_translation,
            max_angle=self.cfg.pretraining.max_angle,
            max_crop=self.cfg.pretraining.max_crop,
        )
        if self.apply_elastic_transform:
            with torch.no_grad():
                grid = utils.generate_random_affine_elastic_grid(
                    p=self.cfg.pretraining.pretraining_transform.elastic_transform_p,
                    H=view1.shape[2],  # recall that view1 has shape (C, W, H, D)
                    W=view1.shape[1],
                    affine=affine_matrix,
                )  # shape: (1, W, H, 2)
        else:
            grid = F.affine_grid(
                affine_matrix.unsqueeze(0),  # add 'batch' dim ('B=1')
                rearrange(view1, "C W H D -> D C W H").shape,
                align_corners=True,
            )

        if cluster is not None:
            assert mask.shape == view1.shape == cluster.shape, (mask.shape, view1.shape, cluster.shape)
            return view1, view2, grid, mask, cluster
        if self.cfg.pretraining.get("valid_mask", False):
            assert mask.shape[1:] == view1.shape[1:], (mask.shape, view1.shape)
            return view1, view2, grid, mask
        return view1, view2, grid


# --------------------------------------------------------------------------------------
# Finetuning
# --------------------------------------------------------------------------------------
class CAMUSPatchSupervised(Dataset):
    """Patch-based supervised CAMUS dataset.

    By default, uses the manually annotated ED and ES images of both views (4 images per
    patient), i.e. the standard CAMUS benchmark setting. With `use_half_sequence_gt=True`,
    every annotated frame of the half sequences (ED -> ES) is used instead.
    Images are resampled to ~`target_spacing` (randomly scaled by +/-10% as augmentation),
    then a 128x128 patch is extracted with a LabelSampler (40% background, 60% structures).
    """

    def __init__(
        self,
        cfg: dict,
        data_folder_path: str = os.environ.get("CAMUS_DATASET_FOLDER"),
        is_resampled: bool = True,
        target_spacing: float | None = None,
        apply_augmentations: bool = True,
        apply_elastic_transform: bool = True,
        # Patients for finetuning in different data regimes. If None, the whole split is used.
        selected_patients: list[str] | None = None,
        split: str = "training",  # "training" or "validation"
        views: list[str] | None = None,
        use_half_sequence_gt: bool | None = None,
    ):
        assert data_folder_path is not None, "Set CAMUS_DATASET_FOLDER"
        self.cfg = cfg
        self.camus_cfg = _camus_cfg(cfg)
        self.data_folder_path = data_folder_path
        self.is_resampled = is_resampled
        self.target_spacing = (
            target_spacing
            if target_spacing is not None
            else float(self.camus_cfg["target_spacing"])
        )
        self.apply_augmentations = apply_augmentations
        self.apply_elastic_transform = apply_elastic_transform
        self.selected_patients = selected_patients
        self.split = split
        self.views = list(views if views is not None else self.camus_cfg["views"])
        self.use_half_sequence_gt = (
            use_half_sequence_gt
            if use_half_sequence_gt is not None
            else bool(self.camus_cfg["use_half_sequence_gt"])
        )

        patient_ids = read_camus_split(data_folder_path, split)
        if self.selected_patients is not None:
            selected_set = set(self.selected_patients)
            patient_ids = [pid for pid in patient_ids if pid in selected_set]

        # (img_path, gt_path, frame index or None for 2D files, pid)
        self.slice_indices: list[tuple[str, str, int | None, str]] = list()
        seq_dir = self.camus_cfg.get("train_sequence_gt_dir") if split == "training" else None
        for pid in patient_ids:
            p_dir = _patient_dir(data_folder_path, pid)
            for view in self.views:
                if seq_dir:
                    img_path = _resolve_nifti(os.path.join(p_dir, f"{pid}_{view}_half_sequence"))
                    gt_path = os.path.join(seq_dir, pid, f"{pid}_{view}_half_sequence_gt.nii")
                    T = nib.load(img_path).shape[-1]
                    assert nib.load(gt_path).shape[-1] == T, gt_path
                    self.slice_indices.extend([(img_path, gt_path, t, pid) for t in range(T)])
                elif self.use_half_sequence_gt:
                    base = os.path.join(p_dir, f"{pid}_{view}_half_sequence")
                    img_path = _resolve_nifti(base)
                    gt_path = _resolve_nifti(base + "_gt")
                    T = nib.load(img_path).shape[-1]
                    self.slice_indices.extend(
                        [(img_path, gt_path, t, pid) for t in range(T)]
                    )
                else:
                    for instant in CAMUS_INSTANTS:
                        base = os.path.join(p_dir, f"{pid}_{view}_{instant}")
                        try:
                            img_path = _resolve_nifti(base)
                            gt_path = _resolve_nifti(base + "_gt")
                        except FileNotFoundError:
                            logger.warning(
                                f"Missing {view}_{instant} image/GT for {pid}. Skipping..."
                            )
                            continue
                        self.slice_indices.append((img_path, gt_path, None, pid))
        repeat = int(self.camus_cfg.get("train_repeat") or 1) if split == "training" else 1
        self.slice_indices = self.slice_indices * repeat
        # EXPLORATORY (idea 5): extra synthetic (image, label) pairs rendered from deformed manual labels
        # (scripts/cardiac/experiments/explore_synth.py), the first `train_synthetic_n` per manual image.
        syn_dir = self.camus_cfg.get("train_synthetic_dir") if split == "training" else None
        n_syn = 0
        if syn_dir:
            k = int(self.camus_cfg.get("train_synthetic_n") or 0)
            for pid in patient_ids:
                for view in self.views:
                    for instant in CAMUS_INSTANTS:
                        img_path = os.path.join(syn_dir, pid, f"{pid}_{view}_{instant}_synth.nii")
                        gt_path = os.path.join(syn_dir, pid, f"{pid}_{view}_{instant}_synth_gt.nii")
                        T = nib.load(img_path).shape[-1]
                        assert 0 < k <= T, (k, T, img_path)
                        self.slice_indices.extend([(img_path, gt_path, t, pid) for t in range(k)])
                        n_syn += k
        # EXPLORATORY (self-training): extra (image, pseudo-label) pairs of UNLABELLED training patients written by
        # scripts/cardiac/experiments/explore_pseudo_write.py (json list of [image_path, pseudo_label_path]).
        pl = self.camus_cfg.get("train_pseudo_list") if split == "training" else None
        n_pseudo = 0
        if pl:
            for ip, gp in json.load(open(pl)):
                pid_ = os.path.basename(ip).split("_")[0]
                assert pid_ not in set(patient_ids), f"pseudo-label for a labelled patient: {pid_}"
                self.slice_indices.append((ip, gp, None, pid_)); n_pseudo += 1
        logger.info(
            f"CAMUS supervised ({split}): {len(patient_ids)} patients, "
            f"{len(self.slice_indices)} labeled images"
            + (f" (sequence labels from {seq_dir})" if seq_dir else "") + (f" (list repeated x{repeat})" if repeat > 1 else "") + (f" (incl. {n_syn} synthetic from {syn_dir})" if n_syn else "") + (f" (incl. {n_pseudo} pseudo-labelled from {pl})" if n_pseudo else "")
        )

        self.intensity_rescaler = RandomRescaleIntensity(
            Imin_range=(0.0, 0.3),
            Imax_range=(0.7, 1.0),
            percentiles=(1, 99),
        )
        self.supervised_transform = _build_photometric_transform(
            self.cfg.finetuning.supervised_transform,
            self.camus_cfg,
            invert_p=self.camus_cfg["finetuning_random_invert_p"],
        )

        # EXPLORATORY (FDA): images of the UNLABELLED training patients, used only for their low-frequency amplitude
        self.fda_pool = []
        if split == "training" and float(self.camus_cfg.get("fda_p") or 0) > 0:
            labelled = set(patient_ids)
            for upid in read_camus_split(data_folder_path, "training"):
                if upid in labelled:
                    continue
                for view in self.views:
                    for instant in CAMUS_INSTANTS:
                        try:
                            self.fda_pool.append(_resolve_nifti(os.path.join(_patient_dir(data_folder_path, upid), f"{upid}_{view}_{instant}")))
                        except FileNotFoundError:
                            pass
            logger.info(f"FDA: {len(self.fda_pool)} unlabelled images (p={self.camus_cfg['fda_p']}, beta={self.camus_cfg['fda_beta']})")

    def _fda(self, img: torch.Tensor, spacing, side: int, patch_size: int) -> torch.Tensor:
        """img (1, S, S, 1) raw-intensity patch -> same patch with its low-frequency amplitude mixed (weight U(0, 1))
        with that of a random crop (same spacing, same side, same resizing) of a random unlabelled image. Phase kept;
        pixels outside the sector (0 in the source) stay 0."""
        ref_path = self.fda_pool[np.random.randint(len(self.fda_pool))]
        ref = torch.tensor(rearrange(_load_frame(ref_path, None), "W H -> 1 W H 1"), dtype=torch.float32)
        ref, _ = utils.resample(img=ref, spacing_in=_spacing_2d(nib.load(ref_path, mmap=True)),
                                spacing_out=tuple(float(s) for s in spacing), mode="bicubic")
        ref = _pad_to_min_size(tio.Subject(image=tio.ScalarImage(tensor=ref)), side)["image"].data
        x0 = np.random.randint(ref.shape[1] - side + 1); y0 = np.random.randint(ref.shape[2] - side + 1)
        ref = ref[:, x0:x0 + side, y0:y0 + side, :]
        S = img.shape[1]
        if ref.shape[1] != S:
            ref = F.interpolate(ref[..., 0][None], size=(S, S), mode="bilinear", align_corners=False)[0][..., None]
        src, r = img[0, :, :, 0].float(), ref[0, :, :, 0].float()
        fs = torch.fft.fftshift(torch.fft.fft2(src)); fr = torch.fft.fftshift(torch.fft.fft2(r))
        amp, pha = fs.abs(), fs.angle()
        b = max(1, int(S * float(self.camus_cfg["fda_beta"]))); c = S // 2
        lam = float(np.random.rand())
        amp[c - b:c + b + 1, c - b:c + b + 1] = (1 - lam) * amp[c - b:c + b + 1, c - b:c + b + 1] + lam * fr.abs()[c - b:c + b + 1, c - b:c + b + 1]
        out = torch.fft.ifft2(torch.fft.ifftshift(amp * torch.exp(1j * pha))).real.clamp_min(0) * (src > 0)
        return out[None, :, :, None].to(img.dtype)

    def __len__(self):
        return len(self.slice_indices)

    def __getitem__(self, idx):
        img_path, gt_path, t, pid = self.slice_indices[idx]
        n_t = int(self.camus_cfg.get("temporal_frames") or 0)
        img = _temporal_frames(img_path, n_t) if n_t and t is None else _load_frame(img_path, t)
        gt = _load_frame(gt_path, t)
        orig_spacing = _spacing_2d(nib.load(img_path, mmap=True))

        img_tensor = torch.tensor(rearrange(img, "W H C -> C W H 1") if img.ndim == 3 else rearrange(img, "W H -> 1 W H 1"), dtype=torch.float32)
        gt_tensor = torch.tensor(
            rearrange(np.rint(gt), "W H -> 1 W H 1"), dtype=torch.int32
        )
        subject = tio.Subject(
            image=tio.ScalarImage(tensor=img_tensor),
            label=tio.LabelMap(tensor=gt_tensor),
        )

        actual_spacing_out = orig_spacing
        if self.is_resampled:
            # RandomScale of +/-10% around the target spacing to augment scale variability
            resize_to = self.camus_cfg.get("resize_to")
            if resize_to:
                # "Just resize" the full image to (resize_to, resize_to); the 128x128 LabelSampler
                # below then returns the whole image (no extra crop, no scale augmentation).
                target_spacing = _resize_spacing(
                    orig_spacing, img_tensor.shape[1], img_tensor.shape[2], int(resize_to)
                )
            else:
                if self.apply_augmentations:
                    s_out = np.random.uniform(
                        0.9 * self.target_spacing, 1.1 * self.target_spacing
                    )
                else:
                    s_out = self.target_spacing
                target_spacing = (s_out, s_out, 1.0)

            img_resampled, actual_spacing_out = utils.resample(
                img=subject["image"].data,
                spacing_in=orig_spacing,
                spacing_out=target_spacing,
                mode="bicubic",
            )  # shape: (C, W, H, D)
            # grid_sample() does not support int: cast to float and back
            label_resampled, _ = utils.resample(
                img=subject["label"].data.float(),
                spacing_in=orig_spacing,
                spacing_out=target_spacing,
                mode="nearest",
            )
            subject["image"].data = img_resampled
            subject["label"].data = label_resampled.int()
        if self.camus_cfg.get("fill_outside") or self.camus_cfg.get("mask_channel"):
            assert not self.camus_cfg.get("temporal_frames"), "fill_outside / mask_channel expect a single frame"
            subject["image"].set_data(_apply_fill(self.camus_cfg, subject["image"].data))

        patch_size = int(self.camus_cfg.get("patch_size", PATCH_SIZE))
        crop_min = self.camus_cfg.get("finetune_crop_min")
        crop_p = self.camus_cfg.get("finetune_crop_p")
        if crop_min and crop_p is not None and np.random.rand() >= float(crop_p):
            crop_min = None  # EXPLORATORY mixed scale: this sample is a plain patch at target_spacing
        full_context = bool(self.camus_cfg.get("full_context"))
        full = subject["image"].data.clone() if full_context else None
        warp = None
        if crop_min:  # near-whole crop: side relative to the shorter image side, resized below
            w, h, _ = subject.spatial_shape
            factor = np.random.uniform(float(crop_min), float(self.camus_cfg["finetune_crop_max"]))
            side = max(16, min(w, h, round(min(w, h) * factor)))
        else:
            side = patch_size
        subject = _pad_to_min_size(subject, side)

        sampler = tio.data.LabelSampler(
            patch_size=(side, side, 1),
            label_name="label",
            label_probabilities=_label_probs(self.camus_cfg.get("finetune_bg_prob")),
        )
        hc = self.camus_cfg.get("finetune_heart_centre")
        if hc is not None and self.apply_augmentations and not crop_min:
            # EXPLORATORY: centre the patch on the heart (centroid of all labelled pixels) + uniform jitter of +-hc px,
            # so every patch holds the heart centre and, when it fits, the whole heart boundary with background around it
            lab = subject["label"].data[0, :, :, 0]
            W_, H_ = lab.shape
            fg = torch.nonzero(lab > 0).float()
            c = fg.mean(0) if len(fg) else torch.tensor([W_ / 2, H_ / 2])
            jit = np.random.uniform(-float(hc), float(hc), size=2)
            i0 = int(np.clip(round(float(c[0]) + jit[0] - side / 2), 0, W_ - side))
            j0 = int(np.clip(round(float(c[1]) + jit[1] - side / 2), 0, H_ - side))
            patch = tio.Crop((i0, W_ - i0 - side, j0, H_ - j0 - side, 0, 0))(subject)
        else:
            patch = next(sampler._generate_patches(subject, num_patches=1))
        if crop_min:  # same resizing as the pretraining patches (nearest-neighbour for the label map)
            patch = tio.Resize((patch_size, patch_size, 1), image_interpolation="bspline")(patch)
        if self.fda_pool and self.apply_augmentations and np.random.rand() < float(self.camus_cfg["fda_p"]):
            patch["image"].set_data(self._fda(patch["image"].data, actual_spacing_out, side, patch_size))

        if self.apply_augmentations:
            if self.apply_elastic_transform:
                affine_matrix = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]])
                rot = float(self.camus_cfg.get("finetune_affine_rot") or 0)
                sc = float(self.camus_cfg.get("finetune_affine_scale") or 0)
                if rot or sc:  # EXPLORATORY: random rotation + anisotropic scaling (shape variety), same grid for the label
                    th = np.deg2rad(np.random.uniform(-rot, rot))
                    sx, sy = np.random.uniform(1 - sc, 1 + sc, size=2)
                    c, s_ = np.cos(th), np.sin(th)
                    affine_matrix = torch.tensor([[c / sx, -s_ / sx, 0.0], [s_ / sy, c / sy, 0.0]], dtype=torch.float32)
                with torch.no_grad():
                    grid = utils.generate_random_affine_elastic_grid(
                        p=self.cfg.finetuning.supervised_transform.elastic_transform_p,
                        H=patch["image"].data.shape[2],
                        W=patch["image"].data.shape[1],
                        affine=affine_matrix,
                    )  # shape: (1, W, H, 2)

                warp = grid
                # Apply elastic transform, then photometric augmentations
                patch_to_elastic = rearrange(patch["image"].data, "C W H D -> D C W H")
                patch_to_elastic = F.grid_sample(
                    patch_to_elastic, grid, mode="bicubic", align_corners=True
                )
                patch_to_photometric = rearrange(patch_to_elastic, "D C W H -> C W H D")
                img_data = _photo(self.camus_cfg, self.supervised_transform, patch_to_photometric)

                gt_to_elastic = rearrange(patch["label"].data, "C W H D -> D C W H")
                gt_to_elastic = F.grid_sample(
                    gt_to_elastic.float(), grid, mode="nearest", align_corners=True
                ).int()
                gt_data = rearrange(gt_to_elastic, "D C W H -> C W H D")
            else:
                img_data = _photo(self.camus_cfg, self.supervised_transform, patch["image"].data)
                gt_data = patch["label"].data
        else:
            img_data = _photo(self.camus_cfg, self.intensity_rescaler, patch["image"].data)
            gt_data = patch["label"].data

        assert img_data.shape[1:] == gt_data.shape[1:]
        flip_p = float(self.camus_cfg.get("finetune_flip_p") or 0)
        if flip_p and self.apply_augmentations and np.random.rand() < flip_p:  # EXPLORATORY: mirror left-right
            img_data, gt_data = torch.flip(img_data, dims=[1]), torch.flip(gt_data, dims=[1])
        cm = float(self.camus_cfg.get("classmix_p") or 0)
        if cm > 0 and self.apply_augmentations and not getattr(self, "_in_mix", False) and np.random.rand() < cm:
            # EXPLORATORY (ClassMix / copy-paste): paste the whole labelled heart (+3 px margin) of another random
            # training patch, with its labels, onto this patch -> new heart / surrounding-tissue combinations.
            self._in_mix = True
            try:
                img_j, gt_j = self[int(np.random.randint(len(self)))][:2]
            finally:
                self._in_mix = False
            if img_j.shape == img_data.shape:
                m = (gt_j > 0).float()[..., 0]
                m = (F.max_pool2d(m[None], 7, stride=1, padding=3)[0] > 0)[..., None]
                img_data = torch.where(m.expand_as(img_data), img_j, img_data)
                gt_data = torch.where(m, gt_j, gt_data)
        if self.camus_cfg.get("drop_myo", False):
            gt_data = _drop_myo(gt_data)

        item = (img_data, gt_data, pid, tuple(float(s) for s in actual_spacing_out))
        if full_context:
            assert not crop_min, "full_context expects patches that are not resized"
            augment = None
            if self.apply_augmentations and self.camus_cfg.get("full_context_augment"):
                augment = self.supervised_transform  # intensity only, its own random draw
            item += _full_context(full, patch[tio.LOCATION], side, warp, augment)
        return item


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------
class CAMUSSupervisedEval(Dataset):
    """Full-image evaluation dataset for CAMUS.

    Each item is one annotated 2D image (patient x view x instant), returned with a singleton
    depth dim so that it plugs into the same (C, W, H, D) evaluation pipeline as the cine-MRI
    datasets. The image is resampled to `target_spacing` for inference; the ground truth is kept
    in its original space (predictions are resampled back before computing the Dice score).
    """

    def __init__(
        self,
        cfg: dict,
        data_folder_path: str = os.environ.get("CAMUS_DATASET_FOLDER"),
        is_resampled: bool = True,
        target_spacing: float | None = None,
        split: str = "testing",
        selected_patients: list[str] | None = None,
        views: list[str] | None = None,
    ):
        assert data_folder_path is not None, "Set CAMUS_DATASET_FOLDER"
        self.cfg = cfg
        self.camus_cfg = _camus_cfg(cfg)
        self.data_folder_path = data_folder_path
        self.is_resampled = is_resampled
        self.target_spacing = (
            target_spacing
            if target_spacing is not None
            else float(self.camus_cfg["target_spacing"])
        )
        self.split = split
        self.selected_patients = selected_patients
        self.views = list(views if views is not None else self.camus_cfg["views"])

        patient_ids = read_camus_split(data_folder_path, split)
        if selected_patients is not None:
            selected_set = set(selected_patients)
            patient_ids = [pid for pid in patient_ids if pid in selected_set]

        # (img_path, gt_path, item_id)
        self.slice_indices: list[tuple[str, str, str]] = list()
        for pid in patient_ids:
            p_dir = _patient_dir(data_folder_path, pid)
            for view in self.views:
                for instant in CAMUS_INSTANTS:
                    base = os.path.join(p_dir, f"{pid}_{view}_{instant}")
                    try:
                        img_path = _resolve_nifti(base)
                        gt_path = _resolve_nifti(base + "_gt")
                    except FileNotFoundError:
                        logger.warning(f"Missing {view}_{instant} for {pid}. Skipping...")
                        continue
                    self.slice_indices.append(
                        (img_path, gt_path, f"{pid}_{view}_{instant}")
                    )

        self.intensity_rescaler = tio.RescaleIntensity(
            out_min_max=(0, 1),
            percentiles=(1, 99),
        )

    def __len__(self):
        # 50 test patients x 2 views x 2 instants = 200 images
        return len(self.slice_indices)

    def __getitem__(self, idx):
        img_path, gt_path, item_id = self.slice_indices[idx]
        n_t = int(self.camus_cfg.get("temporal_frames") or 0)
        img = _temporal_frames(img_path, n_t) if n_t else _load_frame(img_path, None)
        gt = _load_frame(gt_path, None)
        orig_spacing = _spacing_2d(nib.load(img_path, mmap=True))

        img_tensor = torch.tensor(rearrange(img, "W H C -> C W H 1") if img.ndim == 3 else rearrange(img, "W H -> 1 W H 1"), dtype=torch.float32)
        gt_tensor = torch.tensor(
            rearrange(np.rint(gt), "W H -> 1 W H 1"), dtype=torch.int32
        )

        actual_spacing_out = orig_spacing
        if self.is_resampled:
            resize_to = self.camus_cfg.get("resize_to")
            crop_min = self.camus_cfg.get("finetune_crop_min")
            if resize_to:
                spacing_out = _resize_spacing(
                    orig_spacing, img_tensor.shape[1], img_tensor.shape[2], int(resize_to)
                )
            elif crop_min and self.camus_cfg.get("finetune_crop_p") is None:
                factor = (float(crop_min) + float(self.camus_cfg["finetune_crop_max"])) / 2
                short_mm = min(img_tensor.shape[1] * orig_spacing[0], img_tensor.shape[2] * orig_spacing[1])
                spacing = short_mm * factor / int(self.camus_cfg.get("patch_size", PATCH_SIZE))
                spacing_out = (spacing, spacing, 1.0)
            else:
                spacing_out = (self.target_spacing, self.target_spacing, 1.0)
            img_tensor, actual_spacing_out = utils.resample(
                img=img_tensor,
                spacing_in=orig_spacing,
                spacing_out=spacing_out,
                mode="bicubic",
            )

        img_tensor = _apply_fill(self.camus_cfg, img_tensor)
        img_data = _photo(self.camus_cfg, lambda t: self.intensity_rescaler(tio.Subject(image=tio.ScalarImage(tensor=t)))["image"].data, img_tensor)

        return (
            img_data,  # (C=1, W', H', D=1), resampled
            _drop_myo(gt_tensor) if self.camus_cfg.get("drop_myo", False) else gt_tensor,  # original space
            item_id,
            orig_spacing,
            tuple(float(s) for s in actual_spacing_out),
        )


# --------------------------------------------------------------------------------------
# Patient selection for low-data regimes
# --------------------------------------------------------------------------------------
def _patient_quality(p_dir: str) -> str:
    """Worst image quality across the 2CH and 4CH views of a patient."""
    qualities = []
    for view in CAMUS_VIEWS:
        info_path = os.path.join(p_dir, f"Info_{view}.cfg")
        if os.path.exists(info_path):
            qualities.append(parse_camus_info_cfg(info_path).get("ImageQuality"))
    qualities = [q for q in qualities if q in CAMUS_QUALITIES]
    if not qualities:
        return "Medium"
    return max(qualities, key=CAMUS_QUALITIES.index)


def select_nested_patient_ids(
    cfg: dict,
    data_folder_path: str = os.environ.get("CAMUS_DATASET_FOLDER"),
) -> list[str]:
    """Returns the CAMUS training patients to use for finetuning.

    `cfg.finetuning.num_patients` is interpreted as a *percentage* of the 400 official
    training patients (as for M&Ms / M&Ms-2), e.g. 1 -> 4 patients, 100 -> all 400.

    Properties:
        - Stratified by image quality (Good / Medium / Poor, worst of both views), the CAMUS
          equivalent of the pathology stratification used for ACDC
        - Nested across data regimes (1% ⊂ 2% ⊂ 5% ⊂ ...)
        - Reproducible given cfg.data.random_seed
    """
    patient_ids = read_camus_split(data_folder_path, "training")

    sel_file = _camus_cfg(cfg).get("selected_patients_file")
    if sel_file:  # EXPLORATORY: an explicit list of labelled patients (e.g. chosen from unlabelled features)
        chosen = json.load(open(sel_file))
        assert set(chosen) <= set(patient_ids), "selected patients must come from the training split"
        assert len(chosen) == max(1, math.ceil(float(cfg.finetuning.num_patients) / 100.0 * len(patient_ids))), chosen
        return list(chosen)

    groups: dict[str, list[str]] = {q: [] for q in CAMUS_QUALITIES}
    for pid in patient_ids:
        groups[_patient_quality(_patient_dir(data_folder_path, pid))].append(pid)

    rng = random.Random(cfg.data.random_seed)
    # Global ordering: within each group, patients are shuffled and assigned evenly spaced
    # ranks in (0, 1). Sorting by rank interleaves the groups proportionally to their size,
    # so any prefix of the ordering is (approximately) stratified, and prefixes are nested.
    ranked: list[tuple[float, float, str]] = []
    for quality in CAMUS_QUALITIES:
        ids = groups[quality]
        rng.shuffle(ids)
        for i, pid in enumerate(ids):
            ranked.append(((i + 0.5) / len(ids), rng.random(), pid))
    ranked.sort()

    pct = float(cfg.finetuning.num_patients)
    assert 0 < pct <= 100, "Percentage of finetuning patients must be in (0, 100]"
    num_patients = max(1, math.ceil(pct / 100.0 * len(patient_ids)))

    return [pid for _, _, pid in ranked[:num_patients]]
