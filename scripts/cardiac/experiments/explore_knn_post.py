"""EXPLORATORY (user Dec 16: "Smoothing of in-context results", "Improve in-context by statistical prior").

Same training-free kNN in-context segmentation as explore_knn_seg.py (frozen backbone, bank of labelled pixel
features, kNN head), but every test image's class probabilities (at the original resolution) go through several
post-processing variants, all scored on the same predictions:

  smoothing   g<s>     Gaussian smoothing of the probability maps, sigma s mm, then argmax
              lcc      largest connected component per structure (+ hole filling for LV and LA; not MYO, a ring)
  priors      freq<l>  class-frequency prior: the bank holds the same number of pixels per class, so the kNN
                       posterior assumes uniform classes; multiply by pi_c^l (in-sector class fractions of the
                       labelled images)
              atlas<l> spatial (atlas) prior: p(c | position) averaged over the labelled masks in a frame
                       normalised to the sector's bounding box, blurred; posterior x atlas^l
  combos      e.g. atlas1+g1+lcc

Pick the variant on --split validation, report it on --split testing (both are written).
usage: python -m scripts.cardiac.experiments.explore_knn_post --backbone pretrain_CAMUS_fovfull_cap512mask_fill_rescaled \
         --pct 1 --seed 42 --split validation --incone --cone_channel --overrides <cap> <near-whole crop> <fill> <mask channel>
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
import monai.metrics
from scipy import ndimage
from einops import rearrange
from lightning import seed_everything
from loguru import logger

from pix2repv2.data import camus
from pix2repv2.data.acdc import build_patch_loader
from pix2repv2.data.camus import CAMUSPatchSupervised, CAMUSSupervisedEval
from pix2repv2.finetuning_module import Pix2Repv2FinetuningModule
from pix2repv2.utils import utils
from pix2repv2.utils.utils import Config
from scripts.cardiac.experiments import explore_knn_seg as K

AT = 96  # atlas grid (normalised sector bounding box)


def to_orig(x, aso, sp, mode):  # (C,W,H,D) working space -> original spacing
    y, _ = utils.resample(x, spacing_in=aso, spacing_out=sp, mode=mode)
    return y


def fg_box(fg, margin=0.15):  # (W,H) bool foreground -> slices of its bounding box enlarged by margin on each side
    sx, sy = bbox(fg); W, H = fg.shape
    dx = int(round(margin * (sx.stop - sx.start))); dy = int(round(margin * (sy.stop - sy.start)))
    return slice(max(0, sx.start - dx), min(W, sx.stop + dx)), slice(max(0, sy.start - dy), min(H, sy.stop + dy))


def place_fg_atlas(atlas, pred):  # atlas (C,AT,AT), first-pass prediction (W,H,D) -> prior; outside the box: background
    C = atlas.shape[0]; W, H, D = pred.shape
    out = torch.full((C, W, H, D), 0.01, device=atlas.device); out[0] = 0.97
    for d in range(D):
        fg = (pred[:, :, d] > 0).cpu().numpy()
        if fg.sum() < 50:
            continue
        sx, sy = fg_box(fg)
        out[:, sx, sy, d] = F.interpolate(atlas[None], size=(sx.stop - sx.start, sy.stop - sy.start),
                                          mode="bilinear", align_corners=False)[0]
    return out.clamp_min(1e-4)


def bbox(m):  # (W,H) bool -> slices
    xs, ys = np.where(m)
    return slice(xs.min(), xs.max() + 1), slice(ys.min(), ys.max() + 1)


def gauss(p, sig_px):  # (C,W,H,D) torch -> smoothed (separable, per channel and slice)
    if sig_px <= 0:
        return p
    r = int(np.ceil(3 * sig_px)); t = torch.arange(-r, r + 1, device=p.device, dtype=p.dtype)
    k = torch.exp(-t ** 2 / (2 * sig_px ** 2)); k = k / k.sum()
    x = rearrange(p, "C W H D -> (C D) 1 W H")
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return rearrange(x, "(C D) 1 W H -> C W H D", C=p.shape[0])


def lcc(pred):  # (W,H,D) int numpy -> cleaned
    out = pred.copy()
    for d in range(pred.shape[2]):
        p = pred[:, :, d]; o = np.zeros_like(p)
        for c in (1, 3, 2):  # LV, LA (fill holes), then MYO (no hole filling: it surrounds the LV)
            m = p == c
            if not m.any():
                continue
            lab, n = ndimage.label(m)
            if n > 1:
                m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
            if c != 2:
                m = ndimage.binary_fill_holes(m)
            o[m & (o == 0)] = c
        out[:, :, d] = o
    return out


def build_priors(cfg, selected, n_classes, device):
    """Atlas p(c | normalised position) and in-sector class fractions from the labelled images (eval geometry)."""
    ds = CAMUSSupervisedEval(cfg=cfg, is_resampled=True, split="training", selected_patients=selected)
    acc = {}; cnt = torch.zeros(n_classes); shapes = []
    for imgs, masks, pid, osp, aso in build_patch_loader(ds, batch_size=1, shuffle=False):
        view = pid[0].split("_")[1]
        imgs = rearrange(imgs, "1 C W H D -> D C W H")
        _, cone = K.split_cone(imgs)  # (D,W,H) working space
        sp = tuple(osp[j].item() for j in range(3)); a = tuple(aso[j].item() for j in range(3))
        cone_o = to_orig(rearrange(cone.float(), "D W H -> 1 W H D"), a, sp, "bilinear")[0] > 0.5  # W,H,D
        m = masks[0, 0].long()  # W,H,D at original spacing
        if cone_o.shape != m.shape:
            continue
        for d in range(m.shape[2]):
            if not cone_o[:, :, d].any():
                continue
            sx, sy = bbox(cone_o[:, :, d].numpy())
            oh = F.one_hot(m[sx, sy, d], n_classes).permute(2, 0, 1).float()[None]
            r = F.interpolate(oh, size=(AT, AT), mode="bilinear", align_corners=False)[0]
            fg = (m[:, :, d] > 0).numpy()
            if fg.any():
                shapes.append(sdm(crop_onehot(m[:, :, d].numpy(), n_classes)))
                bx, by = fg_box(fg)
                rf = F.interpolate(F.one_hot(m[bx, by, d], n_classes).permute(2, 0, 1).float()[None], size=(AT, AT),
                                   mode="bilinear", align_corners=False)[0]
                for key in ("fg", "fg_" + view):
                    acc[key] = acc.get(key, torch.zeros(n_classes, AT, AT)) + rf
            for key in ("all", view):
                acc[key] = acc.get(key, torch.zeros(n_classes, AT, AT)) + r
            inside = cone_o[:, :, d] | (m[:, :, d] > 0)
            cnt += torch.bincount(m[:, :, d][inside].reshape(-1), minlength=n_classes).float()
    atlas = {}
    for key, v in acc.items():
        t = gauss(rearrange(v, "C W H -> C W H 1"), 2.0)[..., 0]
        atlas[key] = ((t + 1e-3) / (t + 1e-3).sum(0, keepdim=True)).to(device)
    pi = cnt / cnt.sum()
    logger.info(f"priors from {len(ds)} labelled images: class fractions in sector {[round(x, 3) for x in pi.tolist()]}")
    atlas["ssm"] = ShapeModel(shapes)
    logger.info(f"shape model: {atlas['ssm'].n} shapes, {len(atlas['ssm'].sd)} modes (95% variance)")
    return atlas, pi.to(device)


def place_atlas(atlas, cone_o):  # atlas (C,AT,AT), cone_o (W,H,D) bool -> (C,W,H,D) prior (background outside the box)
    C = atlas.shape[0]; W, H, D = cone_o.shape
    out = torch.zeros(C, W, H, D, device=atlas.device); out[0] = 1.0
    for d in range(D):
        if not cone_o[:, :, d].any():
            continue
        sx, sy = bbox(cone_o[:, :, d].cpu().numpy())
        out[:, sx, sy, d] = F.interpolate(atlas[None], size=(sx.stop - sx.start, sy.stop - sy.start),
                                          mode="bilinear", align_corners=False)[0]
    return out.clamp_min(1e-4)


def box(x, r):  # (N,1,W,H) mean over a (2r+1)^2 window, borders by valid-count normalisation
    return F.avg_pool2d(x, 2 * r + 1, stride=1, padding=r, count_include_pad=False)


def guided(I, P, r, eps):
    """Edge-aware smoothing (guided filter, He et al. 2013): I (W,H,D) guide in [0,1], P (C,W,H,D) -> smoothed P."""
    out = torch.empty_like(P)
    for d in range(P.shape[3]):
        g = I[None, None, :, :, d]; p = P[:, None, :, :, d]  # (1,1,W,H), (C,1,W,H)
        mI, mp = box(g, r), box(p, r)
        a = (box(g * p, r) - mI * mp) / (box(g * g, r) - mI * mI + eps)
        b = mp - a * mI
        out[:, :, :, d] = (box(a, r) * g + box(b, r))[:, 0]
    out = out.clamp_min(0)
    return out / out.sum(0, keepdim=True).clamp_min(1e-8)


def sdm(onehot):  # (C,AT,AT) bool numpy -> signed distance (C-1,AT,AT), negative inside, for the foreground classes
    out = []
    for c in range(1, onehot.shape[0]):
        m = onehot[c]
        if not m.any():
            out.append(np.full(m.shape, float(AT), np.float32)); continue
        out.append((ndimage.distance_transform_edt(~m) - ndimage.distance_transform_edt(m)).astype(np.float32))
    return np.stack(out)


def crop_onehot(lab, n_classes):  # (W,H) int numpy -> (C,AT,AT) bool in the heart box frame
    bx, by = fg_box(lab > 0)
    oh = F.one_hot(torch.from_numpy(lab[bx, by]).long(), n_classes).permute(2, 0, 1).float()[None]
    r = F.interpolate(oh, size=(AT, AT), mode="bilinear", align_corners=False)[0]
    return F.one_hot(r.argmax(0), n_classes).permute(2, 0, 1).bool().numpy()


class ShapeModel:
    """Statistical shape model (PCA of signed distance maps, Leventon et al. 2000) of the LV/MYO/LA masks in the heart-box frame.
    project(): fit the first-pass prediction, clamp each mode to +-3 sd, reconstruct -> class probabilities (C,AT,AT)."""
    def __init__(self, shapes, var_keep=0.95, tau=2.0):
        X = np.stack([s.reshape(-1) for s in shapes]); self.mu = X.mean(0); self.tau = tau
        U, S, Vt = np.linalg.svd(X - self.mu, full_matrices=False)
        lam = S ** 2 / max(len(X) - 1, 1); keep = int(np.searchsorted(np.cumsum(lam) / lam.sum(), var_keep) + 1)
        self.V, self.sd, self.n = Vt[:keep], np.sqrt(lam[:keep]), len(X)
        self.shape = shapes[0].shape

    def project(self, lab, n_classes):
        x = sdm(crop_onehot(lab, n_classes)).reshape(-1)
        b = np.clip(self.V @ (x - self.mu), -3 * self.sd, 3 * self.sd)
        rec = (self.mu + self.V.T @ b).reshape(self.shape)
        fg = 1 / (1 + np.exp(np.clip(rec / self.tau, -30, 30)))  # inside -> 1
        P = np.concatenate([np.prod(1 - fg, 0, keepdims=True), fg]) + 1e-3
        return torch.from_numpy(P / P.sum(0, keepdims=True)).float()


def em_prior(P, inside, iters=10):
    """Per-image class proportions by EM (Saerens et al. 2002): the bank is class-balanced, so P is the posterior
    under a uniform prior; re-weight by the image's own proportions, re-estimated from the re-weighted posterior."""
    C = P.shape[0]; w = torch.full((C,), 1.0 / C, device=P.device)
    for _ in range(iters):
        Q = P * (w * C)[:, None, None, None]; Q = Q / Q.sum(0, keepdim=True).clamp_min(1e-8)
        w = Q[:, inside].mean(1).clamp_min(1e-4); w = w / w.sum()
    return Q


def variants(P, prior_atlas, prior_view, pi, mm_px, inside=None, fg_atlas=None, guide=None, ssm=None):
    """P (C,W,H,D) probabilities at original spacing -> {name: (probabilities, apply_lcc)}"""
    L = torch.log(P.clamp_min(1e-8))
    la = torch.log(prior_atlas); lv = torch.log(prior_view); lp = torch.log(pi.clamp_min(1e-6))[:, None, None, None]
    v = {"base": (P, False), "lcc": (P, True)}
    for s in (0.5, 1, 2, 4, 6, 8, 12):
        v[f"g{s:g}"] = (gauss(P, s / mm_px), False)
    for lam in (0.25, 0.5, 1):
        v[f"freq{lam:g}"] = (L + lam * lp, False)
    for lam in (0.25, 0.5, 1, 2):
        v[f"atlas{lam:g}"] = (L + lam * la, False)
    for lam in (0.1, 0.25, 0.5, 1):
        v[f"view{lam:g}"] = (L + lam * lv, False)
    for s in (4, 8):
        G = gauss(P, s / mm_px); LG = torch.log(G.clamp_min(1e-8))
        v[f"g{s}+lcc"] = (G, True)
        for lam in (0.1, 0.25):
            v[f"g{s}+freq{lam:g}"] = (LG + lam * lp, False)
            v[f"g{s}+view{lam:g}"] = (LG + lam * lv, False)
            v[f"g{s}+view{lam:g}+lcc"] = (LG + lam * lv, True)
    for lam in (0.5, 1):
        A = torch.softmax(L + lam * la, 0)
        v[f"atlas{lam:g}+g1"] = (gauss(A, 1 / mm_px), False)
        v[f"atlas{lam:g}+g1+lcc"] = (gauss(A, 1 / mm_px), True)
    v["g1+lcc"] = (gauss(P, 1 / mm_px), True)
    if fg_atlas is not None:  # two-pass: atlas aligned to the heart box of the smoothed first-pass prediction
        G4 = gauss(P, 4 / mm_px); LG = torch.log(G4.clamp_min(1e-8))
        for key, A in fg_atlas.items():
            first = torch.argmax(G4, 0)
            first[~inside] = 0
            la2 = torch.log(place_fg_atlas(A, first))
            for lam in (0.25, 0.5, 1):
                v[f"{key}{lam:g}"] = (L + lam * la2, False)
                v[f"g4+{key}{lam:g}"] = (LG + lam * la2, False)
                v[f"g4+{key}{lam:g}+lcc"] = (LG + lam * la2, True)
    if guide is not None:  # edge-aware smoothing
        for rmm in (2, 4, 8):
            r = max(1, int(round(rmm / mm_px)))
            for eps in (1e-3, 1e-2):
                Gd = guided(guide, P, r, eps)
                v[f"gf{rmm}_{eps:g}"] = (Gd, False)
            v[f"gf{rmm}_0.01+g2"] = (gauss(guided(guide, P, r, 1e-2), 2 / mm_px), False)
    if ssm is not None:  # statistical shape model prior, fitted to the smoothed first pass
        G4 = gauss(P, 4 / mm_px); LG = torch.log(G4.clamp_min(1e-8))
        first = torch.argmax(G4, 0)
        if inside is not None:
            first[~inside] = 0
        Sp = torch.full_like(P, 0.01); Sp[0] = 0.97
        for d in range(P.shape[3]):
            lab = first[:, :, d].cpu().numpy()
            if (lab > 0).sum() < 50:
                continue
            sx, sy = fg_box(lab > 0)
            Sp[:, sx, sy, d] = F.interpolate(ssm.project(lab, P.shape[0])[None].to(P.device),
                                             size=(sx.stop - sx.start, sy.stop - sy.start), mode="bilinear", align_corners=False)[0]
        ls = torch.log(Sp.clamp_min(1e-4))
        v["ssm_only"] = (Sp, False)
        for lam in (0.25, 0.5, 1):
            v[f"ssm{lam:g}"] = (L + lam * ls, False)
            v[f"g4+ssm{lam:g}"] = (LG + lam * ls, False)
    if inside is not None:
        E = em_prior(P, inside); v["em"] = (E, False)
        v["em+g4"] = (gauss(E, 4 / mm_px), False)
        G4 = gauss(P, 4 / mm_px); v["g4+em"] = (em_prior(G4, inside), False)
    v["freq0.5+g1+lcc"] = (gauss(torch.softmax(L + 0.5 * lp, 0), 1 / mm_px), True)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True); ap.add_argument("--ckpt_name", default="best")
    ap.add_argument("--pct", type=float, required=True); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=5); ap.add_argument("--cap", type=int, default=20000)
    ap.add_argument("--draws", type=int, default=3); ap.add_argument("--temp", type=float, default=30.0)
    ap.add_argument("--max_test", type=int, default=0)
    ap.add_argument("--out", default="output/explore_knn_post")
    ap.add_argument("--incone", action="store_true"); ap.add_argument("--cone_channel", action="store_true")
    ap.add_argument("--splits", default="validation,testing")
    ap.add_argument("--overrides", nargs="*", default=[])
    a = ap.parse_args()
    K.CONE_CH = a.cone_channel
    cfg = Config(overrides=[f"finetuning.num_patients={a.pct:g}", f"data.random_seed={a.seed}"] + a.overrides).cfg
    seed_everything(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = f"output/lightning_logs/pretraining/cardiac/{a.backbone}/checkpoints/{a.ckpt_name}.ckpt"
    backbone = Pix2Repv2FinetuningModule.load_from_checkpoint(path, cfg=cfg, strict=False).backbone.eval().to(device)
    n_classes = cfg.finetuning.n_classes
    selected = camus.select_nested_patient_ids(cfg)
    ds = CAMUSPatchSupervised(cfg=cfg, is_resampled=True, apply_augmentations=False, apply_elastic_transform=False,
                              selected_patients=selected, split="training")
    t0 = time.time()
    bank = K.build_bank(backbone, ds, device, a.draws, a.cap, n_classes, a.seed, incone=a.incone)
    atlas, pi = build_priors(cfg, selected, n_classes, device)
    res = {"backbone": a.backbone, "pct": a.pct, "seed": a.seed, "k": a.k, "incone": a.incone,
           "n_labelled_images": len(ds), "class_fractions": pi.tolist()}
    for split in a.splits.split(","):
        test_ds = CAMUSSupervisedEval(cfg=cfg, is_resampled=True, split=split)
        dice, pcd, n = {}, {}, 0
        with torch.no_grad():
            for i, (imgs, masks, pid, osp, aso) in enumerate(build_patch_loader(test_ds, batch_size=1, shuffle=False)):
                if a.max_test and i >= a.max_test:
                    break
                imgs = rearrange(imgs, "1 C W H D -> D C W H").to(device)
                imgs, cone = K.split_cone(imgs)
                feats = K.norm_feats(backbone(imgs))
                sp = tuple(osp[j].item() for j in range(3)); asp = tuple(aso[j].item() for j in range(3))
                masks = masks.int().to(device)
                def probs(fe):
                    logits = K.classify(fe, bank, "knn", a.k, a.temp)
                    if a.incone:
                        out = ~cone[:, None]
                        logits = torch.where(out, torch.full_like(logits, -1e4), logits)
                        logits[:, 0][out[:, 0]] = 1e4
                    Q = to_orig(torch.softmax(rearrange(logits, "D C W H -> C W H D"), 0), asp, sp, "bicubic").clamp(0, 1)
                    return Q / Q.sum(0, keepdim=True).clamp_min(1e-8)
                P = probs(feats)
                FS = {}  # feature smoothing before the kNN lookup (sigma in mm, working spacing asp)
                for smm in (1, 2, 4):
                    fsm = gauss(rearrange(feats, "D F W H -> F W H D"), smm / asp[0])
                    FS[smm] = probs(K.norm_feats(rearrange(fsm, "F W H D -> D F W H")))
                guide = to_orig(rearrange(imgs[:, :1].float(), "D 1 W H -> 1 W H D"), asp, sp, "bicubic")[0]
                lo, hi = torch.quantile(guide.flatten()[::7], 0.01), torch.quantile(guide.flatten()[::7], 0.99)
                guide = ((guide - lo) / (hi - lo + 1e-6)).clamp(0, 1)
                cone_o = to_orig(rearrange(cone.float(), "D W H -> 1 W H D"), asp, sp, "bilinear")[0] > 0.5
                view = pid[0].split("_")[1]
                prior = place_atlas(atlas["all"], cone_o)
                prior_v = place_atlas(atlas.get(view, atlas["all"]), cone_o)
                fga = {"fgatlas": atlas["fg"], "fgview": atlas.get("fg_" + view, atlas["fg"])}
                V = variants(P, prior, prior_v, pi, sp[0], cone_o, fga, guide, atlas["ssm"])
                for smm, Q in FS.items():
                    V[f"fs{smm}"] = (Q, False); V[f"fs{smm}+g4"] = (gauss(Q, 4 / sp[0]), False)
                for name, (Q, use_lcc) in V.items():
                    pred = torch.argmax(Q, 0)
                    if a.incone:
                        pred[~cone_o] = 0
                    if use_lcc:
                        pred = torch.from_numpy(lcc(pred.cpu().numpy())).to(device)
                    pred = pred[None, None]
                    assert pred.shape == masks.shape, (pred.shape, masks.shape)
                    if name not in dice:
                        dice[name] = monai.metrics.DiceMetric(include_background=False, reduction="mean", num_classes=n_classes)
                        pcd[name] = monai.metrics.DiceMetric(include_background=False, reduction="mean_batch", num_classes=n_classes)
                    dice[name](pred, masks); pcd[name](pred, masks)
                n += 1
        res[split] = {nm: {"mean_dice": float(dice[nm].aggregate().item()),
                           "per_class": [float(x) for x in pcd[nm].aggregate()]} for nm in dice}
        res[split]["n"] = n
        logger.info(f"{split} ({n} images): " + "  ".join(f"{nm} {res[split][nm]['mean_dice']*100:.2f}" for nm in dice))
    os.makedirs(a.out, exist_ok=True)
    fn = f"{a.out}/{a.backbone}_{a.pct:g}pct_seed{a.seed}.json"
    json.dump(res, open(fn, "w"), indent=1)
    logger.info(f"saved {fn} ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
