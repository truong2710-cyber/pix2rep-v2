"""Train / evaluate the re-implemented MICCAI 2025 ultrasound adapter model on CAMUS (paper protocol).

Protocol (paper, Sec. 4): CAMUS ED/ES frames of the 2- and 4-chamber views with left-ventricle and left-atrium labels, all
images resized to 224x224, 300 epochs, MONAI DiceCELoss, Adam with linear warmup (0 -> 1e-4) + cosine decay, model with the
lowest validation loss is evaluated, augmentation (flip, rotation, scaling, contrast, Gaussian noise, smoothing; p = 0.5).
Dice (%) = mean over LV and LA of the per-image Dice (myocardium is not a target of the paper: it is merged into background).

Data split: CAMUS_SPLIT_VARIANT=m25 -> our seeded 300/100/100 patient split (the authors' lists are not public); label fractions
use the same nested patient subsets (same seeds) as our own pretraining-based runs.

usage: python miccai25_repro/train.py --pct 10 --seed 1 [--epochs 300 --bs 8 --lr 1e-4]
"""
import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from monai.losses import DiceCELoss

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CAMUS_DATASET_FOLDER", os.path.join(ROOT, "data", "CAMUS_processed"))
os.environ.setdefault("CAMUS_SPLIT_VARIANT", "m25")

from adpseg import AdpSeg  # noqa: E402
from pix2repv2.data import camus as cam  # noqa: E402

SIZE = 224


def load_split(split: str, patients=None):
    """Returns images (N,1,224,224) float [0,1], labels (N,224,224) long in {0 bg(+myo), 1 LV, 2 LA}, and item names."""
    folder = os.environ["CAMUS_DATASET_FOLDER"]
    pids = cam.read_camus_split(folder, split)
    if patients is not None:
        keep = set(patients)
        pids = [p for p in pids if p in keep]
    imgs, labs, names = [], [], []
    for pid in pids:
        pdir = cam._patient_dir(folder, pid)
        for view in cam.CAMUS_VIEWS:
            for inst in cam.CAMUS_INSTANTS:
                base = os.path.join(pdir, f"{pid}_{view}_{inst}")
                try:
                    ip, gp = cam._resolve_nifti(base), cam._resolve_nifti(base + "_gt")
                except FileNotFoundError:
                    continue
                im = torch.from_numpy(cam._load_frame(ip, None))[None, None]  # (1,1,W,H), values in [0,255]
                gt = torch.from_numpy(np.rint(cam._load_frame(gp, None)))[None, None]
                im = F.interpolate(im, size=(SIZE, SIZE), mode="bilinear", align_corners=False) / 255.0
                gt = F.interpolate(gt, size=(SIZE, SIZE), mode="nearest")[0, 0].long()
                lab = torch.zeros_like(gt)
                lab[gt == 1] = 1  # LV cavity
                lab[gt == 3] = 2  # left atrium (myocardium = 2 in the raw labels -> background, as in the paper)
                imgs.append(im[0].clamp(0, 1))
                labs.append(lab)
                names.append(f"{pid}_{view}_{inst}")
    return torch.stack(imgs), torch.stack(labs), names


def select_patients(pct: float, seed: int):
    cfg = SimpleNamespace(data=SimpleNamespace(random_seed=seed), finetuning=SimpleNamespace(num_patients=pct))
    return cam.select_nested_patient_ids(cfg)


def gaussian_blur(x, sigma):
    k = int(2 * math.ceil(2 * sigma) + 1)
    ax = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k).expand(x.shape[1], 1, 1, k), groups=x.shape[1])
    x = F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1).expand(x.shape[1], 1, k, 1), groups=x.shape[1])
    return x


@torch.no_grad()
def augment(x, y, p=0.5, rot_deg=20.0, scale=(0.8, 1.2), contrast=(0.7, 1.3), noise_std=0.05, sigma=(0.5, 1.5)):
    """x (B,1,H,W) in [0,1], y (B,H,W) long. Each transform is applied per sample with probability p."""
    B = x.shape[0]
    dev = x.device
    rnd = lambda: torch.rand(B, device=dev)
    # flip
    flip = rnd() < p
    x = torch.where(flip.view(B, 1, 1, 1), x.flip(-1), x)
    y = torch.where(flip.view(B, 1, 1), y.flip(-1), y)
    # rotation + scaling (one affine warp)
    do_rot, do_sc = rnd() < p, rnd() < p
    ang = (torch.rand(B, device=dev) * 2 - 1) * rot_deg * math.pi / 180 * do_rot
    sc = torch.where(do_sc, torch.empty(B, device=dev).uniform_(*scale), torch.ones(B, device=dev))
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, torch.zeros_like(cos)], 1), torch.stack([sin, cos, torch.zeros_like(cos)], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y = F.grid_sample(y[:, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0].long()
    # contrast
    do = (rnd() < p).view(B, 1, 1, 1)
    c = torch.empty(B, 1, 1, 1, device=dev).uniform_(*contrast)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = torch.where(do, (x - m) * c + m, x)
    # gaussian noise
    do = (rnd() < p).view(B, 1, 1, 1)
    x = torch.where(do, x + torch.randn_like(x) * noise_std, x)
    # smoothing
    do = rnd() < p
    if do.any():
        s = float(np.random.uniform(*sigma))
        x = torch.where(do.view(B, 1, 1, 1), gaussian_blur(x, s), x)
    return x.clamp(0, 1), y


def dice_per_class(logits, y, n_classes=3):
    """Per-image Dice for foreground classes 1..C-1 (empty GT and empty prediction -> 1). returns (B, C-1)."""
    pred = logits.argmax(1)
    out = []
    for c in range(1, n_classes):
        p, g = (pred == c).flatten(1).float(), (y == c).flatten(1).float()
        inter, den = (p * g).sum(1), p.sum(1) + g.sum(1)
        out.append(torch.where(den > 0, 2 * inter / den.clamp(min=1), torch.ones_like(den)))
    return torch.stack(out, 1)


@torch.no_grad()
def evaluate(model, X, Y, loss_fn, bs, amp):
    model.eval()
    tot, dices = 0.0, []
    for i in range(0, len(X), bs):
        x, y = X[i:i + bs].cuda(non_blocking=True), Y[i:i + bs].cuda(non_blocking=True)
        with amp:
            lg = model(x)
        tot += float(loss_fn(lg.float(), y[:, None])) * len(x)
        dices.append(dice_per_class(lg.float(), y).cpu())
    return tot / len(X), torch.cat(dices)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pct", type=float, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup_frac", type=float, default=0.03)
    ap.add_argument("--exp", type=str, default=None)
    ap.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    ap.add_argument("--no_dino", action="store_true")
    ap.add_argument("--concat", action="store_true", help="concatenate instead of interleave (ablation)")
    ap.add_argument("--no_adapters", action="store_true")
    args = ap.parse_args()
    exp = args.exp or f"adpseg_{int(args.pct)}pct_seed{args.seed}"
    out_dir = os.path.join(ROOT, "miccai25_repro", "results")
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    patients = select_patients(args.pct, args.seed)
    Xtr, Ytr, _ = load_split("training", patients)
    Xva, Yva, _ = load_split("validation")
    Xte, Yte, names_te = load_split("testing")
    print(f"[{exp}] train {len(Xtr)} imgs ({len(patients)} patients), val {len(Xva)}, test {len(Xte)}", flush=True)

    cap = torch.cuda.get_device_capability()
    mode = args.amp if args.amp != "auto" else ("bf16" if cap[0] >= 8 else "fp16")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(mode)
    amp = torch.autocast("cuda", dtype=dtype) if dtype else torch.autocast("cuda", enabled=False)
    scaler = torch.amp.GradScaler("cuda", enabled=(mode == "fp16"))

    model = AdpSeg(n_classes=3, use_dino=not args.no_dino, interleave_dino=not args.concat, use_adapters=not args.no_adapters).cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params {sum(p.numel() for p in params)/1e6:.2f}M, amp={mode}", flush=True)
    opt = torch.optim.Adam(params, lr=args.lr)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)

    steps_per_epoch = math.ceil(len(Xtr) / args.bs)
    total = steps_per_epoch * args.epochs
    warm = max(1, int(args.warmup_frac * total))
    lr_at = lambda s: args.lr * (s + 1) / warm if s < warm else args.lr * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))

    best, best_ep, best_state, step, t0 = float("inf"), -1, None, 0, time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        run = 0.0
        for i in range(0, len(Xtr), args.bs):
            idx = perm[i:i + args.bs]
            if len(idx) < 2:  # BatchNorm needs >1 sample
                continue
            x, y = Xtr[idx].cuda(non_blocking=True), Ytr[idx].cuda(non_blocking=True)
            x, y = augment(x, y)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with amp:
                lg = model(x)
            loss = loss_fn(lg.float(), y[:, None])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run += float(loss) * len(idx)
            step += 1
        vloss, vd = evaluate(model, Xva, Yva, loss_fn, 16, amp)
        if vloss < best:
            best, best_ep, best_state = vloss, ep, model.trainable_state_dict()
        if ep % 10 == 0 or ep == args.epochs - 1:
            print(f"[{exp}] ep {ep:3d} train {run/len(Xtr):.4f} val_loss {vloss:.4f} val_dice(LV,LA) {100*vd.mean(0).tolist()[0]:.1f}/{100*vd.mean(0).tolist()[1]:.1f}"
                  f" best {best:.4f}@{best_ep}  {time.time()-t0:.0f}s", flush=True)

    torch.save({"state_dict": best_state, "args": vars(args), "best_epoch": best_ep, "patients": patients}, os.path.join(out_dir, f"{exp}.pt"))
    model.load_state_dict(best_state, strict=False)
    tloss, td = evaluate(model, Xte, Yte, loss_fn, 16, amp)
    per_img = td.mean(1)
    res = dict(exp=exp, pct=args.pct, seed=args.seed, epochs=args.epochs, bs=args.bs, lr=args.lr, best_val_loss=best, best_epoch=best_ep,
               test_loss=tloss, lv=float(td[:, 0].mean()), la=float(td[:, 1].mean()), lvla_per_image=float(per_img.mean()),
               n_test=len(td), train_images=len(Xtr), minutes=(time.time() - t0) / 60, per_image=dict(zip(names_te, per_img.tolist())),
               amp=mode, args=vars(args))
    json.dump(res, open(os.path.join(out_dir, f"{exp}.json"), "w"), indent=1)
    print(f"[{exp}] TEST  LV {100*res['lv']:.2f}  LA {100*res['la']:.2f}  LV/LA mean {100*res['lvla_per_image']:.2f}  (best val epoch {best_ep})", flush=True)


if __name__ == "__main__":
    main()
