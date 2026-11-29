"""Rescale the conv weights of a pretrained Pix2Rep-v2 U-Net WITHOUT changing its function.

Every conv in DoubleConv is followed by BatchNorm, so scaling conv weights by `a` is exactly
compensated by scaling the BN running_mean by `a` and running_var by `a**2` (eval mode), and by the
batch statistics themselves (train mode). Only BN eps breaks the exact invariance. ConvTranspose
('up.*') weights are NOT scale-invariant (their output is concatenated with a skip) and are left alone.

Hypothesis tested: pretraining inflates weight norms, which shrinks the *effective* learning rate of
scale-invariant layers (~ lr / ||w||^2), so finetuning with a small lr barely moves the backbone.

Usage:
  python -m scripts.cardiac.experiments.rescale_backbone --src pretrain_CAMUS_ep27 --dst pretrain_CAMUS_ep27_rescaled [--factor 0.2]
Default target: each conv layer gets the RMS of PyTorch's default init for that layer.
"""
import argparse, os, torch
from pix2repv2.models.registry import build_backbone
from pix2repv2.utils.utils import Config

ROOT = "output/lightning_logs/pretraining/cardiac"


def rescale(sd, init_rms, factor=None):
    sd = {k: v.clone() for k, v in sd.items()}
    report = []
    for k, w in list(sd.items()):
        if not (k.startswith("backbone.") and k.endswith("double_conv.0.weight") or
                k.startswith("backbone.") and k.endswith("double_conv.3.weight")):
            continue
        if w.ndim != 4:
            continue
        a = factor if factor is not None else init_rms[k[len("backbone."):]] / w.float().pow(2).mean().sqrt().item()
        bn = k.rsplit(".", 2)[0] + (".1" if k.endswith("0.weight") else ".4")
        sd[k] = w * a
        sd[bn + ".running_mean"] = sd[bn + ".running_mean"] * a
        sd[bn + ".running_var"] = sd[bn + ".running_var"] * a * a
        report.append((k, a))
    return sd, report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True); p.add_argument("--dst", required=True)
    p.add_argument("--ckpt_name", default="best"); p.add_argument("--factor", type=float, default=None)
    p.add_argument("--overrides", nargs="*", default=[], help="hydra overrides used to build the backbone (e.g. U-Net channel cap)")
    a = p.parse_args()
    cfg = Config(overrides=a.overrides).cfg
    torch.manual_seed(0)
    fresh = build_backbone(cfg)
    init_rms = {k: v.float().pow(2).mean().sqrt().item() for k, v in fresh.state_dict().items() if v.ndim == 4}
    ck = torch.load(f"{ROOT}/{a.src}/checkpoints/{a.ckpt_name}.ckpt", map_location="cpu", weights_only=False)
    new_sd, rep = rescale(ck["state_dict"], init_rms, a.factor)

    # ---- verify function preservation (eval and train mode) ----
    def feats(sd, train):
        m = build_backbone(cfg); m.load_state_dict({k[9:]: v for k, v in sd.items() if k.startswith("backbone.")})
        m.train(train); torch.manual_seed(1); x = torch.rand(16, 1, 128, 128)
        with torch.no_grad(): return m(x)
    for train in (False, True):
        f0, f1 = feats(ck["state_dict"], train), feats(new_sd, train)
        print(f"{'train' if train else 'eval '} mode: rel. output diff = {(f0-f1).norm()/f0.norm():.2e}")
    import numpy as np
    s = np.array([x[1] for x in rep]); print(f"scale factors: min {s.min():.3f} median {np.median(s):.3f} max {s.max():.3f}  ({len(s)} conv layers)")
    ck["state_dict"] = new_sd
    out = f"{ROOT}/{a.dst}/checkpoints"; os.makedirs(out, exist_ok=True)
    torch.save(ck, f"{out}/{a.ckpt_name}.ckpt"); print("saved", f"{out}/{a.ckpt_name}.ckpt")


if __name__ == "__main__":
    main()
