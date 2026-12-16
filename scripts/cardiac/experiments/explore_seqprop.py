"""EXPLORATORY (idea 1): carry the manual ED and ES labels through each patient's own ED -> ES half sequence.

Each in-between frame is labelled by matching its pixels, in the FROZEN pretrained backbone's features, to (a) a small
window of the previous frame and (b) a larger window of the labelled end frame; the labels of the top-k most similar
pixels are averaged. This runs forward from ED and backward from ES; the two passes are blended by distance to each end.
Preprocessing is the evaluation one: each frame resampled to 0.6 mm (bicubic), intensities rescaled to [0, 1]
(1-99 percentiles); probabilities are resampled back to the native grid (bicubic) before the argmax.

The end frames always carry the MANUAL ED/ES labels (those the baseline trains on). Sequences stored ES -> ED are
detected from the images. CAMUS's own sequence labels are used ONLY to measure accuracy (--eval) or, explicitly, to
write the reference upper-bound files (--write_oracle), never to make the carried-over labels.

usage:
  python -m scripts.cardiac.experiments.explore_seqprop --eval --patients 40 [--include_selected]
  python -m scripts.cardiac.experiments.explore_seqprop --write output/seqprop/prop --pids patient0037 ...
  python -m scripts.cardiac.experiments.explore_seqprop --write_oracle output/seqprop/oracle --pids ...
"""
import argparse, json, os, time

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
import torchio as tio

from pix2repv2.data.camus import read_camus_split
from pix2repv2.finetuning_module import Pix2Repv2FinetuningModule
from pix2repv2.utils import utils
from pix2repv2.utils.utils import Config

ROOT = os.path.join(os.environ.get("CAMUS_DATASET_FOLDER", "data/CAMUS_processed"), "database_nifti")
BACKBONE = "pretrain_CAMUS_fovfull_cap512mask_rescaled"  # the best setting's backbone
CAP = ["pretraining.backbone.params.max_channels=512", "pretraining.backbone.params.out_channels_repr=512"]
SP = 0.6


def load(p):
    n = nib.load(p)
    return np.asarray(n.dataobj).astype(np.float32), n


def manual(pid, view, inst):
    a, _ = load(f"{ROOT}/{pid}/{pid}_{view}_{inst}.nii")
    g, _ = load(f"{ROOT}/{pid}/{pid}_{view}_{inst}_gt.nii")
    return a.squeeze(), np.rint(g.squeeze()).astype(np.int64)


def orientation(seq, ed, es):
    """+1 if the sequence runs ED -> ES, -1 if stored ES -> ED (checked on the images)."""
    fwd = np.abs(seq[..., 0] - ed).mean() + np.abs(seq[..., -1] - es).mean()
    bwd = np.abs(seq[..., 0] - es).mean() + np.abs(seq[..., -1] - ed).mean()
    assert min(fwd, bwd) < 1e-3, "end frames do not match the ED/ES images"
    return 1 if fwd <= bwd else -1


def prep(frame, spacing):
    """Evaluation preprocessing for one native frame (W, H) -> (1, W', H') tensor and actual spacing."""
    t = torch.tensor(frame)[None, :, :, None]
    t, sp_out = utils.resample(img=t, spacing_in=spacing, spacing_out=(SP, SP, 1.0), mode="bicubic")
    t = tio.RescaleIntensity(out_min_max=(0, 1), percentiles=(1, 99))(tio.ScalarImage(tensor=t)).data
    return t[..., 0], tuple(float(s) for s in sp_out)


def onehot_at(gt, spacing, n=4):
    lab, _ = utils.resample(img=torch.tensor(gt).float()[None, :, :, None], spacing_in=spacing,
                            spacing_out=(SP, SP, 1.0), mode="nearest")
    return F.one_hot(lab[0, ..., 0].round().long(), n).permute(2, 0, 1).float()  # (C, W', H')


def windows(r):
    o = torch.arange(-r, r + 1)
    dy, dx = torch.meshgrid(o, o, indexing="ij")
    return dy.flatten(), dx.flatten()


def match(f, refs, k, tau):
    """f: (D, W, H) normalised features of the target frame; refs: list of (features, labels (C, W, H), radius).
    Returns label probabilities (C, W, H) from the top-k most similar pixels over all windows."""
    sims, labs = [], []
    D, W, H = f.shape
    for fr, lr, r in refs:
        fp = F.pad(fr, (r, r, r, r))
        lp = F.pad(lr, (r, r, r, r))
        vp = F.pad(torch.ones(1, W, H, device=f.device), (r, r, r, r))
        dy, dx = windows(r)
        for a, b in zip(dy.tolist(), dx.tolist()):
            sl = (slice(None), slice(r + a, r + a + W), slice(r + b, r + b + H))
            s = (f * fp[sl]).sum(0)
            s = torch.where(vp[sl][0] > 0, s, torch.full_like(s, -2.0))
            sims.append(s.half()); labs.append(lp[sl].half())
    sims = torch.stack(sims)                      # (N, W, H)
    top, idx = sims.float().topk(k, dim=0)        # (k, W, H)
    w = torch.softmax(top / tau, dim=0)
    labs = torch.stack(labs)                      # (N, C, W, H)
    g = torch.gather(labs, 0, idx[:, None].expand(-1, labs.shape[1], -1, -1)).float()
    return (w[:, None] * g).sum(0)


@torch.no_grad()
def propagate(backbone, seq, spacing, ed_lab, es_lab, r_prev, r_key, k, tau, device):
    """seq: (W, H, T) native, ordered ED -> ES. Returns soft labels at 0.6 mm for every frame + per-frame spacing."""
    T = seq.shape[-1]
    frames, sps = zip(*[prep(seq[..., t], spacing) for t in range(T)])
    feats = []
    for t in range(T):
        x = frames[t][None].to(device)
        feats.append(F.normalize(backbone(x)[0].float(), dim=0).half())
    ed = onehot_at(ed_lab, spacing).to(device); es = onehot_at(es_lab, spacing).to(device)

    def run(order, key_lab):
        out = {order[0]: key_lab}
        key_f = feats[order[0]].float()
        for prev, t in zip(order[:-1], order[1:]):
            out[t] = match(feats[t].float(), [(feats[prev].float(), out[prev], r_prev), (key_f, key_lab, r_key)], k, tau)
        return out

    fw = run(list(range(T)), ed)
    bw = run(list(range(T - 1, -1, -1)), es)
    probs = []
    for t in range(T):
        a = t / (T - 1)
        p = (1 - a) * fw[t] + a * bw[t]
        if t == 0: p = ed
        if t == T - 1: p = es
        probs.append(p)
    return probs, sps


def to_native(p, sp_out, spacing, shape):
    q, _ = utils.resample(img=p.cpu()[..., None], spacing_in=sp_out, spacing_out=spacing, mode="bicubic")
    lab = q[..., 0].argmax(0).numpy()
    assert lab.shape == shape, (lab.shape, shape)
    return lab


def dice(a, b, c):
    a, b = a == c, b == c
    s = a.sum() + b.sum()
    return np.nan if s == 0 else 2 * (a & b).sum() / s


def load_backbone(device):
    cfg = Config(overrides=CAP).cfg
    path = f"output/lightning_logs/pretraining/cardiac/{BACKBONE}/checkpoints/best.ckpt"
    m = Pix2Repv2FinetuningModule.load_from_checkpoint(path, cfg=cfg, strict=False, map_location="cpu")
    return m.backbone.to(device).eval()


def sequence(pid, view):
    seq, nii = load(f"{ROOT}/{pid}/{pid}_{view}_half_sequence.nii")
    spacing = tuple(float(z) for z in nii.header.get_zooms()[:2]) + (1.0,)
    ed_img, ed_lab = manual(pid, view, "ED"); es_img, es_lab = manual(pid, view, "ES")
    o = orientation(seq, ed_img, es_img)
    return seq, nii, spacing, ed_lab, es_lab, o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--patients", type=int, default=40)
    ap.add_argument("--include_selected", action="store_true")
    ap.add_argument("--write"); ap.add_argument("--write_oracle"); ap.add_argument("--pids", nargs="*", default=[])
    ap.add_argument("--r_prev", type=int, default=6); ap.add_argument("--r_key", type=int, default=12)
    ap.add_argument("--k", type=int, default=10); ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--out_json", default="output/seqprop/eval.json")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    views = ("2CH", "4CH")

    if a.write_oracle:  # reference upper bound: CAMUS sequence labels, end frames replaced by the manual labels
        for pid in a.pids:
            for v in views:
                seq, nii, spacing, ed_lab, es_lab, o = sequence(pid, v)
                g, gn = load(f"{ROOT}/{pid}/{pid}_{v}_half_sequence_gt.nii")
                g = np.rint(g).astype(np.int16)
                g[..., 0], g[..., -1] = (ed_lab, es_lab) if o == 1 else (es_lab, ed_lab)
                os.makedirs(f"{a.write_oracle}/{pid}", exist_ok=True)
                nib.save(nib.Nifti1Image(g, gn.affine, gn.header), f"{a.write_oracle}/{pid}/{pid}_{v}_half_sequence_gt.nii")
        print("oracle written", a.write_oracle, len(a.pids)); return

    backbone = load_backbone(device)
    if a.write:
        for pid in a.pids:
            for v in views:
                t0 = time.time()
                seq, nii, spacing, ed_lab, es_lab, o = sequence(pid, v)
                s = seq if o == 1 else seq[..., ::-1].copy()
                probs, sps = propagate(backbone, s, spacing, ed_lab, es_lab, a.r_prev, a.r_key, a.k, a.tau, device)
                labs = np.stack([to_native(p, sp, spacing, s.shape[:2]) for p, sp in zip(probs, sps)], -1)
                labs[..., 0], labs[..., -1] = ed_lab, es_lab
                if o == -1: labs = labs[..., ::-1]
                os.makedirs(f"{a.write}/{pid}", exist_ok=True)
                gn = nib.load(f"{ROOT}/{pid}/{pid}_{v}_half_sequence_gt.nii")
                nib.save(nib.Nifti1Image(labs.astype(np.int16), gn.affine, gn.header), f"{a.write}/{pid}/{pid}_{v}_half_sequence_gt.nii")
                print(pid, v, "T", s.shape[-1], "dir", o, f"{time.time() - t0:.0f}s", flush=True)
        return

    # --eval: accuracy on in-between frames of TRAINING patients, against CAMUS's sequence labels
    train = read_camus_split(os.path.dirname(ROOT), "training")
    sel = sorted({p for s in ("", "_seed1", "_seed2") for p in json.load(open(
        f"output/lightning_logs/finetuning/cardiac/finetune_CAMUS_1pct_finetune_fovfull_cap512maskrescaled{s}/checkpoints/selected_patients.json"))})
    rng = np.random.RandomState(0)
    pids = (sel if a.include_selected else []) + [p for p in rng.permutation(train).tolist() if p not in sel][:a.patients]
    res = {"carried": [], "nearest_end": [], "blend": []}
    for i, pid in enumerate(pids):
        for v in views:
            seq, nii, spacing, ed_lab, es_lab, o = sequence(pid, v)
            s = seq if o == 1 else seq[..., ::-1].copy()
            g, _ = load(f"{ROOT}/{pid}/{pid}_{v}_half_sequence_gt.nii"); g = np.rint(g).astype(np.int64)
            if o == -1: g = g[..., ::-1]
            T = s.shape[-1]
            probs, sps = propagate(backbone, s, spacing, ed_lab, es_lab, a.r_prev, a.r_key, a.k, a.tau, device)
            for t in range(1, T - 1):
                al = t / (T - 1)
                pred = to_native(probs[t], sps[t], spacing, s.shape[:2])
                near = ed_lab if al < 0.5 else es_lab
                bl = ((1 - al) * np.eye(4)[ed_lab] + al * np.eye(4)[es_lab]).argmax(-1)
                for key, pr in (("carried", pred), ("nearest_end", near), ("blend", bl)):
                    res[key].append([dice(pr, g[..., t], c) for c in (1, 2, 3)])
        m = {k: np.nanmean(np.array(v) * 100, 0).round(1).tolist() for k, v in res.items()}
        print(f"[{i + 1}/{len(pids)}] frames {len(res['carried'])} | " + " | ".join(f"{k} {np.mean(x):.1f} {x}" for k, x in m.items()), flush=True)
    os.makedirs(os.path.dirname(a.out_json), exist_ok=True)
    json.dump({"args": vars(a), "pids": pids, "dice_lv_myo_la": m}, open(a.out_json, "w"), indent=1)


if __name__ == "__main__":
    main()
