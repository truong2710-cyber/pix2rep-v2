"""EXPLORATORY (idea 4): adapt the fine-tuned model to each test patient before predicting, with no label.

For every patient of the split: reset to the fine-tuned model, then run a few steps of Pix2Rep's own pretraining loss
(pixel Barlow Twins between two augmented, spatially transformed views, sector mask on) on that patient's OWN
unlabelled frames (all half-sequence frames of both views), then predict its ED/ES images exactly like
evaluate_pix2repv2.py (full image at 0.6 mm, probabilities resampled back, same monai Dice metrics).
The projection head is the pretraining one. Views are 128-pixel patches at 0.6 mm (the scale seen at test).

modes: none  = no adaptation (must reproduce the published metrics)
       adabn = only re-estimate the batch-norm statistics on the patient's patches (no loss, no gradient)
       bn    = loss steps updating only batch-norm weights (+ their statistics)
       all   = loss steps updating the whole backbone

usage: python -m scripts.cardiac.experiments.explore_ttt --exp finetune_CAMUS_1pct_finetune_fovfull_cap512maskrescaled \
         --split testing --mode bn --steps 20 --lr 1e-3
"""
import argparse, copy, json, os, time

import monai.metrics
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

from pix2repv2.data.camus import CAMUSPatchSSL, CAMUSSupervisedEval, read_camus_split
from pix2repv2.finetuning_module import Pix2Repv2FinetuningModule
from pix2repv2.pretraining_module import Pix2Repv2PretrainingModule
from pix2repv2.utils import losses, utils
from pix2repv2.utils.utils import Config

CAP = ["pretraining.backbone.params.max_channels=512", "pretraining.backbone.params.out_channels_repr=512",
       "pretraining.min_patch_size_factor=0.9", "pretraining.max_patch_size_factor=1.0", "pretraining.valid_mask=true"]
PRETRAIN = "output/lightning_logs/pretraining/cardiac/pretrain_CAMUS_fovfull_cap512mask_rescaled/checkpoints/best.ckpt"


def ssl_loss(bb, head, batch, cfg, device):
    """Same computation as Pix2Repv2PretrainingModule.training_step (Barlow Twins, valid_mask=true, no extras)."""
    v1 = rearrange(batch[0], "B C W H 1 -> B C W H"); v2 = rearrange(batch[1], "B C W H 1 -> B C W H")
    grid = batch[2].squeeze(1)
    v2 = F.grid_sample(v2, grid, mode="bicubic", align_corners=True)
    f1 = F.grid_sample(head(bb(v1)), grid, mode="bicubic", align_corners=True)
    f2 = head(bb(v2))
    mask = F.grid_sample(rearrange(batch[3], "B C W H 1 -> B C W H").float(), grid, mode="nearest", align_corners=True) > 0.5
    return losses.barlow_loss(f1, f2, cfg.pretraining.lambda_barlow, device, valid_mask=mask)


def predict_and_score(model, loader, device, gd, pcd):
    with torch.no_grad():
        for imgs, masks, pid, orig_spacing, aso in loader:  # identical to evaluate_pix2repv2.py (CAMUS, test)
            imgs = rearrange(imgs, "1 C W H D -> D C W H").to(device)
            logits = rearrange(model(imgs), "D C W H -> C W H D")
            softmax = torch.nn.Softmax(dim=0)(logits)
            softmax, _ = utils.resample(softmax, spacing_in=tuple(s.item() for s in aso),
                                        spacing_out=tuple(s.item() for s in orig_spacing), mode="bicubic")
            pred = torch.argmax(softmax, dim=0, keepdim=True).unsqueeze(0)
            m = masks.int().to(device)
            gd(pred, m); pcd(pred, m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True); ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--split", default="testing"); ap.add_argument("--mode", default="none", choices=["none", "adabn", "bn", "all"])
    ap.add_argument("--steps", type=int, default=20); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--max_patients", type=int, default=0)
    ap.add_argument("--out", default="output/ttt/results")
    ap.add_argument("--freeze_bn_stats", action="store_true", help="keep the fine-tuned batch-norm statistics during adaptation")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = a.seed if a.seed is not None else (int(a.exp.rsplit("_seed", 1)[1]) if "_seed" in a.exp else 42)
    cfg = Config(overrides=CAP + [f"data.random_seed={seed}"]).cfg
    torch.manual_seed(seed); np.random.seed(seed)

    base = Pix2Repv2FinetuningModule.load_from_checkpoint(f"output/ttt/ckpts/{a.exp}.ckpt", cfg=cfg, strict=True, map_location="cpu")
    base.eval().to(device)
    head = Pix2Repv2PretrainingModule(cfg).projection_head
    sd = torch.load(PRETRAIN, map_location="cpu", weights_only=False)["state_dict"]
    head.load_state_dict({k[len("projection_head."):]: v for k, v in sd.items() if k.startswith("projection_head.")})
    head.to(device).eval()

    gd = monai.metrics.DiceMetric(include_background=False, reduction="mean", num_classes=4)
    pcd = monai.metrics.DiceMetric(include_background=False, reduction="mean_batch", num_classes=4, return_with_label=True)
    pids = read_camus_split(os.environ["CAMUS_DATASET_FOLDER"], a.split)
    if a.max_patients: pids = pids[:a.max_patients]
    ssl_all = CAMUSPatchSSL(cfg=cfg, split=a.split) if a.mode != "none" else None
    t0 = time.time()
    for i, pid in enumerate(pids):
        model = copy.deepcopy(base) if a.mode != "none" else base
        if a.mode != "none":
            # 128-pixel views at 0.6 mm: patch side as a fraction of the patient's smaller image side at 0.6 mm
            ed = nib.load(f"{os.environ['CAMUS_DATASET_FOLDER']}/database_nifti/{pid}/{pid}_2CH_ED.nii")
            short = min(ed.shape[:2]) * float(ed.header.get_zooms()[0]) / 0.6
            ssl_all.min_patch_size_factor = ssl_all.max_patch_size_factor = min(1.0, 128 / short)
            idx = [k for k, (p, _) in enumerate(ssl_all.slice_indices) if f"/{pid}/" in p]
            loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ssl_all, idx), batch_size=a.batch, shuffle=True, drop_last=True)
            bb = model.backbone
            for p in head.parameters(): p.requires_grad_(False)
            if a.mode == "bn":
                params = [p for mod in bb.modules() if isinstance(mod, torch.nn.BatchNorm2d) for p in mod.parameters()]
            else:
                params = list(bb.parameters())
            for p in bb.parameters(): p.requires_grad_(False)
            for p in params: p.requires_grad_(a.mode in ("bn", "all"))
            opt = torch.optim.Adam(params, lr=a.lr) if a.mode in ("bn", "all") else None
            bb.eval() if a.freeze_bn_stats else bb.train(); head.eval()
            step = 0
            while step < a.steps:
                for batch in loader:
                    batch = [b.to(device) for b in batch]
                    if a.mode == "adabn":
                        with torch.no_grad():
                            bb(rearrange(batch[0], "B C W H 1 -> B C W H"))
                    else:
                        loss = ssl_loss(bb, head, batch, cfg, device)
                        opt.zero_grad(); loss.backward(); opt.step()
                    step += 1
                    if step >= a.steps: break
            model.eval()
        ev = CAMUSSupervisedEval(cfg=cfg, split=a.split, selected_patients=[pid])
        predict_and_score(model, torch.utils.data.DataLoader(ev, batch_size=1), device, gd, pcd)
        if (i + 1) % 10 == 0 or i + 1 == len(pids):
            print(f"[{i + 1}/{len(pids)}] running Dice {gd.aggregate().item() * 100:.2f} ({time.time() - t0:.0f}s)", flush=True)
    res = {"exp": a.exp, "args": vars(a), "mean_global_dice": float(gd.aggregate().item()),
           "per_class_global_dice": {k: float(v) for k, v in pcd.aggregate().items()}}
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.exp}_{a.split}_{a.mode}" + ("" if a.mode in ("none",) else f"_s{a.steps}") + ("" if a.mode in ("none", "adabn") else f"_lr{a.lr:g}") + ("_frozenstats" if a.freeze_bn_stats else "")
    json.dump(res, open(f"{a.out}/{tag}.json", "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
