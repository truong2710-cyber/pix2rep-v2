"""EXPLORATORY: linear probe on merged frozen features. Three heads trained side by side on the SAME batches:
pix = Pix2Rep backbone only, dino = frozen DINOv3 only, both = concatenation. Head = BatchNorm + 1x1 conv.
Labelled subset = same nested patients/seeds as the fine-tuning runs; evaluation = official test loader and Dice code.
Note: this is its own small training loop, so compare the three heads with each other, not with the sheet's linear probes.

usage: python -m scripts.cardiac.experiments.explore_fusion_probe --backbone pretrain_CAMUS_fovfull_cap512 --pct 1 --seed 42 \
          --overrides pretraining.backbone.params.max_channels=512 pretraining.backbone.params.out_channels_repr=512
"""
import argparse, json, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F
import monai.losses
import monai.metrics
from einops import rearrange
from lightning import seed_everything
from loguru import logger

from pix2repv2.data import camus
from pix2repv2.data.acdc import build_patch_loader
from pix2repv2.data.camus import CAMUSPatchSupervised, CAMUSSupervisedEval
from pix2repv2.finetuning_module import Pix2Repv2FinetuningModule
from pix2repv2.utils import utils
from pix2repv2.utils.utils import Config
from scripts.cardiac.experiments.explore_dino_atlas import dino_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True); ap.add_argument("--pct", type=float, required=True)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--dino", default="facebook/dinov3-vitb16-pretrain-lvd1689m")
    ap.add_argument("--out", default="output/explore_fusion"); ap.add_argument("--overrides", nargs="*", default=[])
    a = ap.parse_args()
    cfg = Config(overrides=[f"finetuning.num_patients={a.pct:g}", f"data.random_seed={a.seed}"] + a.overrides).cfg
    seed_everything(a.seed)
    device = torch.device("cuda")
    path = f"output/lightning_logs/pretraining/cardiac/{a.backbone}/checkpoints/best.ckpt"
    backbone = Pix2Repv2FinetuningModule.load_from_checkpoint(path, cfg=cfg, strict=False).backbone.eval().to(device)
    from transformers import AutoModel
    dino = AutoModel.from_pretrained(a.dino).eval().to(device)
    for m in (backbone, dino):
        for p in m.parameters():
            p.requires_grad_(False)
    C = cfg.finetuning.n_classes

    @torch.no_grad()
    def feats(x):  # (B,1,A,B) -> dict of feature maps
        fp = backbone(x).float()
        fd = torch.cat([dino_map(dino, x[i:i + 1], x.shape[2], x.shape[3]) for i in range(len(x))])
        return {"pix": fp, "dino": fd, "both": torch.cat([fp, fd], 1)}

    selected = camus.select_nested_patient_ids(cfg)
    ds = CAMUSPatchSupervised(cfg=cfg, is_resampled=True, apply_augmentations=True, apply_elastic_transform=True,
                              selected_patients=selected, split="training")
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=4, drop_last=False)
    heads, opts, scheds = {}, {}, {}
    loss_fn = monai.losses.DiceCELoss(softmax=True, to_onehot_y=True, include_background=False)
    it, t0 = 0, time.time()
    while it < a.iters:
        for batch in loader:
            x = rearrange(batch[0], "B C W H 1 -> B C W H").float().to(device)
            y = rearrange(batch[1], "B C W H 1 -> B C W H").long().to(device)
            f = feats(x)
            if not heads:
                for k, v in f.items():
                    heads[k] = nn.Sequential(nn.BatchNorm2d(v.shape[1]), nn.Conv2d(v.shape[1], C, 1)).to(device)
                    opts[k] = torch.optim.AdamW(heads[k].parameters(), lr=a.lr, weight_decay=1e-4)
                    scheds[k] = torch.optim.lr_scheduler.CosineAnnealingLR(opts[k], T_max=a.iters)
            for k in heads:
                opts[k].zero_grad()
                loss = loss_fn(heads[k](f[k]), y)
                loss.backward(); opts[k].step(); scheds[k].step()
            it += 1
            if it % 100 == 0:
                logger.info(f"iter {it} loss(both) {loss.item():.3f} ({time.time()-t0:.0f}s)")
            if it >= a.iters:
                break
    for h in heads.values():
        h.eval()
    test = build_patch_loader(CAMUSSupervisedEval(cfg=cfg, is_resampled=True), batch_size=1, shuffle=False)
    dice = {k: monai.metrics.DiceMetric(include_background=False, reduction="mean", num_classes=C) for k in heads}
    pcd = {k: monai.metrics.DiceMetric(include_background=False, reduction="mean_batch", num_classes=C) for k in heads}
    with torch.no_grad():
        for imgs, masks, pid, orig_spacing, actual_spacing_out in test:
            x = rearrange(imgs, "1 C W H D -> D C W H").float().to(device)
            f = feats(x)
            sw, sh, sd = (orig_spacing[j].item() for j in range(3))
            aso = tuple(actual_spacing_out[j].item() for j in range(3))
            m = masks.int().to(device)
            for k, h in heads.items():
                sm = torch.softmax(rearrange(h(f[k]), "D C W H -> C W H D"), 0)
                sm, _ = utils.resample(sm, spacing_in=aso, spacing_out=(sw, sh, sd), mode="bicubic")
                pred = torch.argmax(sm, 0, keepdim=True).unsqueeze(0)
                dice[k](pred, m); pcd[k](pred, m)
    res = {"backbone": a.backbone, "pct": a.pct, "seed": a.seed, "iters": a.iters, "dino": a.dino}
    for k in heads:
        res[k] = {"mean_dice": float(dice[k].aggregate().item()), "per_class": [float(v) for v in pcd[k].aggregate()]}
        logger.info(f"{k}: mean Dice {res[k]['mean_dice']*100:.1f} per class {[round(v*100,1) for v in res[k]['per_class']]}")
    os.makedirs(a.out, exist_ok=True)
    fn = f"{a.out}/{a.backbone}_{a.pct:g}pct_seed{a.seed}.json"
    json.dump(res, open(fn, "w"), indent=1)
    logger.info(f"saved {fn} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
