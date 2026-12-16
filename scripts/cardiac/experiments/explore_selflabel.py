"""EXPLORATORY: transductive self-labelling on top of the training-free feature-matching segmenter.

Round 0 = plain kNN against the labelled bank (see explore_knn_seg.py). After each pass over the (UNLABELLED) test
images, the most confident predicted pixels of every class (largest margin between the best and second-best class
score) are added to the bank as pseudo-labels, and the pass is repeated. Test labels are used ONLY to score Dice.
NOT the standard protocol (it sees the unlabelled test images), so it never goes into the results sheet.

usage: python -m scripts.cardiac.experiments.explore_selflabel --backbone pretrain_CAMUS_fovfull_cap512 --pct 1 --seed 42 \
          --overrides pretraining.backbone.params.max_channels=512 pretraining.backbone.params.out_channels_repr=512
"""
import argparse, json, os, time
import torch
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
from scripts.cardiac.experiments.explore_knn_seg import build_bank, classify, norm_feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True); ap.add_argument("--ckpt_name", default="best")
    ap.add_argument("--pct", type=float, required=True); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=5); ap.add_argument("--cap", type=int, default=20000)
    ap.add_argument("--draws", type=int, default=3); ap.add_argument("--temp", type=float, default=30.0)
    ap.add_argument("--rounds", type=int, default=4, help="number of passes; pass 0 = no pseudo-labels")
    ap.add_argument("--per_img", type=int, default=300, help="confident pseudo-labelled pixels added per class per test image")
    ap.add_argument("--bank_max", type=int, default=80000)
    ap.add_argument("--out", default="output/explore_selflabel")
    ap.add_argument("--overrides", nargs="*", default=[])
    a = ap.parse_args()
    cfg = Config(overrides=[f"finetuning.num_patients={a.pct:g}", f"data.random_seed={a.seed}"] + a.overrides).cfg
    seed_everything(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = f"output/lightning_logs/pretraining/cardiac/{a.backbone}/checkpoints/{a.ckpt_name}.ckpt"
    model = Pix2Repv2FinetuningModule.load_from_checkpoint(path, cfg=cfg, strict=False)
    backbone = model.backbone.eval().to(device)
    n_classes = cfg.finetuning.n_classes
    selected = camus.select_nested_patient_ids(cfg)
    ds = CAMUSPatchSupervised(cfg=cfg, is_resampled=True, apply_augmentations=False, apply_elastic_transform=False,
                              selected_patients=selected, split="training")
    t0 = time.time()
    lab_bank = build_bank(backbone, ds, device, a.draws, a.cap, n_classes, a.seed)
    pseudo = [[] for _ in range(n_classes)]
    loader = build_patch_loader(CAMUSSupervisedEval(cfg=cfg, is_resampled=True), batch_size=1, shuffle=False)
    rounds = []
    for r in range(a.rounds):
        bank = [torch.cat([lab_bank[c]] + pseudo[c]) if pseudo[c] else lab_bank[c] for c in range(n_classes)]
        bank = [b[torch.randperm(len(b), device=b.device)[:a.bank_max]] if len(b) > a.bank_max else b for b in bank]
        dice = monai.metrics.DiceMetric(include_background=False, reduction="mean", num_classes=n_classes)
        pcd = monai.metrics.DiceMetric(include_background=False, reduction="mean_batch", num_classes=n_classes)
        new = [[] for _ in range(n_classes)]
        n_ok = n_pl = 0
        with torch.no_grad():
            for i, (imgs, masks, pid, orig_spacing, actual_spacing_out) in enumerate(loader):
                imgs = rearrange(imgs, "1 C W H D -> D C W H").to(device)
                feats = norm_feats(backbone(imgs))
                scores = classify(feats, bank, "knn", a.k, a.temp)  # D,C,W,H
                # evaluation (identical to explore_knn_seg / evaluate_pix2repv2)
                sw, sh, sd = (orig_spacing[j].item() for j in range(3))
                aso = tuple(actual_spacing_out[j].item() for j in range(3))
                m = masks.int().to(device)
                sm = torch.nn.Softmax(dim=0)(rearrange(scores, "D C W H -> C W H D"))
                sm, _ = utils.resample(sm, spacing_in=aso, spacing_out=(sw, sh, sd), mode="bicubic")
                pred = torch.argmax(sm, dim=0, keepdim=True).unsqueeze(0)
                dice(pred, m); pcd(pred, m)
                # pseudo-label collection from the model-resolution prediction (no test labels involved)
                top2 = scores.topk(2, dim=1).values  # D,2,W,H
                margin = (top2[:, 0] - top2[:, 1]).reshape(-1)
                cls = scores.argmax(1).reshape(-1)
                x = rearrange(feats, "D F W H -> (D W H) F")
                for c in range(n_classes):
                    idx = (cls == c).nonzero(as_tuple=True)[0]
                    if len(idx) == 0:
                        continue
                    sel = idx[margin[idx].topk(min(a.per_img, len(idx))).indices]
                    new[c].append(x[sel].half())
                n_ok += 1
        res = {"round": r, "mean_dice": float(dice.aggregate().item()), "per_class": [float(v) for v in pcd.aggregate()],
               "bank_px": [len(b) for b in bank], "n_test": n_ok}
        rounds.append(res)
        logger.info(f"round {r}: mean Dice {res['mean_dice']*100:.1f} per class {[round(v*100,1) for v in res['per_class']]} "
                    f"bank {res['bank_px']} ({time.time()-t0:.0f}s)")
        pseudo = [[torch.cat(new[c])] if new[c] else [] for c in range(n_classes)]  # replace: pseudo-labels of the latest pass only
        # accumulate instead of replacing would reinforce early mistakes; replace keeps them refreshed every round
    out = {"backbone": a.backbone, "pct": a.pct, "seed": a.seed, "n_labelled_images": len(ds), "per_img": a.per_img,
           "k": a.k, "cap": a.cap, "rounds": rounds}
    os.makedirs(a.out, exist_ok=True)
    fn = f"{a.out}/{a.backbone}_{a.pct:g}pct_seed{a.seed}.json"
    json.dump(out, open(fn, "w"), indent=1)
    logger.info(f"saved {fn} ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
