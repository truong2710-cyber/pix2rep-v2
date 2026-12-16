"""EXPLORATORY (self-training, round 1): write the 1% teacher's pseudo-labels for its N most confident UNLABELLED
training images (ranking = maxprob from explore_pseudo_check.py), predicted exactly like evaluate_pix2repv2.py,
saved as uint8 NIfTI with the header/affine/shape of the original label file. The real labels are never read.
Writes OUT/<pid>/<id>_pseudo_gt.nii and OUT/list.json = [[image_path, pseudo_label_path], ...] for the dataset
option data.camus.train_pseudo_list.

usage: python -m scripts.cardiac.experiments.explore_pseudo_write --exp finetune_CAMUS_1pct_finetune_fovfull_cap512maskrescaled --n 128 --out output/pseudo/r1_seed42
"""
import argparse, json, os

import nibabel as nib
import numpy as np
import torch

from pix2repv2.data.camus import CAMUSSupervisedEval
from pix2repv2.finetuning_module import Pix2Repv2FinetuningModule
from pix2repv2.utils.utils import Config
from scripts.cardiac.experiments.explore_pseudo_check import CAP, probs_native


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True); ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seed = int(a.exp.rsplit("_seed", 1)[1]) if "_seed" in a.exp else 42
    cfg = Config(overrides=CAP + [f"data.random_seed={seed}"]).cfg
    rows = json.load(open(f"output/pseudo_check/{a.exp}.json"))
    keep = [r["id"] for r in sorted(rows, key=lambda r: -r["maxprob"])[:a.n]]
    pids = sorted({k.split("_")[0] for k in keep})
    model = Pix2Repv2FinetuningModule.load_from_checkpoint(f"output/ttt/ckpts/{a.exp}.ckpt", cfg=cfg, strict=True, map_location="cpu").eval().cuda()
    D = os.path.join(os.environ["CAMUS_DATASET_FOLDER"], "database_nifti")
    ds = CAMUSSupervisedEval(cfg=cfg, split="training", selected_patients=pids)
    lst = []
    with torch.no_grad():
        for imgs, _masks, pid, orig, aso in torch.utils.data.DataLoader(ds, batch_size=1):
            item = "".join(pid)
            if item not in keep:
                continue
            p = item.split("_")[0]
            pred = probs_native(model, imgs.cuda(), aso, orig).argmax(0).cpu().numpy().astype(np.uint8)  # (W, H, 1)
            ref = nib.load(f"{D}/{p}/{item}_gt.nii")  # header/affine/shape template only (its data is NOT read)
            pred = pred.reshape(ref.shape)
            hdr = ref.header.copy(); hdr.set_data_dtype(np.uint8)
            os.makedirs(f"{a.out}/{p}", exist_ok=True)
            gp = os.path.abspath(f"{a.out}/{p}/{item}_pseudo_gt.nii")
            nib.save(nib.Nifti1Image(pred, ref.affine, hdr), gp)
            lst.append([os.path.abspath(f"{D}/{p}/{item}.nii"), gp])
    assert len(lst) == a.n, (len(lst), a.n)
    json.dump(lst, open(f"{a.out}/list.json", "w"), indent=0)
    print(f"{a.exp}: wrote {len(lst)} pseudo-labels from {len(pids)} patients -> {a.out}/list.json", flush=True)


if __name__ == "__main__":
    main()
