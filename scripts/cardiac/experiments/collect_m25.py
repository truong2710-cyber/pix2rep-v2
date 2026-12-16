"""Collects the MICCAI-2025-protocol reruns (names containing '_m25r<res>_seed<n>') into
output/m25_results.json: per-run rows + mean/std over seeds.
Protocol (Zhang et al., MICCAI 2025): CAMUS 300/100/100 patients split ('m25', seeded random, the authors'
lists are not public), whole image resized to 224x224, Dice averaged over LV and LA (myocardium excluded).
Two Dice flavours are reported: per-image mean (average of the per-image Dice, the usual convention) and
global (pooled over the test set, our usual number)."""
import glob, json, os, re
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
EVAL = f"{ROOT}/output/evaluation_results/pix2repv2_test"
NAME = re.compile(r"^metrics_finetune_CAMUS_(\d+)pct_(finetune|scratch|linprobe)_(.*?)_?m25r(\d+)_seed(\d+)\.json$")
def run_row(f):
    m = NAME.match(os.path.basename(f))
    if not m: return None
    pct, strat, tag, res, seed = m.groups()
    d = json.load(open(f))
    g = d["per_class_global_dice"]; lv, my, la = g["label_1"], g["label_2"], g["label_3"]
    per = np.array([np.array(v).reshape(-1)[:3] for v in d["per_patient_dice_scores"].values()])  # (images, 3)
    pi = per.mean(0)
    return dict(name=os.path.basename(f)[8:-5], backbone=("scratch (no pretraining)" if strat == "scratch" else tag + " (linear probe)" if strat == "linprobe" else tag), res=int(res),
                pct=int(pct), seed=int(seed), n_images=int(d["n_slices"]),
                lv_img=pi[0], myo_img=pi[1], la_img=pi[2], lvla_img=(pi[0] + pi[2]) / 2, three_img=pi.mean(),
                lv_glob=lv, myo_glob=my, la_glob=la, lvla_glob=(lv + la) / 2, three_glob=d["mean_global_dice"])
rows = [r for r in (run_row(f) for f in sorted(glob.glob(f"{EVAL}/metrics_*_m25r*_seed*.json"))) if r]
# Only valid rows: backbones pretrained on the m25 training patients only ('m25clean*') and scratch.
# Backbones pretrained on the official training frames saw 75 of the 100 test patients unlabeled -> excluded
# (set M25_INCLUDE_OVERLAP=1 to include them, e.g. for debugging).
if not os.environ.get("M25_INCLUDE_OVERLAP"):
    rows = [r for r in rows if r["backbone"].startswith("m25clean") or r["backbone"].startswith("scratch")]
agg = {}
for r in rows: agg.setdefault((r["backbone"], r["res"], r["pct"]), []).append(r)
summary = []
for (bb, res, pct), rs in sorted(agg.items(), key=lambda kv: (kv[0][1] != 224, kv[0][0], kv[0][2])):
    s = {"backbone": bb, "res": res, "pct": pct, "n_seeds": len(rs)}
    for k in ("lvla_img", "lvla_glob", "three_img", "three_glob", "lv_img", "la_img", "myo_img"):
        v = np.array([x[k] for x in rs]); s[k] = float(v.mean()); s[k + "_std"] = float(v.std())
    summary.append(s)
json.dump({"runs": rows, "summary": summary}, open(f"{ROOT}/output/m25_results.json", "w"), indent=1, default=float)
print(len(rows), "runs;", len(summary), "settings")
for s in summary:
    print(f"{s['backbone'][:28]:28s} r{s['res']:<3d} {s['pct']:>3d}%  LV/LA per-image {100*s['lvla_img']:.1f}+-{100*s['lvla_img_std']:.1f}  global {100*s['lvla_glob']:.1f}  n={s['n_seeds']}")
