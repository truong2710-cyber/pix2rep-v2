"""Collect all CAMUS test results into one table (settings + Dice) for the results spreadsheet.
Writes output/results_table.csv and output/results_table.json (list of rows, header first)."""
import csv, glob, json, os, re, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
os.chdir(ROOT)
EVAL = "output/evaluation_results/pix2repv2_test"
META = "output/camus_checkpoints_meta"
EXTRA = json.load(open("output/exp_settings.json")) if os.path.exists("output/exp_settings.json") else {}

HEADER = ["Experiment", "Strategy", "Labels (%)", "Pretrained backbone", "Pretraining change vs baseline",
          "Weight rescaling at finetune", "Views (train and test)", "Backbone lr", "Out-conv lr",
          "Test images", "Mean Dice", "LV", "MYO", "LA", "Dice 2CH", "Dice 4CH", "Notes", "Evaluated"]

def load_all():
    res = {}
    for f in glob.glob(f"{META}/*/*/*/test_metrics.json") + glob.glob(f"{META}/*/*/test_metrics.json"):
        pass
    man = list(csv.DictReader(open(f"{META}/manifest.csv")))
    for r in man:
        if r["stage"] != "finetune" or not r["test_mean_dice"]:
            continue
        p = f"{META}/{r['repo_folder']}/test_metrics.json"
        if os.path.exists(p):
            res[r["local_name"]] = json.load(open(p))
    for f in glob.glob(f"{EVAL}/metrics_*.json"):
        res[os.path.basename(f)[8:-5]] = json.load(open(f))
    return res

NAME = re.compile(r"^finetune_CAMUS_(\d+)pct_(finetune|linprobe|scratch)(?:_(.*?))?(?:_(2CH|4CH))?$")
STRAT = {"finetune": "full finetune", "linprobe": "linear probe (frozen backbone)", "scratch": "from scratch (no pretraining)"}

def parse(name):
    m = NAME.match(name)
    pct, strat, bb, view = m.groups()
    pipe = re.search(r"_(stdpipe|rzpipe)", bb or "")
    bb = re.sub(r"_(stdpipe|rzpipe)", "", bb) if bb else bb
    seed = re.search(r"_seed(\d+)", bb or "")
    bb = re.sub(r"_seed\d+", "", bb) if bb else bb
    rescaled = bb is not None and bb.endswith("rescaled")
    base = (bb or "").replace("rescaled", "")
    if re.match(r"ep27_lr", base):
        base = "ep27"
    change = {"ep27": "none (baseline, epoch 27 checkpoint)", "": "",
              "resize128": "images resized to 128x128 (no crop), all stages; FINAL checkpoint (epoch 82, val loss 1.77; early stopped at epoch 102)",
              "cap512": "U-Net channels capped at 512, repr dim 512",
              "fovsmall_cap512": "U-Net channels capped at 512, repr dim 512; pretraining patches 20-40% of the shorter image side (small field of view); FINAL checkpoint (epoch 15, val loss 28.3; early stopped at epoch 35)",
              "fovfull_cap512": "U-Net channels capped at 512, repr dim 512; pretraining patches 90-100% of the shorter image side (almost the whole image); FINAL checkpoint (epoch 76, val loss 4.46; early stopped at epoch 96)",
              "resize128cap512": "both changes: images resized to 128x128 (no crop) and U-Net channels capped at 512, repr dim 512; FINAL checkpoint (epoch 70, val loss 2.10; early stopped at epoch 90)",
              "resize128cap512early": "both changes: images resized to 128x128 (no crop) and U-Net channels capped at 512, repr dim 512; EARLY checkpoint (epoch 26, val loss 3.45), pretraining not finished",
              "resize128early": "images resized to 128x128 (no crop), all stages; EARLY checkpoint (epoch 26, val loss 2.99), pretraining not finished"}.get(base, base)
    if strat == "scratch":
        change, rescaled = "", False
    bblr = {"finetune": 5e-5, "linprobe": "frozen", "scratch": 1e-4}[strat]
    outlr = 7.6e-3 if strat == "linprobe" else 1e-2
    return dict(pct=int(pct), strat=STRAT[strat], bb=("none" if strat == "scratch" else {"ep27": "baseline (epoch 27)"}.get(base, f"pretrain_CAMUS_{base}")),
                change=change, rescaled="yes (per-layer, function preserved)" if rescaled else "no",
                views=view or "2CH + 4CH", bblr=bblr, outlr=outlr, seed=seed.group(1) if seed else None, pipe=pipe.group(1) if pipe else None)

def view_dice(d, v):
    xs = [np.mean(x) for k, x in d["per_patient_dice_scores"].items() if f"_{v}_" in k]
    return round(float(np.mean(xs)), 4) if xs else ""

def main():
    res = load_all()
    rows = []
    for name, d in res.items():
        if not NAME.match(name) or "_m25" in name:  # m25 = other protocol/test set, see collect_m25.py
            continue
        s = parse(name); ex = dict(EXTRA.get(name, {}))
        if s["views"] != "2CH + 4CH" and "notes" not in ex:
            mixed = res.get(name[: -len(s["views"]) - 1])
            bbtxt = "rescaled" if s["rescaled"] != "no" else "not rescaled"
            ex["notes"] = (f"Backbone pretrained on both views, {bbtxt}; finetuned and tested on {s['views']} only "
                           f"(100 test images)." + (f" Mixed-view model on the same {s['views']} images: {view_dice(mixed, s['views'])}" if mixed else ""))
        pc = d["per_class_global_dice"]
        rows.append([name, s["strat"], s["pct"], s["bb"], ex.get("pretrain_change", s["change"]),
                     s["rescaled"], s["views"], ex.get("bblr", s["bblr"]), s["outlr"], d["n_slices"],
                     round(d["mean_global_dice"], 4), pc["label_1"], pc["label_2"], pc["label_3"],
                     view_dice(d, "2CH"), view_dice(d, "4CH"), ex.get("notes", "") or (({"stdpipe": "PIPELINE TEST: finetuned and evaluated with the STANDARD pipeline (0.6 mm, 128-pixel crops, full-image eval) although this backbone was pretrained on full images resized to 128x128", "rzpipe": "PIPELINE TEST: finetuned and evaluated on full images resized to 128x128 although this backbone was pretrained with the standard random-patch pipeline"}.get(s["pipe"], "") + " ").strip() if s["pipe"] else "") or (f"seed {s['seed']}: different patient subset and random init than the default seed 42" if s["seed"] else ""), d["date"][:16]])
    order = {"full finetune": 0, "linear probe (frozen backbone)": 1, "from scratch (no pretraining)": 2}
    rows.sort(key=lambda r: (r[17], r[0]))  # chronological: new results are appended at the end of the sheet
    out = [HEADER] + rows
    json.dump(out, open("output/results_table.json", "w"))
    with open("output/results_table.csv", "w", newline="") as f:
        csv.writer(f).writerows(out)
    print(len(rows), "rows")

main()
