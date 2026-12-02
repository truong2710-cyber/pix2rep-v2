"""Prints the JSON 2D array for the 'MICCAI25 protocol' tab (A1:L..) from output/m25_results.json."""
import json
d = json.load(open("output/m25_results.json")); S = d["summary"]; R = d["runs"]
pct = lambda x: round(100 * x, 1)
rows = [["MICCAI 2025 protocol rerun on CAMUS (Zhang et al., 'Adapting Vision Foundation Models for Real-time Ultrasound Image Segmentation')"],
        ["Metric: Dice in %, mean over left ventricle and left atrium (myocardium excluded), per-image mean (MONAI DiceMetric over the 400 test images, the same convention as every other tab). Labels = fraction of the 300 training patients."],
        ["NOTES: (1) our split is a seeded random 300/100/100 patient split of the 500 CAMUS patients, NOT the authors' exact split (their lists are not public); test = 100 patients / 400 images. (2) whole image resized to 224x224, 100 epochs finetuning, model selected on validation loss. (3) Our backbones (m25clean_*) were pretrained on the 300 training patients of this split only, so no test-patient image was seen in pretraining; they were pretrained at 128x128. (4) scratch = same U-Net from scratch (calibration). Paper numbers copied from its Table 1. (5) TRAINING RECIPE IS NOT MATCHED: ours = AdamW, backbone lr 1e-4 (from scratch) or 5e-5 (pretrained backbones), output-layer lr 1e-2, 3% linear warmup + cosine decay, 100 epochs, Dice+CE loss, effective batch 16 (micro-batch x gradient accumulation), model selected on validation loss; paper = Adam, warmup + cosine decay, 300 epochs, Dice+CE, learning rate and batch size not stated. At 1% labels we make about 1 optimizer step per epoch (about 100 steps in total). So the comparison with the paper is indicative, not exact. Our rows appear when the runs finish."],
        [],
        ["Method", "Backbone / source", "Resolution", "Labels 1%", "Labels 10%", "Labels 100%", "Seeds (n)"]]
paper = [("U-Net", 59.49, 80.14, 87.70), ("nnU-Net", 67.02, 89.36, 91.69), ("MedNeXt", 63.30, 84.73, 89.49),
         ("SwinUNETR", 71.77, 84.99, 89.36), ("SAMUS", 75.00, 87.43, 91.11), ("MedSAM2", 9.75, 44.24, 84.76),
         ("Zhang et al. MICCAI 2025 (their method)", 81.96, 90.30, 92.01)]
for n, a, b, c in paper: rows.append([n, "paper, Table 1 (CAMUS)", "224", a, b, c, "not stated"])
by = {}
for s in S: by.setdefault((s["backbone"], s["res"]), {})[s["pct"]] = s
def cell(s): return "" if s is None else f"{pct(s['lvla_img'])} +- {pct(s['lvla_img_std'])}"
for (bb, res), v in sorted(by.items(), key=lambda kv: (kv[0][0].startswith("scratch"), not kv[0][0].startswith("m25clean"), kv[0][0], -kv[0][1])):
    n = "/".join(str(v[p]["n_seeds"]) if p in v else "-" for p in (1, 10, 100))
    kind = "OURS (pretrained on the 300 m25 training patients only)" if bb.startswith("m25clean") else "OURS (scratch, no pretraining)"
    rows.append([kind, bb, str(res), cell(v.get(1)), cell(v.get(10)), cell(v.get(100)), n])
rows += [[], ["Run", "Backbone", "Resolution", "Labels (%)", "Seed", "LV", "MYO", "LA", "LV/LA mean", "3-class mean (LV, MYO, LA)", "Test images"]]
for r in sorted(R, key=lambda r: (r["backbone"], r["res"], r["pct"], r["seed"])):
    rows.append([r["name"], r["backbone"], r["res"], r["pct"], r["seed"], pct(r["lv_img"]), pct(r["myo_img"]), pct(r["la_img"]),
                 pct(r["lvla_img"]), pct(r["three_img"]), r["n_images"]])
print(json.dumps(rows))
