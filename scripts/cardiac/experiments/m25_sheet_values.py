"""Prints the JSON 2D array for the 'MICCAI25 protocol' tab (A1:L..) from output/m25_results.json."""
import glob
import json
import statistics
d = json.load(open("output/m25_results.json")); S = d["summary"]; R = d["runs"]
pct = lambda x: round(100 * x, 2)
rows = [["MICCAI 2025 protocol rerun on CAMUS (Zhang et al., 'Adapting Vision Foundation Models for Real-time Ultrasound Image Segmentation')"],
        ["Metric: Dice in %, mean over left ventricle and left atrium (myocardium excluded), per-image mean (MONAI DiceMetric over the 400 test images, the same convention as every other tab). Labels = fraction of the 300 training patients."],
        ["NOTES: (1) our split is a seeded random 300/100/100 patient split of the 500 CAMUS patients, NOT the authors' exact split (their lists are not public); test = 100 patients / 400 images. (2) whole image resized to 224x224, 100 epochs finetuning, model selected on validation loss. (3) Our backbones (m25clean_*) were pretrained on the 300 training patients of this split only, so no test-patient image was seen in pretraining; pretraining resolution is given per row in column I (128, or 224 for the fovfull224 backbones). (4) scratch = same U-Net from scratch (calibration). Paper numbers copied from its Table 1. (5) TRAINING RECIPE IS NOT MATCHED: ours = AdamW, backbone lr 1e-4 (from scratch) or 5e-5 (pretrained backbones), output-layer lr 1e-2, 3% linear warmup + cosine decay, 100 epochs, Dice+CE loss, effective batch 16 (micro-batch x gradient accumulation), model selected on validation loss; paper = Adam, warmup + cosine decay, 300 epochs, Dice+CE, learning rate warmed up from 0 to 1e-4, batch size not stated. At 1% labels we make about 1 optimizer step per epoch (about 100 steps in total). So the comparison with the paper is indicative, not exact. Our rows appear when the runs finish."],
        [],
        ["Method", "Backbone / source", "Resolution", "Labels 1%", "Labels 10%", "Labels 100%", "Number of seeds"]]
paper = [("U-Net", 59.49, 80.14, 87.70), ("nnU-Net", 67.02, 89.36, 91.69), ("MedNeXt", 63.30, 84.73, 89.49),
         ("SwinUNETR", 71.77, 84.99, 89.36), ("SAMUS", 75.00, 87.43, 91.11), ("MedSAM2", 9.75, 44.24, 84.76),
         ("Zhang et al. MICCAI 2025 (their method)", 81.96, 90.30, 92.01)]
for n, a, b, c in paper: rows.append([n, "paper, Table 1 (CAMUS)", "224", a, b, c, "not stated"])
def seeds_text(c):  # words, not "3/3/3": Sheets reads that as a date
    return ", ".join(f"{p}%: {c.get(p, 0)}" for p in (1, 10, 100))
# our re-implementation of the paper's method (miccai25_repro/)
REP = sorted((json.load(open(f)) for f in glob.glob("miccai25_repro/results/*.json")),
             key=lambda r: (r["pct"], r["seed"]))
rep = {}
for r in REP:
    rep.setdefault(int(r["pct"]), []).append(r["lvla_per_image"])
def repcell(p):
    x = rep.get(p)
    if not x: return "running"
    return f"{100 * statistics.mean(x):.2f} +- {100 * statistics.pstdev(x):.2f}" if len(x) > 1 else f"{100 * x[0]:.2f}"
rows.append(["Our re-implementation of the paper's method", "SAM2 Hiera-L + adapters + DINOv2 (frozen encoders)", "224",
             repcell(1), repcell(10), repcell(100), seeds_text({p: len(v) for p, v in rep.items()})])
by = {}
for s in S: by.setdefault((s["backbone"], s["res"]), {})[s["pct"]] = s
def cell(s):
    if s is None: return ""
    if s["n_seeds"] < 2: return f"{100 * s['lvla_img']:.2f}"  # no spread from a single run
    return f"{100 * s['lvla_img']:.2f} +- {100 * s['lvla_img_std']:.2f}"
for (bb, res), v in sorted(by.items(), key=lambda kv: (kv[0][0].startswith("scratch"), not kv[0][0].startswith("m25clean"), kv[0][0], -kv[0][1])):
    n = seeds_text({p: v[p]["n_seeds"] for p in v})
    kind = ("OURS, linear probe (frozen backbone pretrained on the 300 m25 training patients only)" if bb.endswith("(linear probe)")
            else "OURS (pretrained on the 300 m25 training patients only)" if bb.startswith("m25clean") else "OURS (scratch, no pretraining)")
    rows.append([kind, bb, str(res), cell(v.get(1)), cell(v.get(10)), cell(v.get(100)), n])
rows += [[], ["Run", "Backbone", "Resolution", "Labels (%)", "Seed", "LV", "MYO", "LA", "LV/LA mean", "3-class mean (LV, MYO, LA)", "Test images"]]
for r in sorted(R, key=lambda r: (r["backbone"], r["res"], r["pct"], r["seed"])):
    rows.append([r["name"], r["backbone"], r["res"], r["pct"], r["seed"], pct(r["lv_img"]), pct(r["myo_img"]), pct(r["la_img"]),
                 pct(r["lvla_img"]), pct(r["three_img"]), r["n_images"]])
for r in REP:
    rows.append([f"adpseg_{int(r['pct'])}pct_seed{r['seed']}", "paper method, re-implemented", 224, int(r["pct"]), r["seed"], pct(r["lv"]), "", pct(r["la"]),
                 pct(r["lvla_per_image"]), "", 400])
rows[2][0] += (" (6) 'Our re-implementation' = the paper's architecture written from the paper text only, trained with Adam, 300 epochs, "
               "warmup to 1e-4 + cosine, Dice+CE; batch size 8 and augmentation strengths are our assumptions (miccai25_repro/README_repro.md); "
               "same split and patient subsets as our rows. +- = std over seeds.")
# parameter counts (millions), computed on 2026-12-02 from the built models
head = next(i for i, r in enumerate(rows) if r and r[0] == "Method")
rows[head].append("Parameters in millions (our count)")
for r in rows[head + 1:]:
    if not r: break
    r.append("248.15 total, 13.39 trainable" if r[0].startswith("Our re-implementation")
             else "36.24 total, only the output layer trainable" if r[0].startswith("OURS, linear probe")
             else "36.24 total, all trainable" if r[0].startswith("OURS") else "")
# pretraining resolution and number of classes trained on (columns I, J)
rows[head] += ["Pretraining resolution", "Classes in training (incl. background)"]
for r in rows[head + 1:]:
    if not r: break
    if r[0].startswith("Our re-implementation"):
        r += ["none on CAMUS (public SAM2 and DINOv2 weights)", "3 (background, LV, LA)"]
    elif r[0].startswith("OURS"):
        res = "none (from scratch)" if r[1].startswith("scratch") else "224" if "fovfull224" in r[1] else "128"
        r += [res, "4 (background, LV, MYO, LA)"]
    else:  # paper rows: H (parameters) is empty
        r += ["not stated", "not stated"]
# runs trained without myocardium labels (3 classes); per-image values are [LV, LA]
NM = [("ours_fovfull", "OURS, trained without myocardium", "m25clean_fovfull_cap512rescaled", "128"),
      ("ours_resize128", "OURS, trained without myocardium", "m25clean_resize128cap512rescaled", "128"),
      ("ours_resize128mask", "OURS, trained without myocardium", "m25clean_resize128cap512maskrescaled", "128"),
      ("ours_fovfullmask", "OURS, trained without myocardium", "m25clean_fovfull_cap512maskrescaled", "128"),
      ("ours_fovfull224", "OURS, trained without myocardium", "m25clean_fovfull224_cap512rescaled", "224"),
      ("scratch", "OURS (scratch), trained without myocardium", "scratch (no pretraining)", "none (from scratch)"),
      ("ours_resize128_r128", "OURS, trained without myocardium", "m25clean_resize128cap512rescaled", "128", "128"),
      ("ours_resize128mask_r128", "OURS, trained without myocardium", "m25clean_resize128cap512maskrescaled", "128", "128"),
      ("scratch_r128", "OURS (scratch), trained without myocardium", "scratch (no pretraining)", "none (from scratch)", "128")]
nm_summary, nm_runs = [], []
for key, kind, bb, pre, *fr in NM:
    fres = int(fr[0]) if fr else 224
    cells, n = {}, {}
    for p in (1, 10, 100):
        vals = []
        for s in (1, 2, 3):
            fs = glob.glob(f"output/evaluation_results/pix2repv2_test/metrics_nomyo_CAMUS_{p}pct_{key}_seed{s}.json")
            if not fs: continue
            d = json.load(open(fs[0]))
            per = [[float(x) for x in (v[0] if isinstance(v[0], list) else v)] for v in d["per_patient_dice_scores"].values()]
            lv, la = (statistics.mean(r[i] for r in per) for i in (0, 1))
            vals.append((lv + la) / 2)
            nm_runs.append([f"nomyo_CAMUS_{p}pct_{key}_seed{s}", bb + " (no myocardium)", fres, p, s, pct(lv), "", pct(la), pct((lv + la) / 2), "", int(d["n_slices"])])
        n[p] = len(vals)
        cells[p] = "running" if not vals else f"{100 * vals[0]:.2f}" if len(vals) == 1 else f"{100 * statistics.mean(vals):.2f} +- {100 * statistics.pstdev(vals):.2f}"
    nm_summary.append([kind, bb, str(fres), cells[1], cells[10], cells[100], seeds_text(n), "36.24 total, all trainable", pre, "3 (background, LV, LA)"])
end = next(i for i in range(head, len(rows)) if not rows[i])
rows[end:end] = nm_summary
rows += nm_runs
print(json.dumps(rows))
