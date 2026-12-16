"""EXPLORATORY: summary of explore_knn_post.py runs (mean over seeds, test Dice per label fraction).
For each family (smoothing, priors, combos) the setting is chosen on the validation split, averaged over all
fractions and seeds, then reported on the test split. usage: python scripts/cardiac/experiments/knn_post_table.py [dir]"""
import glob, json, sys, collections
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else "output/explore_knn_post"
runs = [json.load(open(f)) for f in sorted(glob.glob(f"{D}/*.json"))]
runs = [r for r in runs if "ssm0.25" in r.get("testing", {})]
P = sorted({r["pct"] for r in runs})
names = [k for k in runs[0]["testing"] if k != "n"]
val = collections.defaultdict(list); test = collections.defaultdict(lambda: collections.defaultdict(list))
for r in runs:
    for k in names:
        val[k].append(r["validation"][k]["mean_dice"] * 100)
        test[k][r["pct"]].append(r["testing"][k]["mean_dice"] * 100)
fam = {"Smoothing": [k for k in names if k.startswith("g") and not k.startswith("gf") and "+" not in k],
       "Edge-aware smoothing (guided filter)": [k for k in names if k.startswith("gf")],
       "Feature smoothing before kNN": [k for k in names if k.startswith("fs")],
       "Shape-model prior": [k for k in names if k.startswith("ssm")],
       "Smoothing + shape-model prior": [k for k in names if k.startswith("g4+ssm")],
       "Connected component": ["lcc"],
       "Class-frequency prior": [k for k in names if k.startswith("freq") and "+" not in k],
       "Atlas prior": [k for k in names if k.startswith("atlas") and "+" not in k],
       "Atlas prior per view": [k for k in names if k.startswith("view") and "+" not in k],
       "EM class proportions": ["em"],
       "Heart-box atlas (two-pass)": [k for k in names if (k.startswith("fgatlas") or k.startswith("fgview")) and "+" not in k],
       "Smoothing + prior": [k for k in names if "+" in k]}
print(f"{len(runs)} runs, fractions {P}; seeds per fraction {[len(test['base'][p]) for p in P]}")
print(f"{'variant':34s} {'val':>6s} " + " ".join(f"{p:>6g}%" for p in P) + "   gain vs base (test)")
base = {p: np.mean(test["base"][p]) for p in P}
print(f"{'base (raw kNN)':34s} {np.mean(val['base']):6.2f} " + " ".join(f"{base[p]:7.2f}" for p in P))
for f, ks in fam.items():
    if not ks:
        continue
    best = max(ks, key=lambda k: np.mean(val[k]))
    t = [np.mean(test[best][p]) for p in P]
    print(f"{f + ' [' + best + ']':34s} {np.mean(val[best]):6.2f} " + " ".join(f"{x:7.2f}" for x in t) + "   " +
          " ".join(f"{x - base[p]:+.2f}" for x, p in zip(t, P)))
print("\nall variants, validation mean:")
for k in sorted(names, key=lambda k: -np.mean(val[k])):
    print(f"  {k:22s} val {np.mean(val[k]):6.2f}  test " + " ".join(f"{np.mean(test[k][p]):6.2f}" for p in P))
