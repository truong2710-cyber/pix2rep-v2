"""EXPLORATORY: table of the kNN in-context sweep (output/explore_knn*), mean over available seeds (n in brackets)."""
import json, glob, collections
dirs = {"patch": ("output/explore_knn", "output/explore_knn_mask"), "patch+incone": ("output/explore_knn_incone",),
        "near-whole": ("output/explore_knn_nw",), "near-whole+incone": ("output/explore_knn_nw_incone",)}
R = collections.defaultdict(list)
for strat, ds in dirs.items():
    for d in ds:
        for f in glob.glob(f"{d}/pretrain_CAMUS_fovfull_cap512*_*pct_seed*.json"):
            j = json.load(open(f)); n = f.split("/")[-1]
            bb = "masked" if "cap512mask_" in n else "unmasked"
            pct = int(n.split("_")[-2].replace("pct", ""))
            R[(bb, strat, pct)].append(j["knn"]["mean_dice"] * 100)
for bb in ("unmasked", "masked"):
    print(f"\n{bb:9s} " + "".join(f"{p:>12d}%" for p in (1, 5, 10, 25, 100)))
    for s in dirs:
        print(f"  {s:18s}" + "".join(f"{(sum(v)/len(v)):9.1f} ({len(v)})" if (v := R[(bb, s, p)]) else f"{'-':>13s}" for p in (1, 5, 10, 25, 100)))
