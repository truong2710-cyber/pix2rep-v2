"""Which rows of 'Finetune results' should have a bold Mean Dice: per (strategy, label %), the best SETTING, where a
setting = same experiment name without the _seed<N> suffix (so all seeds of one backbone/pipeline choice).
Ranking = mean Mean-Dice over the seeds of the setting. Settings with >=3 seeds are compared first; settings with fewer seeds
only compete if no setting with >=3 seeds exists for that (strategy, label %). Single-view runs and EARLY checkpoints are skipped.
Prints JSON: {"rows":[sheet row numbers to bold], "anchors": {row: name}, "winners": [...]}"""
import json, re, collections
rows = json.load(open("output/results_table.json"))[1:]
groups = collections.defaultdict(list)
for i, r in enumerate(rows):
    name, strat, pct, mean, views, change = r[0], r[1], r[2], r[10], r[6], r[4]
    if views != "2CH + 4CH" or "EARLY" in change: continue
    base = re.sub(r"_seed\d+$", "", name)
    groups[(strat, pct, base)].append((i + 2, mean))   # sheet row = index + 2 (header in row 1)
best = {}
for (strat, pct, base), v in groups.items():
    best.setdefault((strat, pct), []).append((len(v) >= 3, sum(m for _, m in v) / len(v), base, [r for r, _ in v], len(v)))
out_rows, winners = [], []
for (strat, pct), cands in sorted(best.items()):
    pool = [c for c in cands if c[0]] or cands
    w = max(pool, key=lambda c: c[1])
    out_rows += w[3]; winners.append(f"{strat} | {pct}% | {w[2].replace('finetune_CAMUS_'+str(pct)+'pct_','')} | mean {w[1]*100:.2f} | n={w[4]}")
anch = {r: rows[r - 2][0] for r in (2, 100, 200, 300, len(rows) + 1)}
print(json.dumps({"rows": sorted(out_rows), "anchors": anch, "winners": winners}))
