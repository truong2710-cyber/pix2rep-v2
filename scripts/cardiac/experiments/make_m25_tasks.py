"""Task list for the MICCAI-2025-protocol reruns (300/100/100 patient split 'm25', LV+LA mean Dice).
One line per run: EXP|BACKBONE|PCT|STRATEGY|overrides...   (consumed by m25_worker.sh)"""
CAP = "pretraining.backbone.params.max_channels=512 pretraining.backbone.params.out_channels_repr=512"
BBS = {  # tag: (backbone ckpt name, arch overrides, micro-batch at 224, grad-accum at 224)
    "fovfull_cap512rescaled": ("pretrain_CAMUS_fovfull_cap512_rescaled", CAP, 8, 2),
    "resize128rescaled": ("pretrain_CAMUS_resize128_rescaled", "", 4, 4),
}
lines = []
def add(res, tag, bb, arch, mb, acc, pct, strat, seed):
    name = f"finetune_CAMUS_{pct}pct_{'scratch' if strat=='scratch' else 'finetune'}_{tag}_m25r{res}_seed{seed}"
    if strat == "scratch": name = f"finetune_CAMUS_{pct}pct_scratch_m25r{res}_seed{seed}"
    ov = f"data.random_seed={seed} data.camus.resize_to={res} {arch}"
    if res == 224:
        ov += f" data.camus.patch_size=224 data.batch_size_finetuning={mb} finetuning.accumulate_grad_batches={acc}"
    lines.append((pct, res, f"{name}|{bb}|{pct}|{strat}|{ov.strip()}"))
for pct in (1, 10, 100):
    for res in (224, 128):
        for tag, (bb, arch, mb, acc) in BBS.items():
            for seed in (1, 2, 3):
                add(res, tag, bb, arch, mb, acc, pct, "finetuning", seed)
    for seed in (1, 2, 3):
        add(224, "scratch", "pretrain_CAMUS", "", 4, 4, pct, "scratch", seed)
lines.sort(key=lambda t: (t[0] == 100, t[0], t[1] != 224))  # cheap label fractions first
open("output/m25_tasks.txt", "w").write("\n".join(l for _, _, l in lines) + "\n")
print(len(lines), "tasks")
