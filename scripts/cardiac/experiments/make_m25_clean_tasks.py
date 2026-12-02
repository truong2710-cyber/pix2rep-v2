"""Appends finetune tasks (1/10/100% labels x seeds 1-3, 224x224) for a clean m25 backbone to output/m25_tasks.txt (idempotent)."""
import sys, os
exp, tag, arch = sys.argv[1], sys.argv[2], sys.argv[3]
bb = f"{exp}_rescaled"
marker = f"output/m25_clean_tasks_{exp}.appended"
if os.path.exists(marker): print("already appended"); sys.exit()
arch = " ".join(t for t in arch.split() if not t.startswith("data.camus.resize_to"))  # finetuning resolution is set below
mb, acc = 8, 2   # capped U-Net: micro-batch 8 x accumulate 2 = effective batch 16 at 224x224
lines = []
for pct in (1, 10, 100):
    for seed in (1, 2, 3):
        name = f"finetune_CAMUS_{pct}pct_finetune_{tag}_m25r224_seed{seed}"
        ov = (f"data.random_seed={seed} data.camus.resize_to=224 {arch} data.camus.patch_size=224 "
              f"data.batch_size_finetuning={mb} finetuning.accumulate_grad_batches={acc}")
        lines.append(f"{name}|{bb}|{pct}|finetuning|{ov}")
with open("output/m25_tasks.txt", "a") as f: f.write("\n".join(lines) + "\n")
open(marker, "w").write("done\n"); print(len(lines), "tasks appended for", exp)
