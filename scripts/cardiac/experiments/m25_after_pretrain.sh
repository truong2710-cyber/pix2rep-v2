#!/usr/bin/env bash
# usage: m25_after_pretrain.sh EXP TAG ARCH_OVERRIDES...
# Waits for the clean (m25-split) pretraining EXP to early-stop by itself, rescales its best checkpoint
# (EXP_rescaled), then appends the finetune tasks (3 label fractions x 3 seeds at 224x224) for it to
# output/m25_tasks.txt, where the m25 workers pick them up. If the pretraining process disappears
# WITHOUT having early-stopped (e.g. allocation ended), writes output/m25_<EXP>.NEEDS_RESUME and exits.
cd /home/infres/qvu-26/workspace/pix2rep-v2
EXP=$1; TAG=$2; shift 2; ARCH="$*"
. .venv/bin/activate
LOG=output/logs/$EXP.log
status() { python3 - "$LOG" <<'P'
import re,sys
t=open(sys.argv[1],errors='ignore').read()
v={}
for e,x in re.findall(r'Epoch (\d+):.*?val_loss=([0-9.]+)',t): v[int(e)]=float(x)
if not v: print("none"); sys.exit()
b=min(v.items(), key=lambda kv: kv[1]); last=max(v)
print("done" if (last-b[0]>=20 or last>=199) else "running", last, b[0], b[1])
P
}
while true; do
  if ps -eo args | grep "[s]cripts.cardiac.pretrain_pix2repv2" | grep -q -- "--exp_name $EXP "; then sleep 300; continue; fi
  # process gone: grace period for the final checkpoint refresh, then decide
  sleep 120
  st=$(status); echo "[$(date)] $EXP process gone, status: $st"
  case "$st" in done*) break;; *) echo "$st" > output/m25_$EXP.NEEDS_RESUME; exit 1;; esac
done
export CAMUS_SPLIT_VARIANT=m25
CAMUS_DATASET_FOLDER=$PWD/data/CAMUS_processed CUDA_VISIBLE_DEVICES= python -m scripts.cardiac.experiments.rescale_backbone \
  --src $EXP --dst ${EXP}_rescaled --overrides $ARCH > output/logs/rescale_$EXP.log 2>&1
ls output/lightning_logs/pretraining/cardiac/${EXP}_rescaled/checkpoints/best.ckpt >/dev/null || { echo "rescale failed"; exit 1; }
python3 scripts/cardiac/experiments/make_m25_clean_tasks.py "$EXP" "$TAG" "$ARCH"
echo "[$(date)] $EXP: rescaled and finetune tasks appended"
