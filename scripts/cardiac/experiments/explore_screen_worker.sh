#!/usr/bin/env bash
# EXPLORATORY: usage explore_screen_worker.sh GPU  -- waits until no fine-tune worker / pretraining waiter uses this GPU,
# then runs output/screen_tasks.txt (teacher|seed|flags), then releases the held LR tasks and becomes a fine-tune worker.
cd "$(dirname "$0")/../../.."
G=$1
export PYTHONPATH=$PWD:$PWD/.venv/lib/python3.12/site-packages:/home/infres/qvu-26/.local/lib/python3.12/site-packages:$PWD/.pylib_tf:$PWD/.pylib_dl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 CAMUS_DATASET_FOLDER=$PWD/data/CAMUS_processed WANDB_MODE=disabled
busy() { pgrep -u "$USER" -f "[e]xplore_worker.sh $G\$" >/dev/null || pgrep -u "$USER" -f "[e]xplore_after_pretrain.sh $G " >/dev/null; }
idle() { [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 1500 ]; }
while busy || ! idle; do sleep 45; done
while true; do
  n=0; claimed=""
  while IFS= read -r line; do
    n=$((n+1)); [ -z "$line" ] && continue
    if mkdir "output/locks/screen/task_$n" 2>/dev/null; then claimed="$line"; break; fi
  done < output/screen_tasks.txt
  [ -z "$claimed" ] && break
  IFS='|' read -r T S X <<< "$claimed"
  echo "[$(date)] gpu $G screen $T seed $S $X"
  CUDA_VISIBLE_DEVICES=$G .venv/bin/python -m scripts.cardiac.experiments.explore_screen --teacher $T --seed $S $X \
    > output/logs/explore_screenfull_${T}_seed$S.log 2>&1 || echo "[$(date)] FAILED $T seed $S $X"
done
# (held-lock release removed: with several screening workers it re-released claimed tasks and caused duplicate runs)
unset PYTHONPATH HF_HUB_OFFLINE WANDB_MODE
exec scripts/cardiac/experiments/explore_worker.sh $G
