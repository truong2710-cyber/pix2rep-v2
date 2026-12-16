#!/usr/bin/env bash
# usage: run_queue.sh GPU   -- claims "PCT SEED" tasks from miccai25_repro/tasks.txt (atomic mkdir locks) and trains them one by one
# on GPU, only when the GPU is free (<1500 MiB used).
cd /home/infres/qvu-26/workspace/pix2rep-v2
G=$1; mkdir -p miccai25_repro/locks miccai25_repro/logs
source .venv/bin/activate
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G 2>/dev/null | tr -d ' ')
  if [ -n "$used" ] && [ "$used" -lt 1500 ]; then
    n=0; claimed=""
    while IFS= read -r line; do
      n=$((n+1)); [ -z "$line" ] && continue
      if mkdir "miccai25_repro/locks/task_$n" 2>/dev/null; then claimed="$line"; break; fi
    done < miccai25_repro/tasks.txt
    [ -z "$claimed" ] && { echo "[$(date)] no tasks left (gpu $G)"; exit 0; }
    set -- $claimed
    echo "[$(date)] gpu $G start pct=$1 seed=$2"
    CUDA_VISIBLE_DEVICES=$G python miccai25_repro/train.py --pct $1 --seed $2 >> miccai25_repro/logs/adpseg_${1}pct_seed${2}.log 2>&1
    echo "[$(date)] exit=$?"
  else
    sleep 60
  fi
done
