#!/usr/bin/env bash
# usage: fflp_worker.sh GPU -- full-frame linear probes (explore_screen.py --fullframe --teacher dino3) from output/fflp_tasks.txt
# (locks output/locks/fflp). Waits until its GPU is free (<1500 MiB) before each claim; exits when the queue is empty.
cd /home/infres/qvu-26/workspace/pix2rep-v2
G=$1; unset CAMUS_SPLIT_VARIANT
export PYTHONPATH=$PWD:$PWD/.venv/lib/python3.12/site-packages:/home/infres/qvu-26/.local/lib/python3.12/site-packages:$PWD/.pylib_tf:$PWD/.pylib_dl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 CAMUS_DATASET_FOLDER=$PWD/data/CAMUS_processed WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=$G
mkdir -p output/locks/fflp output/logs/fflp
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G 2>/dev/null | tr -d ' ')
  if [ -n "$used" ] && [ "$used" -lt 1500 ]; then
    n=0; claimed=""
    while IFS= read -r line; do n=$((n+1)); [ -z "$line" ] && continue
      if mkdir "output/locks/fflp/task_$n" 2>/dev/null; then claimed="$line"; break; fi
    done < output/fflp_tasks.txt
    [ -z "$claimed" ] && { echo "[$(date)] queue empty (gpu $G)"; exit 0; }
    echo "[$(date)] gpu $G task $n: $claimed"
    .venv/bin/python -m scripts.cardiac.experiments.explore_screen --fullframe --teacher dino3 --out output/explore_fflp $claimed > output/logs/fflp/task_$n.log 2>&1
    echo "[$(date)] gpu $G task $n exit $?"
  else
    sleep 60
  fi
done
