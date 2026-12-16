#!/usr/bin/env bash
# usage: m25_linprobe_worker.sh GPU -- claims tasks from output/m25_linprobe_tasks.txt (atomic mkdir locks in output/locks/m25lp),
# runs them on GPU only while the GPU is free (<1500 MiB used); exits when no unclaimed task is left.
cd /home/infres/qvu-26/workspace/pix2rep-v2
G=$1; export CAMUS_SPLIT_VARIANT=m25
mkdir -p output/locks/m25lp
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G 2>/dev/null | tr -d ' ')
  if [ -n "$used" ] && [ "$used" -lt 1500 ]; then
    n=0; claimed=""
    while IFS= read -r line; do
      n=$((n+1)); [ -z "$line" ] && continue
      if mkdir "output/locks/m25lp/task_$n" 2>/dev/null; then claimed="$line"; break; fi
    done < output/m25_linprobe_tasks.txt
    [ -z "$claimed" ] && { echo "[$(date)] no tasks left (gpu $G)"; exit 0; }
    IFS='|' read -r EXP BB PCT STRAT OV <<< "$claimed"
    echo "[$(date)] gpu $G start $EXP"
    scripts/cardiac/experiments/run_ft.sh $G "$EXP" "$BB" "$PCT" "$STRAT" $OV
  else
    sleep 60
  fi
done
