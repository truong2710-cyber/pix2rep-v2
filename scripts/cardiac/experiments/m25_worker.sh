#!/usr/bin/env bash
# usage: m25_worker.sh GPU   -- claims tasks from output/m25_tasks.txt (atomic mkdir locks) and runs them one by one
# on GPU, but only when the GPU is free (<1500 MiB used), so it never shares a GPU with other runs.
cd /home/infres/qvu-26/workspace/pix2rep-v2
G=$1; export CAMUS_SPLIT_VARIANT=m25
mkdir -p output/locks/m25
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G 2>/dev/null | tr -d ' ')
  if [ -n "$used" ] && [ "$used" -lt 1500 ]; then
    n=0; claimed=""
    while IFS= read -r line; do
      n=$((n+1)); [ -z "$line" ] && continue
      if mkdir "output/locks/m25/task_$n" 2>/dev/null; then claimed="$line"; break; fi
    done < output/m25_tasks.txt
    if [ -z "$claimed" ]; then
      # no unstarted task: wait for the clean-backbone tasks that the m25_after_pretrain.sh waiters append later
      if [ -f output/m25_workers_stop ] || { [ -f output/m25_clean_tasks_pretrain_CAMUS_m25_fovfull_cap512.appended ] && [ -f output/m25_clean_tasks_pretrain_CAMUS_m25_resize128_cap512.appended ]; }; then
        echo "[$(date)] no tasks left (gpu $G)"; exit 0
      fi
      sleep 120; continue
    fi
    IFS='|' read -r EXP BB PCT STRAT OV <<< "$claimed"
    case "$STRAT" in scratch) S=scratch;; *) S=finetuning;; esac
    echo "[$(date)] gpu $G start $EXP"
    scripts/cardiac/experiments/run_ft.sh $G "$EXP" "$BB" "$PCT" "$S" $OV
  else
    sleep 60
  fi
done
