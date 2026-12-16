#!/usr/bin/env bash
# usage: extra_worker.sh GPU -- OFFICIAL-split extra seeds from output/extra_tasks.txt (locks output/locks/extra).
# Runs only after the m25 queue is fully claimed and both clean tasks files were appended, and only on a free GPU (<1500 MiB).
cd /home/infres/qvu-26/workspace/pix2rep-v2
G=$1; unset CAMUS_SPLIT_VARIANT
mkdir -p output/locks/extra
m25_open() { n=0; while IFS= read -r l; do n=$((n+1)); [ -z "$l" ] && continue; [ -d output/locks/m25/task_$n ] || return 0; done < output/m25_tasks.txt; return 1; }
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G 2>/dev/null | tr -d ' ')
  if [ -f output/m25_clean_tasks_pretrain_CAMUS_m25_fovfull_cap512.appended ] && [ -f output/m25_clean_tasks_pretrain_CAMUS_m25_resize128_cap512.appended ] && ! m25_open && [ -n "$used" ] && [ "$used" -lt 1500 ]; then
    n=0; claimed=""
    while IFS= read -r line; do
      n=$((n+1)); [ -z "$line" ] && continue
      if mkdir "output/locks/extra/task_$n" 2>/dev/null; then claimed="$line"; break; fi
    done < output/extra_tasks.txt
    [ -z "$claimed" ] && { echo "[$(date)] no extra tasks left (gpu $G)"; exit 0; }
    IFS='|' read -r EXP BB PCT STRAT OV <<< "$claimed"
    case "$STRAT" in scratch) S=scratch;; *) S=$STRAT;; esac
    echo "[$(date)] gpu $G start $EXP"
    scripts/cardiac/experiments/run_ft.sh $G "$EXP" "$BB" "$PCT" "$S" $OV
  else sleep 90; fi
done
