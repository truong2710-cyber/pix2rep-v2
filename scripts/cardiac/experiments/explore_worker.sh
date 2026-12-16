#!/usr/bin/env bash
# usage: extra_worker.sh GPU -- EXPLORATORY rescale-multiplier runs (not for the sheet) from output/explore_tasks.txt (locks output/locks/explore).
# UNGATED variant: runs on any free GPU (same locks as extra_worker.sh) (<1500 MiB).
cd /home/infres/qvu-26/workspace/pix2rep-v2
G=$1; unset CAMUS_SPLIT_VARIANT
mkdir -p output/locks/explore
m25_open() { n=0; while IFS= read -r l; do n=$((n+1)); [ -z "$l" ] && continue; [ -d output/locks/m25/task_$n ] || return 0; done < output/m25_tasks.txt; return 1; }
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G 2>/dev/null | tr -d ' ')
  if [ -n "$used" ] && [ "$used" -lt 1500 ]; then
    n=0; claimed=""
    while IFS= read -r line; do
      n=$((n+1)); [ -z "$line" ] && continue
      if mkdir "output/locks/explore/task_$n" 2>/dev/null; then claimed="$line"; break; fi
    done < output/explore_tasks.txt
    [ -z "$claimed" ] && { echo "[$(date)] no explore tasks left (gpu $G)"; exit 0; }
    IFS='|' read -r EXP BB PCT STRAT OV <<< "$claimed"
    case "$STRAT" in scratch) S=scratch;; *) S=$STRAT;; esac
    echo "[$(date)] gpu $G start $EXP"
    scripts/cardiac/experiments/run_ft.sh $G "$EXP" "$BB" "$PCT" "$S" $OV
  else sleep 90; fi
done
