#!/usr/bin/env bash
# usage: queue_worker.sh GPU QUEUE_FILE LOCK_DIR [QUEUE_FILE LOCK_DIR ...]
# EXPLORATORY worker: when GPU (index as seen by this shell) is free (<1500 MiB), claims the first unclaimed line of the
# first queue that has one (lock = mkdir LOCK_DIR/task_<line>), runs it with run_ft.sh (fine-tune + test evaluation).
# Line format as output/explore_tasks.txt: EXP|BACKBONE|PCT|STRATEGY|overrides. Never exits: sleeps when nothing is queued.
cd /home/infres/qvu-26/workspace/pix2rep-v2
G=$1; shift; unset CAMUS_SPLIT_VARIANT
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G 2>/dev/null | tr -d ' ')
  claimed=""
  if [ -n "$used" ] && [ "$used" -lt 1500 ]; then
    set -- "$@"; args=("$@")
    for ((k=0; k<${#args[@]}; k+=2)); do
      Q=${args[k]}; D=${args[k+1]}; mkdir -p "$D"; n=0
      while IFS= read -r line; do
        n=$((n+1)); [ -z "$line" ] && continue
        if mkdir "$D/task_$n" 2>/dev/null; then claimed="$line"; break; fi
      done < "$Q"
      [ -n "$claimed" ] && break
    done
  fi
  if [ -n "$claimed" ]; then
    IFS='|' read -r EXP BB PCT STRAT OV <<< "$claimed"
    echo "[$(date)] gpu $G start $EXP ($Q)"
    scripts/cardiac/experiments/run_ft.sh $G "$EXP" "$BB" "$PCT" "$STRAT" $OV
  else
    sleep 90
  fi
done
