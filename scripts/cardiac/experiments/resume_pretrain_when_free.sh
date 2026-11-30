#!/usr/bin/env bash
# usage: resume_pretrain_when_free.sh EXP WANDB_ID DELAY_S -- overrides...
# Once the old allocation (job 1127572) is gone and a GPU of job 1127717 (nodemm01, 3090s) is free
# (< 1000 MiB used), resume the pretraining from last.ckpt on it.
cd /home/infres/qvu-26/workspace/pix2rep-v2
EXP=$1; WID=$2; DELAY=$3; shift 3; [ "${1:-}" = "--" ] && shift
sleep "$DELAY"
while squeue -h -j 1127572 -t R 2>/dev/null | grep -q .; do sleep 30; done
echo "[$(date)] old allocation gone"
while true; do
  for idx in 0 1; do
    used=$(timeout 60 srun --jobid=1127717 --overlap -N1 -n1 bash -c "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $idx" 2>/dev/null | tail -1 | tr -d ' ')
    if [ -n "$used" ] && [ "$used" -lt 1000 ] && mkdir "output/locks/nodemm01_gpu$idx" 2>/dev/null; then
      echo "[$(date)] resuming $EXP on nodemm01 gpu $idx"
      exec srun --jobid=1127717 --overlap -N1 -n1 scripts/cardiac/experiments/launch_pre.sh $idx "$EXP" "$WID" --resume -- "$@"
    fi
  done
  sleep 60
done
