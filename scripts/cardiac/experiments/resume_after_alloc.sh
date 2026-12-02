#!/usr/bin/env bash
# usage: resume_after_alloc.sh EXP WANDB_ID OLDJOB -- overrides...
# once OLDJOB is gone, resume the pretraining from last.ckpt on the first free GPU (<1000 MiB) of the long jobs below
cd /home/infres/qvu-26/workspace/pix2rep-v2
EXP=$1; WID=$2; OLD=$3; shift 3; [ "${1:-}" = "--" ] && shift
while squeue -h -j $OLD -t R 2>/dev/null | grep -q .; do sleep 30; done
echo "[$(date)] allocation $OLD gone"
while true; do
  for job in 1130020 1128469 1127931; do
    for idx in 0 1; do
      used=$(timeout 60 srun --jobid=$job --overlap -N1 -n1 bash -c "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $idx" 2>/dev/null | tail -1 | tr -d ' ')
      if [ -n "$used" ] && [ "$used" -lt 1000 ] && mkdir "output/locks/${job}_gpu$idx" 2>/dev/null; then
        echo "[$(date)] resuming $EXP on job $job gpu $idx"
        exec srun --jobid=$job --overlap -N1 -n1 scripts/cardiac/experiments/launch_pre.sh $idx "$EXP" "$WID" --resume -- "$@"
      fi
    done
  done
  sleep 60
done
