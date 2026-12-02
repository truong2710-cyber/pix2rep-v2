#!/usr/bin/env bash
# Pretrain from scratch and stop after epoch STOP_EPOCH (fixed budget, same 200-epoch LR schedule), for ablations.
# usage: pretrain_until.sh GPU EXP STOP_EPOCH [hydra overrides...]     (STOP_EPOCH = number of epochs to finish, e.g. 27)
cd /home/infres/qvu-26/workspace/pix2rep-v2
GPU=$1; EXP=$2; N=$3; shift 3
D=output/lightning_logs/pretraining/cardiac/$EXP/checkpoints
scripts/cardiac/experiments/run_pretrain.sh $GPU $EXP "$@" > output/logs/$EXP.launch.out 2>&1 &
RP=$!
while true; do
  sleep 60
  if ls $D/epoch=$((N-1))-step=*.ckpt >/dev/null 2>&1 && [ -e $D/last.ckpt ]; then
    sleep 45   # let the epoch-end checkpoint finish writing
    echo "[$(date)] reached epoch $N, stopping $EXP"
    PIDS=$(ps -eo pid,args | grep -E "pretrain_pix2repv2 .*--exp_name $EXP " | grep -v grep | awk '{print $1}')
    kill $PIDS 2>/dev/null; sleep 20; kill $RP 2>/dev/null
    break
  fi
  kill -0 $RP 2>/dev/null || { echo "pretraining exited early"; break; }
done
