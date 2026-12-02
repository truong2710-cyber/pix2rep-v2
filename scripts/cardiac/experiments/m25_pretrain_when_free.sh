#!/usr/bin/env bash
# usage: m25_pretrain_when_free.sh GPU EXP overrides...
# waits until GPU has <1500 MiB used, then starts a (new) pretraining restricted to the m25 split
# (CAMUS_SPLIT_VARIANT=m25: 300 training / 100 validation patients; the 100 m25 test patients are never seen).
cd /home/infres/qvu-26/workspace/pix2rep-v2
G=$1; EXP=$2; shift 2
export CAMUS_SPLIT_VARIANT=m25
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G | tr -d ' ')
  [ -n "$used" ] && [ "$used" -lt 1500 ] && break
  sleep 60
done
echo "[$(date)] starting $EXP on gpu $G"
exec scripts/cardiac/experiments/launch_pre.sh $G "$EXP" new -- "$@"
