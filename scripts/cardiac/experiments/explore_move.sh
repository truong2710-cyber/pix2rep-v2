#!/usr/bin/env bash
# One-off (user approved 2026-12-07): move a pretraining from node16 (job 1139196) to node40 (job 1139686).
# usage: explore_move.sh GPU40 SHORT_EXP SHORT_TAG WANDB_ID TRAIN_PID WAITER_PID JEPA_WEIGHT
# Waits for the node40 GPU to be idle, then for the next epoch checkpoint, kills the old waiter and run,
# resumes from last.ckpt on node40 and starts a new explore_after_pretrain waiter there.
cd "$(dirname "$0")/../../.."
G=$1; EXP=pretrain_CAMUS_fovfull_cap512_$2; TAG=$3; WID=$4; TPID=$5; WPID=$6; JW=$7
OLD=1139196; NEW=1139686
CK=output/lightning_logs/pretraining/cardiac/$EXP/checkpoints/last.ckpt
log() { echo "[$(date +%H:%M:%S)] $EXP: $*"; }
used() { timeout 60 srun --jobid=$NEW --overlap -N1 -n1 nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' '; }

while true; do
  u=$(used); if [ -n "$u" ] && [ "$u" -lt 1500 ]; then sleep 45; u=$(used); [ -n "$u" ] && [ "$u" -lt 1500 ] && break; fi
  sleep 60
done
log "node40 GPU $G idle, waiting for the next epoch checkpoint"
m=$(stat -L -c %Y $CK)
until [ "$(stat -L -c %Y $CK 2>/dev/null || echo $m)" != "$m" ]; do sleep 10; done
sleep 45
cp -L $CK output/explore_move_backup_$2.ckpt || { log "backup failed, nothing stopped"; exit 1; }

# waiter first (otherwise it would treat the stop as a finished pretraining), then the run's process group
timeout 120 srun --jobid=$OLD --overlap -N1 -n1 bash -c "
  tr '\0' ' ' < /proc/$WPID/cmdline | grep -q 'explore_after_pretrain.sh .* $EXP ' || exit 3
  tr '\0' ' ' < /proc/$TPID/cmdline | grep -q 'exp_name $EXP ' || exit 4
  kill $WPID || exit 5
  kill -KILL -- -$TPID
  sleep 20
  ! ps -u \$USER -o args= | grep -v grep | grep -q 'exp_name $EXP '
" || { log "stop step failed (code $?), check node16 by hand; NOT relaunching"; exit 1; }
log "stopped on node16"

setsid nohup srun --jobid=$NEW --overlap -N1 -n1 bash -c "cd $PWD; export PYTHONDONTWRITEBYTECODE=1; scripts/cardiac/experiments/launch_pre.sh $G $EXP $WID --resume -- pretraining.backbone.params.max_channels=512 pretraining.backbone.params.out_channels_repr=512 pretraining.min_patch_size_factor=0.9 pretraining.max_patch_size_factor=1.0 pretraining.valid_mask=true pretraining.cluster_dir=output/dino_clusters pretraining.cluster_k=8 pretraining.cluster_gamma=0.5 pretraining.jepa_weight=$JW" > /dev/null 2>&1 < /dev/null &
sleep 240
u=$(used)
if [ -z "$u" ] || [ "$u" -lt 1500 ]; then log "RELAUNCH FAILED (GPU $G memory '$u'), no waiter started"; exit 1; fi
log "running on node40 GPU $G ($u MiB)"
setsid nohup srun --jobid=$NEW --overlap -N1 -n1 bash -c "cd $PWD; scripts/cardiac/experiments/explore_after_pretrain.sh $G $EXP $TAG >> output/logs/explore_after_$2.log 2>&1" > /dev/null 2>&1 < /dev/null &
sleep 30
log "waiter started; move done"
