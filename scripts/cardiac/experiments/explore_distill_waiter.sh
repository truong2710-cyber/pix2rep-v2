#!/usr/bin/env bash
# EXPLORATORY: usage explore_distill_waiter.sh GPU MODE WEIGHT ; after the fusion probes on this GPU are done and the GPU is idle,
# pretrain with DINOv3 distillation (MODE gram|cos).
cd "$(dirname "$0")/../../.."
G=$1; MODE=$2; W=$3
export PYTHONPATH=$PWD:/home/infres/qvu-26/.local/lib/python3.12/site-packages:$PWD/.venv/lib/python3.12/site-packages:$PWD/.pylib_tf PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
while pgrep -u "$USER" -f "[e]xplore_fusion_waiter.sh $G " >/dev/null; do sleep 60; done
while true; do
  [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 1500 ] && { sleep 45; [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 1500 ] && break; }
  sleep 60
done
echo "[$(date)] launching dinov3 $MODE distillation on GPU $G"
exec scripts/cardiac/experiments/launch_pre.sh $G pretrain_CAMUS_fovfull_cap512_dino3$MODE new -- \
  pretraining.backbone.params.max_channels=512 pretraining.backbone.params.out_channels_repr=512 \
  pretraining.min_patch_size_factor=0.9 pretraining.max_patch_size_factor=1.0 pretraining.valid_mask=true \
  pretraining.distill_weight=$W pretraining.distill_mode=$MODE
