#!/usr/bin/env bash
# EXPLORATORY: wait for an idle GPU (<1500 MiB) on this node, then pretrain with weight-norm projection (P2R_NORM_PROJECT=1).
cd "$(dirname "$0")/../../.."
EXP=pretrain_CAMUS_fovfull_cap512_normproj
while true; do
  for g in 0 1; do
    used=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if [ "$used" -lt 1500 ]; then
      sleep 20; used=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
      [ "$used" -lt 1500 ] || continue
      echo "[$(date)] launching $EXP on GPU $g"
      P2R_NORM_PROJECT=1 exec scripts/cardiac/experiments/launch_pre.sh $g $EXP new -- \
        pretraining.backbone.params.max_channels=512 pretraining.backbone.params.out_channels_repr=512 \
        pretraining.min_patch_size_factor=0.9 pretraining.max_patch_size_factor=1.0
    fi
  done
  sleep 60
done
