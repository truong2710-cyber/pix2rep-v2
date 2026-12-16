#!/usr/bin/env bash
# EXPLORATORY: usage explore_fusion_waiter.sh GPU "PCT SEED" ... ; runs the fusion probe when the GPU is idle (<1500 MiB).
cd "$(dirname "$0")/../../.."
G=$1; shift
. .venv/bin/activate
export PYTHONPATH=$PWD:/home/infres/qvu-26/.local/lib/python3.12/site-packages:$PWD/.venv/lib/python3.12/site-packages:$PWD/.pylib_tf PYTHONDONTWRITEBYTECODE=1 CAMUS_DATASET_FOLDER=$PWD/data/CAMUS_processed WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1
for c in "$@"; do
  set -- $c
  [ -f output/explore_fusion/pretrain_CAMUS_fovfull_cap512_${1}pct_seed$2.json ] && continue
  mkdir -p output/locks/fusion; mkdir output/locks/fusion/${1}_$2 2>/dev/null || continue
  while [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -ge 1500 ]; do sleep 60; done
  CUDA_VISIBLE_DEVICES=$G python -m scripts.cardiac.experiments.explore_fusion_probe --backbone pretrain_CAMUS_fovfull_cap512 --pct $1 --seed $2 \
    --overrides pretraining.backbone.params.max_channels=512 pretraining.backbone.params.out_channels_repr=512 >> output/logs/explore_fusion_${1}pct_seed$2.log 2>&1
done
