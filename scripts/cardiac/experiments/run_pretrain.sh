#!/usr/bin/env bash
# Pretrain Pix2Rep-v2 on CAMUS.  usage: run_pretrain.sh GPU EXP_NAME [hydra overrides...]
# Baseline used batch_size_pretraining=8 (1926 steps/epoch), so we keep it for comparability.
# LR schedule = 200 epochs (like the baseline); training stops early when val_loss has not
# improved for 20 epochs (EARLY_STOP_PATIENCE).
set -uo pipefail
cd "$(dirname "$0")/../../.."
GPU=$1; EXP=$2; shift 2
. .venv/bin/activate
export CUDA_VISIBLE_DEVICES=$GPU CAMUS_DATASET_FOLDER=$PWD/data/CAMUS_processed WANDB_MODE=${WANDB_MODE:-online}
mkdir -p output/logs
echo "[$(date)] start pretrain $EXP (gpu $GPU, overrides: $*)"
python -m scripts.cardiac.pretrain_pix2repv2 --pretraining_dataset CAMUS --exp_name "$EXP" \
  --early_stopping_patience ${EARLY_STOP_PATIENCE:-20} \
  --overrides data.batch_size_pretraining=8 "$@" > "output/logs/$EXP.log" 2>&1
echo "[$(date)] pretrain exit=$?"
