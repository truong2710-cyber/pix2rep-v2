#!/usr/bin/env bash
# Finetune on CAMUS then evaluate on the test split.
# usage: run_ft.sh GPU EXP_NAME BACKBONE_NAME PCT STRATEGY [hydra overrides...]
#   Resume a crashed run: RESUME=1 [WANDB_ID=<id>] run_ft.sh ... (same overrides as before)
#   STRATEGY: finetuning | linear_probing | scratch
set -uo pipefail
cd "$(dirname "$0")/../../.."
GPU=$1; EXP=$2; BB=$3; PCT=$4; STRAT=$5; shift 5
. .venv/bin/activate
export ACDC_DATASET_FOLDER=$PWD/data/ACDC; export CUDA_VISIBLE_DEVICES=$GPU CAMUS_DATASET_FOLDER=$PWD/data/CAMUS_processed WANDB_MODE=${WANDB_MODE:-online}
# EXPLORATORY (idea 3): experiments named *_polar* train on the unfolded images; evaluation folds predictions back
# onto the original images and scores them against the original labels.
case "$EXP" in *_polar*) export CAMUS_DATASET_FOLDER=$PWD/data/CAMUS_polar CAMUS_POLAR_ORIG=$PWD/data/CAMUS_processed;; esac
mkdir -p output/logs
echo "[$(date)] start $EXP (gpu $GPU, backbone $BB, ${PCT}pct, $STRAT, overrides: $*)"
python -m scripts.cardiac.finetune_pix2repv2 --finetuning_dataset CAMUS --exp_name "$EXP" \
  --backbone_name "$BB" --ckpt_name best --strategy "$STRAT" ${RESUME:+--resume ${WANDB_ID:+--wandb_id $WANDB_ID}} \
  --overrides finetuning.num_patients=$PCT "$@" >> "output/logs/$EXP.log" 2>&1
echo "[$(date)] finetune exit=$?"
python -m scripts.cardiac.evaluate_pix2repv2 --evaluation_dataset CAMUS --finetuning_exp_name "$EXP" \
  --split test --ckpt_name best --overrides "$@" > "output/logs/$EXP.eval.log" 2>&1
echo "[$(date)] eval exit=$?"
