#!/usr/bin/env bash
# usage: launch_pre.sh GPU EXP WANDB_ID|new [--resume] -- overrides...   (detached, survives tmux/ssh loss)
cd "$(dirname "$0")/../../.."
GPU=$1; EXP=$2; WID=$3; shift 3
[ "$WID" = "new" ] && WID=""
RES=""; [ "${1:-}" = "--resume" ] && { RES="--resume"; shift; }; [ "${1:-}" = "--" ] && shift
. .venv/bin/activate
export CUDA_VISIBLE_DEVICES=$GPU CAMUS_DATASET_FLDER_UNUSED=1 CAMUS_DATASET_FOLDER=${CAMUS_DATA_DIR:-$PWD/data/CAMUS_processed} WANDB_MODE=online
exec python -m scripts.cardiac.pretrain_pix2repv2 --pretraining_dataset CAMUS --exp_name "$EXP" \
  --early_stopping_patience 20 $RES ${WID:+--wandb_id "$WID"} --overrides data.batch_size_pretraining=${PRE_BATCH:-8} "$@" >> "output/logs/$EXP.log" 2>&1
