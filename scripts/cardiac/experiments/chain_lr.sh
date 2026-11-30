#!/usr/bin/env bash
# usage: chain_lr.sh GPU LR TAG PCT [PCT...]   (learning-rate control on the unscaled baseline backbone)
cd /home/infres/qvu-26/workspace/pix2rep-v2
G=$1; LR=$2; TAG=$3; shift 3
for p in "$@"; do
  scripts/cardiac/experiments/run_ft.sh $G finetune_CAMUS_${p}pct_finetune_ep27_$TAG pretrain_CAMUS_ep27 $p finetuning finetuning.finetuning_lr_backbone=$LR
done
