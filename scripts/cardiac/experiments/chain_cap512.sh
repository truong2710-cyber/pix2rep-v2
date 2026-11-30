#!/usr/bin/env bash
# usage: chain_cap512.sh GPU BACKBONE TAG   (100% then 10% labels, cap512 architecture overrides)
cd /home/infres/qvu-26/workspace/pix2rep-v2
G=$1; BB=$2; TAG=$3
OV="pretraining.backbone.params.max_channels=512 pretraining.backbone.params.out_channels_repr=512"
for p in 100 10; do
  scripts/cardiac/experiments/run_ft.sh $G finetune_CAMUS_${p}pct_finetune_$TAG $BB $p finetuning $OV
done
