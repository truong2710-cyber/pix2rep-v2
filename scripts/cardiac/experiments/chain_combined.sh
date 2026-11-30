#!/usr/bin/env bash
# usage: chain_combined.sh GPU BACKBONE TAG PCT [PCT...]   (resize128 + cap512 combined architecture/data overrides)
cd /home/infres/qvu-26/workspace/pix2rep-v2
G=$1; BB=$2; TAG=$3; shift 3
OV="data.camus.resize_to=128 pretraining.backbone.params.max_channels=512 pretraining.backbone.params.out_channels_repr=512"
for p in "$@"; do
  scripts/cardiac/experiments/run_ft.sh $G finetune_CAMUS_${p}pct_finetune_$TAG $BB $p finetuning $OV
done
