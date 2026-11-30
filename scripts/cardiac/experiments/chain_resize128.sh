#!/usr/bin/env bash
# usage: chain_resize128.sh GPU BACKBONE TAG PCT [PCT...]   (resize128 finetunes; overrides on finetune AND eval)
cd /home/infres/qvu-26/workspace/pix2rep-v2
G=$1; BB=$2; TAG=$3; shift 3
for p in "$@"; do
  scripts/cardiac/experiments/run_ft.sh $G finetune_CAMUS_${p}pct_finetune_$TAG $BB $p finetuning data.camus.resize_to=128
done
