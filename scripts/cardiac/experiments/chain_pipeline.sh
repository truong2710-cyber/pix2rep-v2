#!/usr/bin/env bash
# usage: chain_pipeline.sh GPU BACKBONE TAG "EXTRA OVERRIDES" PCT [PCT...]
# finetune (full) with explicit pipeline overrides; exp name finetune_CAMUS_<pct>pct_finetune_<TAG>
cd /home/infres/qvu-26/workspace/pix2rep-v2
G=$1; BB=$2; TAG=$3; EXTRA=$4; shift 4
for p in "$@"; do
  scripts/cardiac/experiments/run_ft.sh $G finetune_CAMUS_${p}pct_finetune_$TAG $BB $p finetuning $EXTRA
done
