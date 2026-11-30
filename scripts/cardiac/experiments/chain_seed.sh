#!/usr/bin/env bash
# usage: chain_seed.sh GPU BACKBONE TAG SEED "EXTRA OVERRIDES" PCT [PCT...]
# repeats a finetune with another random seed (different patient subset and init); exp name ..._<TAG>_seed<SEED>
cd /home/infres/qvu-26/workspace/pix2rep-v2
G=$1; BB=$2; TAG=$3; SEED=$4; EXTRA=$5; shift 5
for p in "$@"; do
  scripts/cardiac/experiments/run_ft.sh $G finetune_CAMUS_${p}pct_finetune_${TAG}_seed${SEED} $BB $p finetuning data.random_seed=$SEED $EXTRA
done
