#!/usr/bin/env bash
# usage: chain_linprobe.sh GPU BACKBONE TAG "EXTRA OVERRIDES" PCT [PCT...]
# linear probing (frozen backbone, only the output conv trains); exp name finetune_CAMUS_<pct>pct_linprobe_<TAG>
cd /home/infres/qvu-26/workspace/pix2rep-v2
G=$1; BB=$2; TAG=$3; EXTRA=$4; shift 4
for p in "$@"; do
  scripts/cardiac/experiments/run_ft.sh $G finetune_CAMUS_${p}pct_linprobe_$TAG $BB $p linear_probing $EXTRA
done
