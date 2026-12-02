#!/usr/bin/env bash
# usage: rerun_if_missing.sh WAITPAT GPU BB TAG PCT   -> after WAITPAT processes are gone, run the 1% resize128 finetune if its metrics are missing
cd /home/infres/qvu-26/workspace/pix2rep-v2
PAT=$1; G=$2; BB=$3; TAG=$4; P=$5
while ps -eo args | grep -E -- "$PAT" | grep -v -E "grep|rerun_if_missing" | grep -q .; do sleep 60; done
sleep 120
[ -f output/evaluation_results/pix2repv2_test/metrics_finetune_CAMUS_${P}pct_finetune_$TAG.json ] && exit 0
exec scripts/cardiac/experiments/chain_resize128.sh $G $BB $TAG $P
