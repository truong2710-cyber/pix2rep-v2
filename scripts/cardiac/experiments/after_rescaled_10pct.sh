#!/usr/bin/env bash
# wait for the rescaled resize128early 10% run (same GPU, memory) and then run the plain one
cd /home/infres/qvu-26/workspace/pix2rep-v2
while [ ! -f output/evaluation_results/pix2repv2_test/metrics_finetune_CAMUS_10pct_finetune_resize128earlyrescaled.json ]; do sleep 60; done
exec scripts/cardiac/experiments/chain_resize128.sh 0 pretrain_CAMUS_resize128early resize128early 10
