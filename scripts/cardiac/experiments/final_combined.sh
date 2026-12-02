#!/usr/bin/env bash
# Final finetunes of the combined (resize128 + cap512) pretraining: rescale its best checkpoint, then
# rescaled and plain finetunes at 100% and 10% labels.   usage: final_combined.sh GPU
cd /home/infres/qvu-26/workspace/pix2rep-v2
G=$1
OV="data.camus.resize_to=128 pretraining.backbone.params.max_channels=512 pretraining.backbone.params.out_channels_repr=512"
. .venv/bin/activate
CAMUS_DATASET_FOLDER=$PWD/data/CAMUS_processed CUDA_VISIBLE_DEVICES= python -m scripts.cardiac.experiments.rescale_backbone \
  --src pretrain_CAMUS_resize128_cap512 --dst pretrain_CAMUS_resize128_cap512_rescaled --overrides $OV > output/logs/rescale_resize128_cap512.log 2>&1
for p in 100 10; do
  scripts/cardiac/experiments/chain_combined.sh $G pretrain_CAMUS_resize128_cap512_rescaled resize128cap512rescaled $p
  scripts/cardiac/experiments/chain_combined.sh $G pretrain_CAMUS_resize128_cap512 resize128cap512 $p
done
