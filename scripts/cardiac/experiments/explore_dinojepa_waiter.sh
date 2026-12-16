#!/usr/bin/env bash
# EXPLORATORY: wait for the DINO cluster maps, then pretrain with cluster-weighted Barlow + JEPA masked latent prediction.
cd "$(dirname "$0")/../../.."
until grep -q "done; cluster frequencies" output/logs/explore_dino_clusters.log; do sleep 30; done
echo "[$(date)] clusters ready, launching dinojepa pretraining"
exec scripts/cardiac/experiments/launch_pre.sh 0 pretrain_CAMUS_fovfull_cap512_dinojepa new -- \
  pretraining.backbone.params.max_channels=512 pretraining.backbone.params.out_channels_repr=512 \
  pretraining.min_patch_size_factor=0.9 pretraining.max_patch_size_factor=1.0 pretraining.valid_mask=true \
  pretraining.cluster_dir=output/dino_clusters pretraining.cluster_k=8 pretraining.cluster_gamma=0.5 \
  pretraining.jepa_weight=10.0
