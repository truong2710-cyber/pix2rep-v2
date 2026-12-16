#!/usr/bin/env bash
# EXPLORATORY (user Dec 16: smoothing + statistical prior for in-context): explore_knn_post.py on the best in-context setting
# (fill backbone, near-whole crops, cone prior), tasks output/knnpost_tasks.txt (PCT|SEED), locks output/locks/knnpost. usage: knnpost_worker.sh GPU
cd /home/infres/qvu-26/workspace/pix2rep-v2
G=$1; . .venv/bin/activate
export PYTHONPATH=$PWD:/home/infres/qvu-26/.local/lib/python3.12/site-packages:$PWD/.venv/lib/python3.12/site-packages CAMUS_DATASET_FOLDER=$PWD/data/CAMUS_processed CUDA_VISIBLE_DEVICES=$G
OV="pretraining.backbone.params.max_channels=512 pretraining.backbone.params.out_channels_repr=512 data.camus.finetune_crop_min=0.9 data.camus.finetune_crop_max=1.0 data.camus.fill_outside=true data.camus.mask_channel=true"
n=0
while IFS= read -r line; do n=$((n+1)); [ -z "$line" ] && continue
  mkdir output/locks/knnpost/task_$n 2>/dev/null || continue
  IFS='|' read -r PCT S <<< "$line"
  echo "[$(date)] gpu $G task $n: $PCT% seed $S"
  python -m scripts.cardiac.experiments.explore_knn_post --backbone pretrain_CAMUS_fovfull_cap512mask_fill_rescaled --pct $PCT --seed $S \
    --incone --cone_channel --out output/explore_knn_post --overrides $OV >> output/logs/knnpost_${PCT}pct_seed${S}.log 2>&1 || echo "[$(date)] FAILED task $n"
done < output/knnpost_tasks.txt
echo "[$(date)] no tasks left (gpu $G)"
