#!/usr/bin/env bash
# EXPLORATORY (user Dec 13: "run it, all fractions both backbones"): kNN in-context on CAMUS, standard bank and in-cone variant,
# 1/5/10/25/100% x seeds 42/1/2, unmasked + masked backbones. Tasks output/knn2_tasks.txt, locks output/locks/knn2. usage: knn2_worker.sh GPU
cd /home/infres/qvu-26/workspace/pix2rep-v2
G=$1; . .venv/bin/activate
export PYTHONPATH=$PWD:/home/infres/qvu-26/.local/lib/python3.12/site-packages:$PWD/.venv/lib/python3.12/site-packages CAMUS_DATASET_FOLDER=$PWD/data/CAMUS_processed CUDA_VISIBLE_DEVICES=$G
CAP="pretraining.backbone.params.max_channels=512 pretraining.backbone.params.out_channels_repr=512"
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G | tr -d ' ')
  if [ -n "$used" ] && [ "$used" -lt 1500 ]; then
    n=0; claimed=""
    while IFS= read -r line; do n=$((n+1)); [ -z "$line" ] && continue
      if mkdir output/locks/knn2/task_$n 2>/dev/null; then claimed="$line"; break; fi
    done < output/knn2_tasks.txt
    [ -z "$claimed" ] && { echo "[$(date)] no tasks left (gpu $G)"; exit 0; }
    IFS='|' read -r BB PCT S OUT EXTRA OV <<< "$claimed"
    echo "[$(date)] gpu $G task $n: $BB $PCT% seed $S -> $OUT ($EXTRA $OV)"
    python -m scripts.cardiac.experiments.explore_knn_seg --backbone $BB --pct $PCT --seed $S --out $OUT $EXTRA --overrides $CAP $OV \
      >> output/logs/knn2_${BB#pretrain_CAMUS_}_${PCT}pct_seed${S}_$(basename $OUT).log 2>&1 || echo "[$(date)] FAILED task $n"
  else sleep 60; fi
done
