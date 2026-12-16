#!/usr/bin/env bash
# EXPLORATORY: usage explore_after_pretrain.sh GPU EXP SHORT   (run on the SAME node as the pretraining)
# waits for the pretraining to end without a Traceback, rescales its best backbone, queues 1% x 3-seed finetunes and runs a worker.
cd "$(dirname "$0")/../../.."
G=$1; EXP=$2; SHORT=$3
CAP="pretraining.backbone.params.max_channels=512 pretraining.backbone.params.out_channels_repr=512"
export PYTHONPATH=$PWD:/home/infres/qvu-26/.local/lib/python3.12/site-packages:$PWD/.venv/lib/python3.12/site-packages PYTHONDONTWRITEBYTECODE=1
while pgrep -u "$USER" -f "exp_name $EXP " >/dev/null; do sleep 120; done
sleep 30
if grep -a -q "Traceback" output/logs/$EXP.log; then echo "[$(date)] $EXP ended with a Traceback, NOT finetuning"; exit 1; fi
( . .venv/bin/activate; CUDA_VISIBLE_DEVICES="" python -m scripts.cardiac.experiments.rescale_backbone --src $EXP --dst ${EXP}_rescaled --overrides $CAP ) || exit 1
for S in "" 1 2; do
  if [ -z "$S" ]; then n=""; ov="$CAP"; else n="_seed$S"; ov="data.random_seed=$S $CAP"; fi
  echo "finetune_CAMUS_1pct_finetune_explore_${SHORT}rescaled${n}|${EXP}_rescaled|1|finetuning|$ov" >> output/explore_tasks.txt
done
exec scripts/cardiac/experiments/explore_worker.sh $G
