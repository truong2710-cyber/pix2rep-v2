#!/usr/bin/env bash
# EXPLORATORY autopilot for the fill pretrainings (Dec 12). usage:
#   fill_autopilot.sh EXP WANDB_ID JOB TAG "PRE_OVERRIDES" "FT_OVERRIDES"
# Watches pretraining EXP (running in slurm job JOB). When its process disappears:
#   - not early-stopped (allocation ended): resumes it from last.ckpt on a free GPU (<1500 MiB) of one of our RUNNING
#     jobs (lock output/locks/fillgpu_<job>_<gpu>), then keeps watching;
#   - early-stopped (20 epochs without val improvement, or epoch 199): rescales the best checkpoint, appends
#     1% and 5% ft192 fine-tunes x 3 seeds to output/explore_tasks.txt and runs an explore worker on the freed GPU.
cd /home/infres/qvu-26/workspace/pix2rep-v2
for v in $(env | grep -o '^SLURM_[A-Z_]*'); do unset "$v"; done
EXP=$1; WID=$2; JOB=$3; TAG=$4; PRE="$5"; FT="$6"
GPU=""; LOCK=""
CAP="pretraining.backbone.params.max_channels=512 pretraining.backbone.params.out_channels_repr=512"
export PYTHONPATH=$PWD:/home/infres/qvu-26/.local/lib/python3.12/site-packages:$PWD/.venv/lib/python3.12/site-packages PYTHONDONTWRITEBYTECODE=1
LOG=output/logs/$EXP.log
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
status() { python3 - "$LOG" <<'P'
import re,sys
t=open(sys.argv[1],errors='ignore').read()
v={}
for e,x in re.findall(r'Epoch (\d+):.*?val_loss=([0-9.]+)',t): v[int(e)]=float(x)
if not v: print("none"); sys.exit()
b=min(v.items(), key=lambda kv: kv[1]); last=max(v)
print("done" if (last-b[0]>=20 or last>=199) else "running", last, b[0], b[1])
P
}
alive() {  # is the pretraining process alive in job $JOB?
  squeue -h -j "$JOB" -t R 2>/dev/null | grep -q . || return 1
  timeout 120 srun --jobid="$JOB" --overlap -N1 -n1 bash -c "ps -u \$USER -o args | grep '[s]cripts.cardiac.pretrain_pix2repv2' | grep -q -- '--exp_name $EXP '" 2>/dev/null
}
log "$EXP: watching (job $JOB)"
while true; do
  while alive; do sleep 300; done
  sleep 150
  alive && continue
  st=$(status); log "$EXP process gone, status: $st"
  [ -n "$LOCK" ] && rmdir "$LOCK" 2>/dev/null; LOCK=""
  case "$st" in done*) break;; esac
  # resume on a free GPU of a running job (any of ours, longest remaining first)
  while true; do
    for j in $(squeue --me -h -t R -o "%i %L" | sort -k2 -r | awk '{print $1}'); do
      n=$(timeout 60 srun --jobid=$j --overlap -N1 -n1 nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null)
      while IFS=', ' read -r idx used; do
        [ -z "$used" ] && continue
        if [ "$used" -lt 1500 ] && mkdir "output/locks/fillgpu_${j}_$idx" 2>/dev/null; then
          JOB=$j; GPU=$idx; LOCK="output/locks/fillgpu_${j}_$idx"; break 2
        fi
      done <<< "$n"
    done
    [ -n "$LOCK" ] && break
    sleep 120
  done
  log "$EXP: resuming on job $JOB gpu $GPU"
  setsid nohup srun --jobid="$JOB" --overlap -N1 -n1 scripts/cardiac/experiments/launch_pre.sh "$GPU" "$EXP" "$WID" --resume -- $PRE \
    >> output/logs/$EXP.launch.out 2>&1 < /dev/null &
  sleep 600
done
log "$EXP early-stopped: rescaling"
( . .venv/bin/activate; CAMUS_DATASET_FOLDER=$PWD/data/CAMUS_processed CUDA_VISIBLE_DEVICES="" python -m scripts.cardiac.experiments.rescale_backbone \
    --src $EXP --dst ${EXP}_rescaled --overrides $PRE > output/logs/rescale_$EXP.log 2>&1 )
ls output/lightning_logs/pretraining/cardiac/${EXP}_rescaled/checkpoints/best.ckpt >/dev/null || { log "rescale failed"; exit 1; }
for P in 1 5; do for S in "" 1 2; do
  if [ -z "$S" ]; then n=""; sd=""; else n="_seed$S"; sd="data.random_seed=$S "; fi
  echo "finetune_CAMUS_${P}pct_finetune_${TAG}_ft192${n}|${EXP}_rescaled|$P|finetuning|${sd}$CAP data.camus.patch_size=192 data.batch_size_finetuning=8 finetuning.accumulate_grad_batches=2 $FT" >> output/explore_tasks.txt
done; done
log "$EXP: 6 fine-tunes queued"
# one worker on each GPU that is idle now (the worker only claims a task when its GPU is < 1500 MiB)
for j in $(squeue --me -h -t R -o "%i"); do
  for idx in $(timeout 60 srun --jobid=$j --overlap -N1 -n1 nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null); do
    # skip GPUs that already have an explore worker (two workers on one GPU once caused an OOM)
    timeout 60 srun --jobid=$j --overlap -N1 -n1 bash -c "ps -u \$USER -o args | grep -q '[e]xplore_worker.sh $idx'" 2>/dev/null && continue
    setsid nohup srun --jobid=$j --overlap -N1 -n1 bash -c "cd $PWD; scripts/cardiac/experiments/explore_worker.sh $idx >> output/logs/explore_worker_fill_${j}_$idx.log 2>&1" > /dev/null 2>&1 < /dev/null &
    sleep 5
  done
done
log "$EXP: workers started"
