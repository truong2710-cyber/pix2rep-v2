#!/usr/bin/env bash
# EXPLORATORY (user Dec 13 02:05: "prioritize knn runs over fine-tunes"): holds every unclaimed explore task (pre-creates its
# lock, listed in output/locks/explore_held.txt) until every kNN task of output/knn2_tasks.txt is claimed; then releases the
# held locks and starts one explore worker on every GPU of our running jobs that has none.
cd /home/infres/qvu-26/workspace/pix2rep-v2
for v in $(env | grep -o '^SLURM_[A-Z_]*'); do unset "$v"; done
HELD=output/locks/explore_held.txt; touch $HELD
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
while true; do
  k=$(wc -l < output/knn2_tasks.txt); c=$(ls output/locks/knn2 | wc -l)
  [ "$c" -ge "$k" ] && break
  n=$(wc -l < output/explore_tasks.txt)
  for i in $(seq 1 $n); do
    mkdir output/locks/explore/task_$i 2>/dev/null && { echo $i >> $HELD; log "held explore task $i"; }
  done
  sleep 60
done
log "all $k kNN tasks claimed: releasing $(wc -l < $HELD) explore tasks"
for i in $(cat $HELD); do rmdir output/locks/explore/task_$i 2>/dev/null; done
mv $HELD $HELD.released_$(date +%m%d%H%M)
for j in $(squeue --me -h -t R -o "%i"); do
  for idx in $(timeout 60 srun --jobid=$j --overlap -N1 -n1 nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null); do
    timeout 60 srun --jobid=$j --overlap -N1 -n1 bash -c "pgrep -u \$USER -f '^bash scripts/cardiac/experiments/explore_worker.sh $idx\$' >/dev/null" 2>/dev/null && continue
    setsid nohup srun --jobid=$j --overlap -N1 -n1 bash -c "cd $PWD; scripts/cardiac/experiments/explore_worker.sh $idx >> output/logs/explore_worker_afterknn_${j}_$idx.log 2>&1" > /dev/null 2>&1 < /dev/null &
    log "explore worker started on job $j gpu $idx"; sleep 5
  done
done
log done
