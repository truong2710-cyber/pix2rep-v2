#!/usr/bin/env bash
# EXPLORATORY (user Dec 13: "check for new gpu regularly and run on them if possible"). Every 5 min, on every GPU of every
# RUNNING job of ours (new jobs included), make sure a worker exists for each queue that still has unclaimed tasks:
#   knn2 (output/knn2_tasks.txt), explore (output/explore_tasks.txt), acdc (output/acdc/tasks.txt).
# Workers only start a task when their GPU is < 1500 MiB. Replaces workers_on_new_jobs.sh.
cd /home/infres/qvu-26/workspace/pix2rep-v2
for v in $(env | grep -o '^SLURM_[A-Z_]*'); do unset "$v"; done
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
unclaimed() {  # tasks file, lock dir -> number of non-empty lines without a lock
  local n=0 u=0
  while IFS= read -r l; do n=$((n+1)); [ -z "$l" ] && continue; [ -d "$2/task_$n" ] || u=$((u+1)); done < "$1"; echo $u
}
while true; do
  uk=$(unclaimed output/knn2_tasks.txt output/locks/knn2)
  ue=$(unclaimed output/explore_tasks.txt output/locks/explore)
  ua=$(unclaimed output/acdc/tasks.txt output/locks/acdc)
  for j in $(squeue --me -h -t R -o "%i"); do
    info=$(timeout 90 srun --jobid=$j --overlap -N1 -n1 bash -c 'nvidia-smi --query-gpu=index --format=csv,noheader | tr "\n" " "; echo "|"; ps -u $USER -o args' 2>/dev/null) || continue
    gpus=${info%%|*}; procs=${info#*|}
    for g in $gpus; do
      for q in knn2 explore acdc; do
        case $q in knn2) u=$uk; s=scripts/cardiac/experiments/knn2_worker.sh;; explore) u=$ue; s=scripts/cardiac/experiments/explore_worker.sh;; acdc) u=$ua; s=output/acdc/acdc_worker.sh;; esac
        [ "$u" -gt 0 ] || continue
        echo "$procs" | grep -q "^bash $s $g\$" && continue
        setsid nohup srun --jobid=$j --overlap -N1 -n1 bash -c "cd $PWD; $s $g >> output/logs/${q}_worker_gw_${j}_$g.log 2>&1" > /dev/null 2>&1 < /dev/null &
        log "job $j gpu $g: started $q worker ($u unclaimed)"; sleep 3
      done
    done
  done
  sleep 300
done
