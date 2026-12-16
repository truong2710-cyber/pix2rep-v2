#!/usr/bin/env bash
# EXPLORATORY: after a job ends (e.g. node18 job 1145487 at 07:55 Dec 13), requeue explore / acdc tasks that were claimed
# but have neither a result nor a running process (lock removed once; cut-off logs moved to output/cutoff_runs/).
# usage: requeue_cut.sh "HH:MM"   (runs once at that time)
cd /home/infres/qvu-26/workspace/pix2rep-v2
for v in $(env | grep -o '^SLURM_[A-Z_]*'); do unset "$v"; done
until [ "$(date +%H:%M)" = "$1" ]; do sleep 20; done
sleep 60
procs=$(for j in $(squeue --me -h -t R -o "%i"); do timeout 90 srun --jobid=$j --overlap -N1 -n1 ps -u $USER -o args 2>/dev/null; done)
mkdir -p output/cutoff_runs
for q in explore acdc; do
  f=output/explore_tasks.txt; [ $q = acdc ] && f=output/acdc/tasks.txt
  n=0
  while IFS= read -r line; do n=$((n+1)); [ -z "$line" ] && continue
    [ -d output/locks/$q/task_$n ] || continue
    [ -n "$(find output/locks/$q/task_$n -maxdepth 0 -mmin -300)" ] || continue  # only locks claimed in the last 5 h
    grep -qx "$n" output/locks/explore_held.txt 2>/dev/null && continue
    [ $q = explore ] && grep -qx "$n" output/locks/explore_blocked.txt 2>/dev/null && continue  # duplicate tasks blocked on purpose
    exp=${line%%|*}
    ls output/evaluation_results/pix2repv2_test/metrics_${exp}.json >/dev/null 2>&1 && continue
    echo "$procs" | grep -q -- "--exp_name $exp " && continue
    [ -f output/logs/$exp.log ] && mv output/logs/$exp.log output/cutoff_runs/$exp.log.$(date +%m%d%H%M)
    [ -d output/lightning_logs/finetuning/cardiac/$exp ] && mv output/lightning_logs/finetuning/cardiac/$exp output/cutoff_runs/${exp}_ckptdir_$(date +%m%d%H%M)
    rmdir output/locks/$q/task_$n && echo "[$(date '+%m-%d %H:%M')] requeued $q task $n ($exp)"
  done < $f
done
echo "[$(date '+%m-%d %H:%M')] done"
