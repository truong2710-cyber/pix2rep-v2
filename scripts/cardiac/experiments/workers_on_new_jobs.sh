#!/usr/bin/env bash
# usage: workers_on_new_jobs.sh JOBID... -- when each pending job starts running, start one explore worker per GPU
# (explore_worker.sh only claims a task when its GPU is < 1500 MiB). Exits when all jobs were handled or are gone.
cd /home/infres/qvu-26/workspace/pix2rep-v2
todo="$*"
while [ -n "$todo" ]; do
  left=""
  for j in $todo; do
    st=$(squeue -h -j $j -o "%T" 2>/dev/null)
    if [ "$st" = "RUNNING" ]; then
      sleep 30
      for idx in $(timeout 60 srun --jobid=$j --overlap -N1 -n1 nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null); do
        setsid nohup srun --jobid=$j --overlap -N1 -n1 bash -c "cd $PWD; scripts/cardiac/experiments/explore_worker.sh $idx >> output/logs/explore_worker_${j}_$idx.log 2>&1" > /dev/null 2>&1 < /dev/null &
        echo "[$(date '+%m-%d %H:%M')] job $j: worker on gpu $idx"
        sleep 5
      done
    elif [ "$st" = "PENDING" ]; then left="$left $j"; fi
  done
  todo=$(echo $left); [ -n "$todo" ] && sleep 300
done
echo "[$(date '+%m-%d %H:%M')] done"
