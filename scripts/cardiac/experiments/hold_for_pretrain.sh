#!/usr/bin/env bash
# EXPLORATORY: hold unclaimed explore / acdc tasks (create their lock dirs, list in output/locks/held_for_pretrain.txt)
# until the autopilot log $1 shows a new "resuming"/"starting" line, then release them (rmdir).
cd /home/infres/qvu-26/workspace/pix2rep-v2
AP=$1; H=output/locks/held_for_pretrain.txt; : > $H
n0=$(grep -c "resuming\|starting" $AP)
for q in explore acdc; do f=output/explore_tasks.txt; [ $q = acdc ] && f=output/acdc/tasks.txt
  for n in $(seq 1 $(wc -l < $f)); do mkdir output/locks/$q/task_$n 2>/dev/null && echo "$q/task_$n" >> $H; done; done
echo "[$(date '+%m-%d %H:%M')] held $(wc -l < $H) tasks"
until [ "$(grep -c "resuming\|starting" $AP)" -gt "$n0" ]; do sleep 30; done
while read -r t; do rmdir output/locks/$t; done < $H
echo "[$(date '+%m-%d %H:%M')] autopilot resumed; released $(wc -l < $H) tasks"
