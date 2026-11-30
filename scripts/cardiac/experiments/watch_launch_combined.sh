#!/usr/bin/env bash
# Wait until pretrain_CAMUS_cap512 has exited on nodemm05 (job 1127572), then start the combined
# resize128 + cap512 pretraining on that GPU (GPU 3).
cd /home/infres/qvu-26/workspace/pix2rep-v2
while true; do
  n=$(timeout 60 srun --jobid=1127572 --overlap -N1 -n1 bash -c 'ps -eo args | grep -c "[e]xp_name pretrain_CAMUS_cap512"' 2>/dev/null | tail -1)
  [ "$n" = "0" ] && break
  sleep 60
done
echo "[$(date)] cap512 exited, launching combined"
exec srun --jobid=1127572 --overlap -N1 -n1 scripts/cardiac/experiments/launch_pre.sh 3 pretrain_CAMUS_resize128_cap512 new -- \
  data.camus.resize_to=128 pretraining.backbone.params.max_channels=512 pretraining.backbone.params.out_channels_repr=512
