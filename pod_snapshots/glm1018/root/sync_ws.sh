#!/bin/bash
# ONE serialized writer: mirror the GLM fit's resume state + irreplaceable outputs to the shared volume every 10 min.
# whole-file rsync (temp + rename), no perms/owner/times (geesefs), low IO priority, flock so syncs never overlap.
D=/workspace/lambda_OT/kvt/glm1018
R="rsync -rl --no-perms --no-owner --no-group --omit-dir-times --delete-after"
mkdir -p $D
while true; do
  if [ -e /root/STOP_SYNC ]; then echo "$(date -u +%T) stop file"; exit 0; fi
  (
    flock -n 9 || { echo "$(date -u +%T) previous sync still running"; exit 0; }
    t0=$(date +%s)
    timeout 10 stat /workspace >/dev/null || { echo "$(date -u +%T) /workspace probe FAILED"; exit 0; }
    for d in resume policy mappers runconfigs reason; do
      [ -d /root/kvt/$d ] && timeout 1500 ionice -c3 nice -n 10 $R /root/kvt/$d/ $D/$d/ || echo "$(date -u +%T) sync $d rc=$?"
    done
    timeout 300 $R /root/logs/ $D/logs/
    echo "$(date -u +%T) synced in $(( $(date +%s) - t0 ))s: $(du -sh $D/resume 2>/dev/null | cut -f1) resume"
  ) 9>/root/sync_ws.lock
  sleep 600
done
