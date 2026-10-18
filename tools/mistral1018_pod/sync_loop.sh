#!/bin/bash
# ONE serialized writer: mirror the local 1018-Mistral state -> /workspace/lambda_OT/kvt/mistral1018 every $1 s (default
# 600): results (cache, reason incl. scores), run configs, mapper store (mapper files, selection/config json, _base_cache,
# _resume = the stage-2 crash-resume state), runs, plots, logs, queue files. Whole-file copies (rsync --inplace); never
# reads /workspace->/workspace; geesefs probed with timeout first. Stop: touch /root/m18/q/STOP_SYNC.
EVERY=${1:-600}; M=/workspace/lambda_OT/kvt/mistral1018
R="rsync -rl --no-perms --no-owner --no-group --omit-dir-times --inplace"
mkdir -p /root/m18/q; exec 9>/root/m18/q/sync.lock
while true; do
  [ -f /root/m18/q/STOP_SYNC ] && exit 0
  if timeout 20 stat /workspace/lambda_OT >/dev/null 2>&1; then
    flock 9
    t0=$(date +%s); ok=1
    timeout 20 mkdir -p $M || ok=0
    for d in runconfigs cache reason mappers runs plots logs q; do
      [ -d /root/m18/$d ] || continue
      timeout 3000 $R --exclude 'sync.lock' --exclude 'lock_*' /root/m18/$d/ $M/$d/ || ok=0
    done
    flock -u 9
    echo "$(date -u +%FT%TZ) sync ok=$ok $(( $(date +%s) - t0 ))s" >> /root/m18/logs/sync_loop.log
  else
    echo "$(date -u +%FT%TZ) WORKSPACE UNREACHABLE (stat timed out)" >> /root/m18/logs/sync_loop.log
  fi
  sleep $EVERY
done
