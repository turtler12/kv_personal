#!/bin/bash
# ONE forced sync pass (same body as sync_loop.sh; waits on its flock so there is never a second writer).
M=/workspace/lambda_OT/kvt/mistral1018
R="rsync -rl --no-perms --no-owner --no-group --omit-dir-times --inplace"
exec 9>/root/m18/q/sync.lock
timeout 20 stat /workspace/lambda_OT >/dev/null 2>&1 || { echo "WORKSPACE UNREACHABLE"; exit 1; }
flock 9; t0=$(date +%s); ok=1
for d in runconfigs cache reason mappers runs plots logs q; do
  [ -d /root/m18/$d ] || continue
  timeout 3000 $R --exclude 'sync.lock' --exclude 'lock_*' /root/m18/$d/ $M/$d/ || ok=0
done
flock -u 9
echo "$(date -u +%FT%TZ) forced sync ok=$ok $(( $(date +%s) - t0 ))s" | tee -a /root/m18/logs/sync_loop.log
