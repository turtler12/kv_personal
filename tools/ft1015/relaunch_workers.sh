#!/bin/bash
# Relaunch every ft1015 worker with the current worker.sh: STOP<G>, wait until that worker exits (after its current
# job), relaunch. Runs detached; one background waiter per GPU.
Q=/root/ft1015/q
for G in "$@"; do
  (
    touch $Q/STOP$G
    while pgrep -f "tools/ft1015/worker.sh $G\$" > /dev/null; do sleep 20; done
    rm -f $Q/STOP$G
    MIN_FREE_MB=${MIN_FREE_MB:-120000} setsid nohup bash /opt/kv_cache/tools/ft1015/worker.sh $G > /root/ft1015/worker_launch$G.out 2>&1 < /dev/null &
    echo "$(date -u +%FT%TZ) relaunched worker $G" >> $Q/relaunch.log
  ) &
done
