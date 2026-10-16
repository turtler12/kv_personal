#!/bin/bash
# Restart the scorer loops with the current scorer_loop.sh: STOPSCORE, wait until every loop has exited (after its
# current unit), then one loop per harness given as arguments (default: /root/deveval + the validated copies c1-c3).
Q=/root/ft1015/q
touch $Q/STOPSCORE
while pgrep -f "tools/ft1015/scorer_loop.sh" > /dev/null; do sleep 15; done
rm -f $Q/STOPSCORE
cd /opt/kv_cache
HS=${*:-/root/deveval /root/deveval_c1 /root/deveval_c2 /root/deveval_c3}
for H in $HS; do
  HARNESS=$H WORKERS=${WORKERS:-12} setsid nohup bash tools/ft1015/scorer_loop.sh > /root/ft1015/logs/scorer_loop_$(basename $H).out 2>&1 < /dev/null &
  sleep 3
done
echo "$(date -u +%FT%TZ) restarted scorer loops on $HS" >> $Q/relaunch.log
