#!/bin/bash
# restart the two WAITING scripts with the fixed result-file pattern (both are still in their until-loops)
for s in score_after_evals.sh overnight.sh; do
  SID=$(ps -eo sid,args | awk -v p="bash /root/$s" 'index($0,p) && !/awk/ {print $1; exit}')
  [ -n "$SID" ] && { pkill -TERM -s "$SID"; echo "stopped $s"; }
done
sleep 1
setsid nohup bash /root/score_after_evals.sh > /root/logs/score_after_evals.log 2>&1 < /dev/null &
setsid nohup bash /root/overnight.sh > /root/logs/overnight.log 2>&1 < /dev/null &
sleep 1; ps -eo pid,args | grep -E "[s]core_after|[o]vernight.sh|[e]vals_after"
