#!/bin/bash
# LOCAL watcher (this machine): every 300 s check the pod; print ONE line per event (stdout = Monitor events):
# ALERTs: unreachable twice in a row, GPUs idle while a job runs, no progress of the CURRENT job's log >= 15 min,
# host RAM available < 10%, disk / shm > 85%. EVENTs: queue job start / end (worker_big.log tail changes).
H=$(dirname "$0"); last_sig=""; last_change=$(date +%s); fails=0; idle=0; last_w=""
while true; do
  out=$("$H/pod.sh" 'w=$(tail -n1 /root/m18/q/worker_big.log 2>/dev/null); running=0; job=none; \
    case "$w" in *" start "*) running=1; job=${w##* start };; esac; \
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | awk "{s+=\$1} END {print s+0}"); \
    sig=$( { stat -c %s /root/m18/logs/$job.log; tail -c 300 /root/m18/logs/$job.log; } 2>/dev/null | md5sum | cut -c1-8); \
    ram=$(free | awk "/Mem:/ {printf \"%d\", 100*\$7/\$2}"); disk=$(df / | awk "NR==2 {print \$5}" | tr -d %); \
    shm=$(df /dev/shm | awk "NR==2 {print \$5}" | tr -d %); echo "$running $util $sig $ram $disk $shm $job|$w"' 2>/dev/null)
  now=$(date +%s); ts=$(date -u +%H:%MZ)
  if [ -z "$out" ]; then fails=$((fails+1)); [ $fails -ge 2 ] && echo "$ts ALERT pod unreachable (${fails} checks in a row)"; sleep 300; continue; fi
  fails=0; w=${out#*|}; set -- ${out%%|*}; running=$1; util=$2; sig=$3; ram=$4; disk=$5; shm=$6; job=$7
  [ "$w" != "$last_w" ] && { [ -n "$last_w" ] && echo "$ts EVENT worker_big: $w"; last_w=$w; }
  [ "$sig" != "$last_sig" ] && { last_sig=$sig; last_change=$now; }
  if [ "$running" -gt 0 ] && [ "${util:-0}" -lt 5 ]; then idle=$((idle+1)); else idle=0; fi
  [ $idle -ge 2 ] && echo "$ts ALERT GPUs idle (util sum ${util}%) while $job runs"
  [ "$running" -gt 0 ] && [ $((now - last_change)) -ge 900 ] && echo "$ts ALERT no progress in $job.log for $(( (now-last_change)/60 )) min"
  [ "$running" -eq 0 ] && echo "$ts EVENT no job running (queue idle or between jobs; util ${util}%)"
  [ "$ram" -lt 10 ] && echo "$ts ALERT host RAM available ${ram}%"
  [ "$disk" -gt 85 ] && echo "$ts ALERT disk ${disk}%"
  [ "$shm" -gt 85 ] && echo "$ts ALERT /dev/shm ${shm}%"
  sleep 300
done
