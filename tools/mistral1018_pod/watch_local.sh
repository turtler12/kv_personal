#!/bin/bash
# LOCAL watcher (this machine): every 300 s check the pod; print ONE line per ALERT (stdout = Monitor events):
# unreachable, GPUs idle while a job runs, no log progress >= 15 min, host RAM available < 10%, disk / shm > 85%.
H=$(dirname "$0"); last_sig=""; last_change=$(date +%s); fails=0; idle=0
while true; do
  out=$("$H/pod.sh" 'running=$(tail -n1 /root/m18/q/worker_*.log 2>/dev/null | grep -c " start "); \
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | awk "{s+=\$1} END {print s+0}"); \
    sig=$(ls -t /root/m18/logs/*.log 2>/dev/null | head -n 3 | xargs -r tail -c 300 2>/dev/null | md5sum | cut -c1-8); \
    ram=$(free | awk "/Mem:/ {printf \"%d\", 100*\$7/\$2}"); disk=$(df / | awk "NR==2 {print \$5}" | tr -d %); \
    shm=$(df /dev/shm | awk "NR==2 {print \$5}" | tr -d %); echo "$running $util $sig $ram $disk $shm"' 2>/dev/null)
  now=$(date +%s); ts=$(date -u +%H:%MZ)
  if [ -z "$out" ]; then fails=$((fails+1)); [ $fails -ge 2 ] && echo "$ts ALERT pod unreachable (${fails} checks)"; sleep 300; continue; fi
  fails=0; set -- $out; running=$1; util=$2; sig=$3; ram=$4; disk=$5; shm=$6
  [ "$sig" != "$last_sig" ] && { last_sig=$sig; last_change=$now; }
  if [ "$running" -gt 0 ] && [ "${util:-0}" -lt 5 ]; then idle=$((idle+1)); else idle=0; fi
  [ $idle -ge 2 ] && echo "$ts ALERT GPUs idle (util sum ${util}%) while a job runs"
  [ "$running" -gt 0 ] && [ $((now - last_change)) -ge 900 ] && echo "$ts ALERT no log progress for $(( (now-last_change)/60 )) min"
  [ "$ram" -lt 10 ] && echo "$ts ALERT host RAM available ${ram}%"
  [ "$disk" -gt 85 ] && echo "$ts ALERT disk ${disk}%"
  [ "$shm" -gt 85 ] && echo "$ts ALERT /dev/shm ${shm}%"
  sleep 300
done
