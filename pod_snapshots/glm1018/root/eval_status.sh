#!/bin/bash
# one line: current mapped-eval bench, rows done (main + retry files), growth since last check, GPU memory/util
S=/root/eval_status.prev
b=$(grep -a "^== " /root/logs/evals_after_fit.log /root/logs/overnight.log 2>/dev/null | tail -n 1 | awk '{print $2}')
b=${b:-deveval_think}
n=$(cat /root/kvt/reason/$b/glm4.7-flash-to-glm5.3/*rc-0d2800dd76de*.jsonl 2>/dev/null | grep -c '"id"')
prev=$(grep "^$b " $S 2>/dev/null | awk '{print $2}'); prev=${prev:-0}
pt=$(grep "^$b " $S 2>/dev/null | awk '{print $3}'); now=$(date +%s); pt=${pt:-$now}
if [ "$n" -gt "$prev" ]; then echo "$b $n $now" > $S; st="OK +$((n-prev))"; else st="no growth for $(( (now-pt)/60 )) min"; [ $(( now-pt )) -gt 1200 ] && st="STALL? $st"; fi
alive=$(ps -eo args | grep -c "[k]vt.reason --bench")
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr '\n' ',' | sed 's/,$//')
mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{printf "%d,", $1/1024}' | sed 's/,$//')
last=$(grep -a "EVAL_OK\|EVAL_FAIL\|DECISION\|OVERNIGHT\|SCORE_DONE" /root/logs/evals_after_fit.log /root/logs/score_after_evals.log /root/logs/overnight.log 2>/dev/null | tail -n 1 | sed 's#.*/##' | cut -c1-80)
echo "$(date -u +%H:%M) [$st] $b rows=$n reason_procs=$alive util=[$util] memGiB=[$mem] | last: $last"
