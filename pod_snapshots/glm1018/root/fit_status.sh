#!/bin/bash
# one-line fit status for the 5-min watcher: progress (log + stage-2 resume state), errors, stall, GPU util
L=/root/logs/fit_glm5.log; A=/root/logs/fit_autorestart.log
S=$(ls /root/kvt/resume/glm4.7-flash-to-glm5.3/glm5_stage2-*/state.json 2>/dev/null | head -1)
now=$(date +%s)
age=$(( now - $(stat -c %Y $L 2>/dev/null || echo $now) ))
[ -n "$S" ] && sage=$(( now - $(stat -c %Y $S) )) && [ $sage -lt $age ] && age=$sage
att=$(grep -c "=== fit attempt" $A 2>/dev/null)
prog=$(grep -a "\[glm5-map\]" $L 2>/dev/null | tail -1 | tr -d '\r' | cut -c1-120)
s2=""
[ -n "$S" ] && s2=$(python3 -c "
import json,sys
m=json.load(open('$S'))['entries']['stage2_meta']; t=m['tracker']
h=' '.join(f'{s}:{float.fromhex(v):.3f}' for s,v in m['history'][-4:])
print(f\"stage2 step={m['step']} heldoutKL[{h}] best={float.fromhex(t['best']):.3f}@{t['best_step']} bad={t['bad']}\")" 2>/dev/null)
err=$(grep -ac "Traceback\|Error\|illegal memory\|OutOfMemory" $L 2>/dev/null)
lasterr=$(grep -a "Error\|illegal memory" $L 2>/dev/null | tail -1 | cut -c1-140)
rc=$(grep -a "FIT_RC=\|GAVE UP\|gave up\|all attempts\|early stop" $A $L 2>/dev/null | tail -1 | cut -c1-100)
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr '\n' ',' | sed 's/,$//')
alive=$(ps -eo args | grep -c "[k]vt --device cuda:0 learn")
st="OK"; [ "$alive" = 0 ] && st="NOT-RUNNING"; [ $age -gt 2400 ] && st="STALL?(no update ${age}s)"
echo "$(date -u +%H:%M) [$st] attempt=$att alive=$alive errs=$err util=[$util] | ${s2:-$prog} ${lasterr:+| lasterr: $lasterr} ${rc:+| $rc}"
