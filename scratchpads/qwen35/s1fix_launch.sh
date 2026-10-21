#!/bin/bash
# Detach s1fix_run.sh (survives the ssh session; podrun.sh's timeout only bounds this launcher). Log: $KVT_HOT/s1fix.log
mkdir -p "$KVT_HOT"
GPU=${1:-0} setsid nohup bash scratchpads/qwen35/s1fix_run.sh > "$KVT_HOT/s1fix.log" 2>&1 < /dev/null &
echo "launched pid $! log $KVT_HOT/s1fix.log"
