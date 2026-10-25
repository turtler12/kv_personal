#!/bin/bash
# Detach scratchpads/qwen35/<script>.sh (default s1fix_run) on GPU $1 (survives the ssh session; podrun.sh's timeout
# only bounds this launcher). Log: $KVT_HOT/<script>.log
mkdir -p "$KVT_HOT"
S=${2:-s1fix_run}
GPU=${1:-0} setsid nohup bash "scratchpads/qwen35/$S.sh" > "$KVT_HOT/$S.log" 2>&1 < /dev/null &
echo "launched pid $! log $KVT_HOT/$S.log"
