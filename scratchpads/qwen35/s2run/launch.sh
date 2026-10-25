#!/bin/bash
# Detach a Q35-S2RUN job on the pod (from the podrun.sh sync dir, its env): launch.sh <logname> <cmd...>
# GPU = $GPU (default 0). Log: $KVT_HOT/<logname>.log
mkdir -p "$KVT_HOT"
NAME=$1; shift
CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONUNBUFFERED=1 setsid nohup "$@" > "$KVT_HOT/$NAME.log" 2>&1 < /dev/null &
echo "launched pid $! log $KVT_HOT/$NAME.log GPU ${GPU:-0}"
