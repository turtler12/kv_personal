#!/bin/bash
SID=$(ps -eo sid,args | awk '/bash \/root\/debug_run.sh/ && !/awk/ {print $1; exit}')
[ -n "$SID" ] && { pkill -TERM -s "$SID"; echo "stopped $SID"; }
sleep 15; nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr "\n" " "
