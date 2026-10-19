#!/bin/bash
SID=$(ps -eo sid,args | awk '/bash \/root\/control2.sh/ && !/awk/ {print $1; exit}')
[ -n "$SID" ] && { pkill -TERM -s "$SID"; echo "stopped $SID"; }
sleep 20; nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr "\n" " "
