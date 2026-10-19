#!/bin/bash
# stop the GLM-4.7 download session (user switched the receiver to GLM-5.3)
SID=$(ps -eo sid,args | awk '/bash \/root\/dl_weights.sh/ && !/awk/ {print $1; exit}')
[ -n "$SID" ] && { pkill -TERM -s "$SID"; echo "killed session $SID"; } || echo "no dl session"
sleep 3; ps -eo sid,args | awk '/hf download/ && !/awk/' | head -3
