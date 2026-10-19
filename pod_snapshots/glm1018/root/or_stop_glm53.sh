#!/bin/bash
# stop the first GLM-5.3 driver (/root/or_glm53.sh, Z.AI only) and its children: its whole session
SID=$(ps -eo sid,args | awk '/bash \/root\/or_glm53.sh/ && !/awk/ {print $1; exit}')
[ -n "$SID" ] && { pkill -TERM -s "$SID"; echo "stopped session $SID"; } || echo "no or_glm53 session"
sleep 3; ps -eo sid,args | awk '/or_native.py/ && !/awk/' | cut -c1-150
ls /root/kvt/or_policy/glm5.3 | grep -c "json$"
