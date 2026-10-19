#!/bin/bash
# stop every running DevEval build, then run exactly one from a clean venv
for SID in $(ps -eo sid,args | awk '/bash \/root\/build_deveval.sh/ && !/awk/ {print $1}' | sort -u); do pkill -TERM -s "$SID"; done
sleep 3
echo "running builds after kill: $(ps -eo args | grep -c '[b]uild_deveval')"
rm -rf /root/deveval-venv
setsid nohup bash /root/build_deveval.sh > /root/logs/build_deveval3.log 2>&1 < /dev/null &
