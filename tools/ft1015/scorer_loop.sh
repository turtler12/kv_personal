#!/bin/bash
# DevEval scorer loop (one process): GPU jobs append "<job id>|<benches>|<pair>|<arm prefixes>" to $Q/toscore.txt (LOCAL disk);
# this loop scores each new line's result files (tools/ft1015/report.py files -> kvt.gen_deveval score, serialised).
# Polls local disk only. STOPSCORE stops it.
Q=/root/ft1015/q
touch $Q/toscore.txt $Q/scored.txt
source /root/kvenv-gpu.sh
cd /opt/kv_cache
while [ ! -f $Q/STOPSCORE ]; do
  line=$(grep -vxF -f $Q/scored.txt $Q/toscore.txt | head -1)
  if [ -z "$line" ]; then sleep 60; continue; fi
  IFS='|' read -r jid benches pair arms <<< "$line"
  echo "=== $(date -u +%FT%TZ) scoring: $line" >> /root/ft1015/logs/scorer.log
  files=$(timeout 900 /opt/kv-venv/bin/python tools/ft1015/report.py files --benches $benches --pair $pair --arms $arms --seeds 0 1 2 3 4 2>>/root/ft1015/logs/scorer.log)
  if [ -n "$files" ] && bash tools/ft1015/score_deveval.sh $files >> /root/ft1015/logs/scorer.log 2>&1; then
    echo "=== $(date -u +%FT%TZ) OK: $line" >> /root/ft1015/logs/scorer.log
  else
    echo "=== $(date -u +%FT%TZ) FAILED: $line" >> /root/ft1015/logs/scorer.log; echo "$line" >> $Q/score_failed.txt
  fi
  echo "$line" >> $Q/scored.txt
done
