#!/bin/bash
# DevEval scorer loop: GPU jobs append "<job id>|<benches>|<pair>|<arm prefixes>" to $Q/toscore.txt (LOCAL disk); each
# loop (one per harness copy: HARNESS=...) claims the next unclaimed line under flock and scores its result files
# (tools/ft1015/report.py files -> kvt.gen_deveval score). Polls local disk only. STOPSCORE stops every loop.
Q=/root/ft1015/q
H=${HARNESS:-/root/deveval}
touch $Q/toscore.txt $Q/scored.txt $Q/claimed.txt
source /root/kvenv-gpu.sh
cd /opt/kv_cache
LOG=/root/ft1015/logs/scorer.log
while [ ! -f $Q/STOPSCORE ]; do
  exec 8>$Q/score_claim.lock; flock 8
  # eval-set lines first (the report's tables), then the CV / task-split lines
  line=$(cat $Q/scored.txt $Q/claimed.txt | grep -vxF -f - $Q/toscore.txt | grep -E "^[^|]*\|deveval\|" | head -1)
  [ -z "$line" ] && line=$(cat $Q/scored.txt $Q/claimed.txt | grep -vxF -f - $Q/toscore.txt | head -1)
  [ -n "$line" ] && echo "$line" >> $Q/claimed.txt
  flock -u 8
  if [ -z "$line" ]; then sleep 60; continue; fi
  IFS='|' read -r jid benches pair arms <<< "$line"
  echo "=== $(date -u +%FT%TZ) [$H] scoring: $line" >> $LOG
  files=$(timeout 900 /opt/kv-venv/bin/python tools/ft1015/report.py files --benches $benches --pair $pair --arms $arms --seeds 0 1 2 3 4 2>>$LOG)
  if [ -n "$files" ] && HARNESS=$H bash tools/ft1015/score_deveval.sh $files >> /root/ft1015/logs/scorer_$(basename $H).log 2>&1; then
    echo "=== $(date -u +%FT%TZ) [$H] OK: $line" >> $LOG
  else
    echo "=== $(date -u +%FT%TZ) [$H] FAILED: $line" >> $LOG; echo "$line" >> $Q/score_failed.txt
  fi
  echo "$line" >> $Q/scored.txt
done
