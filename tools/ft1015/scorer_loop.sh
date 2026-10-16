#!/bin/bash
# DevEval scorer loop: GPU jobs append "<job id>|<benches>|<pair>|<arm prefixes>" to $Q/toscore.txt (LOCAL disk). The
# unit of work is (line, sampling seed): each loop (one per harness copy: HARNESS=...) claims the next unclaimed unit
# under flock -- eval-set lines first, then CV / task-split lines -- and scores that seed's result files
# (tools/ft1015/report.py files -> kvt.gen_deveval score). A line scored as a whole (older loops) counts for every seed.
# Polls local disk only. STOPSCORE stops every loop after its current unit.
Q=/root/ft1015/q
H=${HARNESS:-/root/deveval}
SEEDS="1 2 3 4 0"
touch $Q/toscore.txt $Q/scored.txt $Q/claimed.txt
source /root/kvenv-gpu.sh
cd /opt/kv_cache
LOG=/root/ft1015/logs/scorer.log
next_unit() {  # first unclaimed (line, seed): eval-set lines first; within them seeds 1-2 of every line before 3-4
  local pending
  pending=$(cat $Q/scored.txt $Q/claimed.txt | grep -vxF -f - $Q/toscore.txt)
  for pass in eval rest; do
    for group in "1 2" "3 4 0"; do
      while IFS= read -r l; do
        [ -z "$l" ] && continue
        if [ $pass = eval ]; then echo "$l" | grep -qE "^[^|]*\|deveval\|" || continue; fi
        for s in $group; do
          u="$l|s$s"
          grep -qxF "$u" $Q/scored.txt $Q/claimed.txt || { echo "$u"; return; }
        done
      done <<< "$pending"
    done
  done
}
while [ ! -f $Q/STOPSCORE ]; do
  exec 8>$Q/score_claim.lock; flock 8
  unit=$(next_unit)
  [ -n "$unit" ] && echo "$unit" >> $Q/claimed.txt
  flock -u 8
  if [ -z "$unit" ]; then sleep 60; continue; fi
  line=${unit%|s*}; seed=${unit##*|s}
  IFS='|' read -r jid benches pair arms <<< "$line"
  echo "=== $(date -u +%FT%TZ) [$H] scoring: $unit" >> $LOG
  files=$(timeout 900 /opt/kv-venv/bin/python tools/ft1015/report.py files --benches $benches --pair $pair --arms $arms --seeds $seed 2>>$LOG)
  if [ -z "$files" ]; then
    echo "=== $(date -u +%FT%TZ) [$H] NOFILES: $unit" >> $LOG
  elif HARNESS=$H bash tools/ft1015/score_deveval.sh $files >> /root/ft1015/logs/scorer_$(basename $H).log 2>&1; then
    echo "=== $(date -u +%FT%TZ) [$H] OK: $unit" >> $LOG
  else
    echo "=== $(date -u +%FT%TZ) [$H] FAILED: $unit" >> $LOG; echo "$unit" >> $Q/score_failed.txt
  fi
  echo "$unit" >> $Q/scored.txt
  # a line is complete when all its seeds are: record the whole line too
  done_all=1; for s in $SEEDS; do grep -qxF "$line|s$s" $Q/scored.txt || done_all=0; done
  [ $done_all = 1 ] && { echo "$line" >> $Q/scored.txt; echo "=== $(date -u +%FT%TZ) LINE DONE: $line" >> $LOG; }
done
