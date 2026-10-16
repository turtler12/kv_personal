#!/bin/bash
# DevEval scorer loop: GPU jobs append "<job id>|<benches>|<pair>|<arm labels>" to $Q/toscore.txt (LOCAL disk). Unit of
# work = (line, sampling seed, epoch group): group "main" = every arm of the line except the "-ep1" checkpoints, group
# "e1" = the "-ep1" ones. Each loop (one per harness copy: HARNESS=...) claims the next unit under flock, in this order:
#   1. eval-set lines (bench deveval), seeds 1-2, main     2. eval-set, seeds 1-2, e1
#   3. eval-set, seeds 3-4 (and 0), main then e1          4. CV / task-split lines, seeds 1-2 only (CV is k = 2)
# and scores that unit's result files (tools/ft1015/report.py files -> kvt.gen_deveval score). A unit recorded without
# a group ("line|s<k>", older loops) covers both groups. Polls local disk only. STOPSCORE stops every loop.
Q=/root/ft1015/q
H=${HARNESS:-/root/deveval}
CV_SEEDS=${CV_SEEDS:-1}  # CV / task-split lines: sampling seeds scored (2026-10-16: CV k = 1, seed 1)
touch $Q/toscore.txt $Q/scored.txt $Q/claimed.txt
source /root/kvenv-gpu.sh
cd /opt/kv_cache
LOG=/root/ft1015/logs/scorer.log
has_e1() { case "$1" in *-ep1\ *|*-ep1) return 0;; *) return 1;; esac; }
taken() { grep -qxF -e "$1" -e "${1%|g*}" $Q/scored.txt $Q/claimed.txt; }
next_unit() {
  local pending
  pending=$(cat $Q/scored.txt $Q/claimed.txt | grep -vxF -f - $Q/toscore.txt)
  for step in "eval|1 2|main" "eval|1 2|e1" "eval|3 4 0|main" "eval|3 4 0|e1" "rest|$CV_SEEDS|main" "rest|$CV_SEEDS|e1"; do
    IFS='|' read -r pass seeds grp <<< "$step"
    while IFS= read -r l; do
      [ -z "$l" ] && continue
      if echo "$l" | grep -qE "^[^|]*\|deveval(_task_train)?\|"; then [ $pass = eval ] || continue; else [ $pass = rest ] || continue; fi
      [ $grp = e1 ] && ! has_e1 "$l" && continue
      for s in $seeds; do
        u="$l|s$s|g$grp"
        taken "$u" || { echo "$u"; return; }
      done
    done <<< "$pending"
  done
}
while [ ! -f $Q/STOPSCORE ]; do
  exec 8>$Q/score_claim.lock; flock 8
  unit=$(next_unit)
  [ -n "$unit" ] && echo "$unit" >> $Q/claimed.txt
  flock -u 8
  if [ -z "$unit" ]; then sleep 60; continue; fi
  grp=${unit##*|g}; rest=${unit%|g*}; seed=${rest##*|s}; line=${rest%|s*}
  IFS='|' read -r jid benches pair arms <<< "$line"
  sel=""
  for a in $arms; do
    case "$a" in *-ep1) [ $grp = e1 ] && sel="$sel $a";; *) [ $grp = main ] && sel="$sel $a";; esac
  done
  echo "=== $(date -u +%FT%TZ) [$H] scoring: $unit" >> $LOG
  files=""
  [ -n "$sel" ] && files=$(timeout 900 /opt/kv-venv/bin/python tools/ft1015/report.py files --benches $benches --pair $pair --arms $sel --seeds $seed 2>>$LOG)
  if [ -z "$files" ]; then
    echo "=== $(date -u +%FT%TZ) [$H] NOFILES: $unit" >> $LOG
  elif HARNESS=$H bash tools/ft1015/score_deveval.sh $files >> /root/ft1015/logs/scorer_$(basename $H).log 2>&1; then
    echo "=== $(date -u +%FT%TZ) [$H] OK: $unit" >> $LOG
  else
    echo "=== $(date -u +%FT%TZ) [$H] FAILED: $unit" >> $LOG; echo "$unit" >> $Q/score_failed.txt
  fi
  echo "$unit" >> $Q/scored.txt
done
