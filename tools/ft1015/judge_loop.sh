#!/bin/bash
# QMSum judge loop (one process): GPU jobs append "<job id>|<bench>|<pair>|<arm labels>" to $Q/tojudge.txt (LOCAL disk);
# each new line's result files (every seed) are judged with tools/qmsum_score.py --bench <bench> judge (Gemini 2.5 Flash
# via OpenRouter; the key only via the environment of this process). A judged line is recorded in $Q/judged.txt; a
# line is re-judged until no judgment is missing (qmsum_score re-asks only missing rows). STOPJUDGE stops it.
Q=/root/ft1015/q
touch $Q/tojudge.txt $Q/judged.txt
source /root/kvenv-gpu.sh
cd /opt/kv_cache
LOG=/root/ft1015/logs/judge.log
export OPENROUTER_API_KEY="$(cat /root/.openrouter_key)"
while [ ! -f $Q/STOPJUDGE ]; do
  line=$(grep -vxF -f $Q/judged.txt $Q/tojudge.txt | head -1)
  if [ -z "$line" ]; then sleep 60; continue; fi
  IFS='|' read -r jid bench pair arms <<< "$line"
  files=$(timeout 900 /opt/kv-venv/bin/python tools/ft1015/report.py files --benches $bench --pair $pair --arms $arms --seeds 0 1 2 3 4 2>>$LOG)
  echo "=== $(date -u +%FT%TZ) judging $jid: $(echo $files | wc -w) files" >> $LOG
  if [ -n "$files" ] && /opt/kv-venv/bin/python tools/qmsum_score.py --bench $bench judge --workers 16 --file $files >> $LOG 2>&1; then
    echo "=== $(date -u +%FT%TZ) OK: $line" >> $LOG; echo "$line" >> $Q/judged.txt
  else
    echo "=== $(date -u +%FT%TZ) RETRY LATER: $line" >> $LOG; sleep 120
  fi
done
