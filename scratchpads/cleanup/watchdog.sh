#!/bin/bash
# Overnight watchdog status (lead VM): one compact report for the lead's 10-min check.
#   - newest workflow run: per-agent transcript age (STALE if no write for > STALE_MIN minutes) + journal tail
#   - pod: reachable?, GPU util/mem, python processes under /root/kvc-test with elapsed time
#   - lead VM disk, UTC / Pacific time
STALE_MIN=${STALE_MIN:-30}
PROJ=/home/xiaoqingsun004/.claude/projects/-home-xiaoqingsun004
now=$(date +%s)
echo "== $(date -u +%H:%MZ) / $(TZ=America/Los_Angeles date +%H:%M) PT"
for WF in $(ls -td "$PROJ"/*/subagents/workflows/wf_* 2> /dev/null | head -n "${RUNS:-2}"); do
  echo " run $(basename "$WF")"
  done_ids=$(grep -o '"type":"\(completed\|result\|finished\)"[^}]*"agentId":"[^"]*"' "$WF/journal.jsonl" 2> /dev/null | grep -o 'agentId":"[^"]*' | cut -d'"' -f3)
  for m in "$WF"/agent-*.meta.json; do
    [ -e "$m" ] || continue
    id=$(basename "$m" .meta.json); id=${id#agent-}
    label=$(grep -o '"description":"[^"]*' "$m" | cut -d'"' -f4)
    j="$WF/agent-$id.jsonl"
    age=$(( (now - $(stat -c %Y "$j" 2> /dev/null || stat -c %Y "$m")) / 60 ))
    st=""; echo "$done_ids" | grep -q "$id" && st=" done"
    [ -z "$st" ] && [ $age -gt $STALE_MIN ] && st=" STALE"
    printf '  %-22s %4d min since write%s\n' "$label" "$age" "$st"
  done
  echo "  journal: $(tail -n 1 "$WF/journal.jsonl" | cut -c1-140)"
done
timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15 -p 13947 -i ~/.ssh/id_ed25519 root@213.181.111.152 \
  'nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; ps -eo etimes,args | awk "/kvc-test|kvt perf|pytest/ && !/awk/ && !/_inductor|compile_worker/ {printf \"  %5d min  %s\n\", \$1/60, substr(\$0, index(\$0,\$2), 110)}" | head -n 8' \
  2> /dev/null | sed 's/^/  pod: /' || echo "  pod: UNREACHABLE"
timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15 -p 13576 -i ~/.ssh/id_ed25519 root@212.247.220.135 \
  'cd /root/kvc && source scripts/env.sh >/dev/null && python -m kvt status configs/pipelines/ladder-qwen1.7b.toml 2>&1 | head -n 3; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader | tr "\n" " "' \
  2> /dev/null | sed 's/^/  ladder: /' || echo "  ladder pod: UNREACHABLE"
echo "  disk: $(df -h / | awk 'NR==2 {print $4 " free"}')"
