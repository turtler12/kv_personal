#!/bin/bash
# Overnight watchdog status (lead VM): one compact report for the lead's 10-min check.
#   - newest workflow run: per-agent transcript age (STALE if no write for > STALE_MIN minutes) + journal tail
#   - pod: reachable?, GPU util/mem, python processes under /root/kvc-test with elapsed time
#   - lead VM disk, UTC / Pacific time
STALE_MIN=${STALE_MIN:-30}
PROJ=/home/xiaoqingsun004/.claude/projects/-home-xiaoqingsun004
now=$(date +%s)
echo "== $(date -u +%H:%MZ) / $(TZ=America/Los_Angeles date +%H:%M) PT"
for RUN in $(ls -td "$PROJ"/*/subagents/workflows/wf_* 2> /dev/null | xargs -n1 basename | awk '!seen[$0]++' | head -n "${RUNS:-2}"); do
  # One run can have transcript dirs under several session dirs (e.g. after /branch): merge them, newest write wins.
  DIRS=$(ls -d "$PROJ"/*/subagents/workflows/"$RUN")
  echo " run $RUN"
  done_ids=$(cat $(for d in $DIRS; do echo "$d/journal.jsonl"; done) 2> /dev/null | grep -o '"type":"result"[^}]*"agentId":"[^"]*"' | grep -o 'agentId":"[^"]*' | cut -d'"' -f3)
  for id in $(for d in $DIRS; do ls "$d" 2> /dev/null; done | grep -o '^agent-[a-z0-9]*' | sort -u | sed 's/^agent-//'); do
    newest=$(for d in $DIRS; do stat -c %Y "$d/agent-$id.jsonl" "$d/agent-$id.meta.json" 2> /dev/null; done | sort -n | tail -n 1)
    label=$(cat $(for d in $DIRS; do echo "$d/agent-$id.meta.json"; done) 2> /dev/null | grep -o '"description":"[^"]*' | head -n 1 | cut -d'"' -f4)
    age=$(( (now - newest) / 60 ))
    st=""; echo "$done_ids" | grep -q "$id" && st=" done"
    [ -z "$st" ] && [ $age -gt $STALE_MIN ] && st=" STALE"
    printf '  %-22s %4d min since write%s\n' "${label:-$id}" "$age" "$st"
  done
done
timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15 -p 13947 -i ~/.ssh/id_ed25519 root@213.181.111.152 \
  'nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; ps -eo etimes,args | awk "/kvc-test|kvt perf|pytest/ && !/awk/ && !/_inductor|compile_worker/ {printf \"  %5d min  %s\n\", \$1/60, substr(\$0, index(\$0,\$2), 110)}" | head -n 8' \
  2> /dev/null | sed 's/^/  pod: /' || echo "  pod: UNREACHABLE"
timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15 -p 13576 -i ~/.ssh/id_ed25519 root@212.247.220.135 \
  'cd /root/kvc && source scripts/env.sh >/dev/null && python -m kvt status configs/pipelines/ladder-qwen1.7b.toml 2>&1 | head -n 3; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader | tr "\n" " "' \
  2> /dev/null | sed 's/^/  ladder: /' || echo "  ladder pod: UNREACHABLE"
timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15 -p 45840 -i ~/.ssh/id_ed25519 root@91.199.227.82 \
  'nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | tr "\n" " "; tail -n 1 /root/weights.log 2>/dev/null; cd /root/kvc 2>/dev/null && source scripts/env.sh >/dev/null 2>&1 && for p in configs/pipelines/mistral.toml; do [ -f $KVT_HOT/_hot/ledger.sqlite ] && python -m kvt status $p 2>&1 | head -n 2; done' \
  2> /dev/null | sed 's/^/  b300: /' || echo "  b300 pod: UNREACHABLE"
echo "  disk: $(df -h / | awk 'NR==2 {print $4 " free"}')"
