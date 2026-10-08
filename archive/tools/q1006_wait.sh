#!/usr/bin/env bash
# Run on ORCD: wait until every given job id is in q1006/done.txt, or any job finishing after the
# waiter started fails (rc != 0), or 4 h pass; then print runner state + sweep1006 summary.
# usage: tools/q1006_wait.sh <job-id> [<job-id> ...]
eval "$(ssh-agent -s)" >/dev/null && ssh-add ~/.ssh/id_ed25519_github >/dev/null 2>&1
NODE=${KVT_NODE:-ubuntu@192.222.54.176}; Q=/lambda/nfs/OT/kvt/q1006
SSH="ssh -A -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 $NODE"
n0=$($SSH "wc -l < $Q/done.txt" 2>/dev/null || echo 0)
reason="timeout(4h)"
for i in $(seq 1 240); do
  done_txt=$($SSH "cat $Q/done.txt" 2>/dev/null) || { sleep 60; continue; }
  new=$(printf '%s\n' "$done_txt" | tail -n +$((n0 + 1)))
  if printf '%s\n' "$new" | awk -F'\t' 'NF>=2 && $2!="0" && $2!="cancelled"{f=1} END{exit !f}'; then
    reason="FAILURE"; break; fi
  missing=0; for id in "$@"; do printf '%s\n' "$done_txt" | cut -f1 | grep -qxF "$id" || missing=1; done
  [ $missing -eq 0 ] && { reason="targets done"; break; }
  sleep 60
done
echo "=== waiter exit: $reason after ~${i} min ==="
$SSH "echo '--- done since waiter start ---'; tail -n +$((n0 + 1)) $Q/done.txt; echo '--- current ---'; cat $Q/current 2>/dev/null || echo idle;
      source /lambda/nfs/OT/kvenv.sh; cd ~/kv_cache; uv run -q --project research/kv-transfer python tools/sweep1006.py summary --pair 1.7B-4B 2>&1 | tail -60"
ssh-agent -k >/dev/null 2>&1
