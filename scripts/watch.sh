#!/bin/bash
# LOCAL watcher (run on your machine, not the pod): every INTERVAL seconds (default 300) ssh to the pod, read
# `kvt status --json` plus GPU / disk / RAM / volume probes, and print ONE line per alert or event (stdout is meant
# for a Monitor / notification tool):
#
#   bash scripts/watch.sh <pipeline.toml on the pod, relative to the checkout> [INTERVAL] [--checkout /root/kvc]
#
# The pod address is read from ~/.config/kvt/pod_addr: one line of ssh arguments, e.g.
#   -p 22022 -i ~/.ssh/id_ed25519 root@203.0.113.7
# ALERTs: pod unreachable twice in a row; runner not running while steps are pending; a running step's heartbeat
# older than the stale limit; a GPU held by a running step idle (< 5 % util) twice in a row; new failed steps;
# disk or /dev/shm > 85 %; host RAM available < 10 %; the /workspace probe (timeout 10 stat) failing.
# EVENTs: free GPUs while steps are pending (twice in a row; may be dependency waits); step counts changed.
set -u
PIPELINE="${1:?usage: watch.sh <pipeline.toml> [INTERVAL] [--checkout DIR]}"
shift
INTERVAL=300
CHECKOUT=/root/kvc
while [ $# -gt 0 ]; do
  case "$1" in
    --checkout) CHECKOUT="$2"; shift ;;
    *) INTERVAL="$1" ;;
  esac
  shift
done
ADDR_FILE="$HOME/.config/kvt/pod_addr"
[ -s "$ADDR_FILE" ] || { echo "no pod address in $ADDR_FILE (one line of ssh arguments)" >&2; exit 2; }
read -r -a SSH_ARGS < "$ADDR_FILE"
STATE=$(mktemp -d)
trap 'rm -rf "$STATE"' EXIT

# The probe that runs on the pod (sent on stdin; one "@@<section>" header per part).
cat > "$STATE/probe.sh" <<'PROBE'
echo '@@status'; timeout 120 "$UV_PROJECT_ENVIRONMENT/bin/python" -m kvt status "$1" --json 2>/dev/null || echo '{}'
echo '@@gpu'; nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits 2>/dev/null
echo '@@ram'; free | awk '/Mem:/ {printf "%d\n", 100*$7/$2}'
echo '@@disk'; df / | awk 'NR==2 {gsub("%",""); print $5}'
echo '@@shm'; df /dev/shm | awk 'NR==2 {gsub("%",""); print $5}'
echo '@@probe'; if timeout 10 stat "$KVT_DURABLE" >/dev/null 2>&1; then echo ok; else echo fail; fi
PROBE

# Local analysis of one probe -> alert / event lines (the previous probe is kept in prev.json).
cat > "$STATE/analyze.py" <<'ANALYZE'
import json
import os
import sys

ts, state = sys.argv[1], sys.argv[2]
sec, cur = {}, None
for line in sys.stdin.read().splitlines():
    if line.startswith("@@"):
        cur = line[2:]
        sec[cur] = []
    elif cur:
        sec[cur].append(line)
prev_path = os.path.join(state, "prev.json")
try:
    with open(prev_path) as f:
        prev = json.load(f)
except (OSError, ValueError):
    prev = {}
try:
    st = json.loads("\n".join(sec.get("status", [])) or "{}")
except ValueError:
    st = {}
out = []
counts = st.get("counts", {})
pending = counts.get("pending", 0)
running = [s for s in st.get("steps", []) if s.get("status") == "running"]
if not st:
    out.append("ALERT kvt status returned nothing (runner env broken?)")
elif not st.get("runner_alive") and (pending or running):
    out.append("ALERT runner not running; pending=%d running=%d" % (pending, len(running)))
stale = st.get("stale_after_s", 300)
for s in running:
    age = s.get("heartbeat_age_s")
    if age is not None and age > stale:
        out.append("ALERT stale heartbeat %.0fs: %s %s" % (age, s.get("key"), s.get("label")))
util = {}
for line in sec.get("gpu", []):
    parts = [p.strip() for p in line.split(",")]
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        util[int(parts[0])] = int(parts[1])
held = sorted({g for s in running for g in s.get("gpus", [])})
idle_held = [g for g in held if util.get(g, 100) < 5]
if idle_held and prev.get("idle_held") == idle_held:
    out.append("ALERT GPUs %s held by running steps are idle (<5%% util) twice in a row" % idle_held)
total = st.get("gpus", {}).get("total", len(util))
free = sorted(set(range(total)) - set(held))
if free and pending and prev.get("free") == free:
    out.append("EVENT GPUs %s free while %d steps pend (dependency waits?)" % (free, pending))
if counts.get("failed", 0) > prev.get("failed", 0):
    out.append("ALERT failed steps %d -> %d" % (prev.get("failed", 0), counts["failed"]))
if counts and counts != prev.get("counts"):
    out.append("EVENT steps " + " ".join("%s=%s" % kv for kv in sorted(counts.items())))


def num(name):
    vals = sec.get(name, [])
    return int(vals[0]) if vals and vals[0].strip().isdigit() else None


ram, disk, shm = num("ram"), num("disk"), num("shm")
if ram is not None and ram < 10:
    out.append("ALERT host RAM available %d%%" % ram)
if disk is not None and disk > 85:
    out.append("ALERT disk %d%%" % disk)
if shm is not None and shm > 85:
    out.append("ALERT /dev/shm %d%%" % shm)
if (sec.get("probe") or ["fail"])[0].strip() != "ok":
    out.append("ALERT /workspace probe failed (timeout 10 stat)")
for a in out:
    print("%s %s" % (ts, a), flush=True)
with open(prev_path, "w") as f:
    json.dump({"idle_held": idle_held, "free": free, "failed": counts.get("failed", 0), "counts": counts}, f)
ANALYZE

remote() {
  timeout 240 ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 \
    "${SSH_ARGS[@]}" "cd '$CHECKOUT' && source scripts/env.sh >/dev/null 2>&1 && bash -s -- '$PIPELINE'" \
    < "$STATE/probe.sh"
}

fails=0
while true; do
  ts=$(date -u +%H:%MZ)
  out=$(remote 2>/dev/null)
  if [ -z "$out" ]; then
    fails=$((fails + 1))
    [ $fails -ge 2 ] && echo "$ts ALERT pod unreachable ($fails checks in a row)"
  else
    fails=0
    printf '%s\n' "$out" | python3 "$STATE/analyze.py" "$ts" "$STATE"
  fi
  sleep "$INTERVAL"
done
