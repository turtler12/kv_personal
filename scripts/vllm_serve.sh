#!/bin/bash
# The long-lived vLLM server of a configs/vllm.toml entry (backend "vllm:<server>"), on the pod from a kvt checkout:
#   scripts/vllm_serve.sh start <server>    # once per pod session; returns when /health answers (log: <run dir>/server.log)
#   scripts/vllm_serve.sh status <server>   # health + served.json
#   scripts/vllm_serve.sh stop <server>
# Before the first start of a receiver: python -m kvt.gen.vllm heads --model <receiver> (needs its real weights).
set -uo pipefail
CMD=${1:?start|status|stop}; NAME=${2:?server name}
cd "$(dirname "$0")/.."
KVT=${KVT_PY:-/root/kvt/_hot/venv/bin/python}
VLLM_ENV=${VLLM_ENV:-/root/venv-vllm}
export KVT_HOT=${KVT_HOT:-/root/kvt}
source scripts/env.sh >/dev/null
RUN=${KVT_VLLM_RUN:-/dev/shm/kvt_vllm}/$NAME
read -r PORT START_MIN < <($KVT -c "from kvt.config.load import load_vllm_servers as l; s = l()['$NAME']; print(s.port, s.start_minutes)") || exit 2
TRIES=$(python3 -c "import math; print(math.ceil($START_MIN * 12))")
pid() { python3 -c "import json; print(json.load(open('$RUN/served.json'))['pid'])" 2>/dev/null; }
healthy() { curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null; }
case "$CMD" in
  start)
    if healthy; then echo "$NAME already up on :$PORT (pid $(pid))"; exit 0; fi
    ARGS=$($KVT -m kvt.gen.vllm serve-args "$NAME") || exit 2
    mkdir -p "$RUN"; rm -f "$RUN/served.json"   # a dead server's pid must not read as this one's
    (source "$VLLM_ENV/env.sh" >/dev/null; eval setsid nohup "$VLLM_ENV/bin/python" kvt_vllm/serve.py $ARGS \
       > "$RUN/server.log" 2>&1 < /dev/null &)
    echo "starting $NAME on :$PORT (log $RUN/server.log)"
    for i in $(seq "$TRIES"); do   # weights + CUDA graphs + kernel tuning: ~5-8 min warm, longer cold
      healthy && { echo "$NAME up after $((i * 5)) s (pid $(pid))"; exit 0; }
      p=$(pid); [ -n "$p" ] && ! kill -0 "$p" 2>/dev/null && { echo "server exited:"; tail -20 "$RUN/server.log"; exit 1; }
      sleep 5
    done
    echo "no /health after $START_MIN min:"; tail -20 "$RUN/server.log"; exit 1 ;;
  status)
    healthy && echo "$NAME healthy on :$PORT" || echo "$NAME not answering on :$PORT"
    cat "$RUN/served.json" 2>/dev/null ;;
  stop)
    p=$(pid); [ -z "$p" ] && { echo "no served.json for $NAME"; exit 0; }
    kill -TERM -- "-$(ps -o pgid= -p "$p" | tr -d ' ')" 2>/dev/null || kill -TERM "$p" 2>/dev/null
    for i in $(seq 30); do kill -0 "$p" 2>/dev/null || { echo "$NAME stopped"; exit 0; }; sleep 2; done
    kill -KILL -- "-$(ps -o pgid= -p "$p" | tr -d ' ')" 2>/dev/null; echo "$NAME killed" ;;
  *) echo "unknown command $CMD (start|status|stop)"; exit 2 ;;
esac
