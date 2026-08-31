#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/ubuntu/kv_cache}
BASE=$ROOT/results/kv-transfer-speculative-20260830/high-tps-b2
OUT=$BASE/followups/4b-quality-repair
RUNNER=${RUNNER:-$BASE/run_4b_quality_repair_sweep.sh}
QUEUE_NAME=${QUEUE_NAME:-fraction}
POLL_SECONDS=${POLL_SECONDS:-10}
PID_FILE=$OUT/queue-$QUEUE_NAME.pid
mkdir -p "$OUT"

if [[ -s "$PID_FILE" ]]; then
  existing=$(cat "$PID_FILE")
  if kill -0 "$existing" 2>/dev/null && [[ "$existing" != "$$" ]]; then
    echo "A quality-repair queue is already running as PID $existing." >&2
    exit 73
  fi
fi
printf '%s\n' "$$" > "$PID_FILE"
cleanup() {
  if [[ -f "$PID_FILE" ]] && [[ "$(cat "$PID_FILE")" == "$$" ]]; then
    rm -f "$PID_FILE"
  fi
}
trap cleanup EXIT INT TERM

while :; do
  owners=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
    | sed '/^[[:space:]]*$/d' | sort -u | paste -sd, - || true)
  if [[ -n "$owners" ]]; then
    now=$(date -u +%FT%TZ)
    echo "JCODE_PROGRESS {\"message\":\"$now waiting cooperatively for H100 owners $owners\"}"
    sleep "$POLL_SECONDS"
    continue
  fi

  echo 'JCODE_CHECKPOINT {"message":"Both H100s are idle; attempting frozen 4B suffix-repair sweep"}'
  set +e
  "$RUNNER"
  status=$?
  set -e
  if [[ "$status" -eq 75 ]]; then
    echo 'JCODE_PROGRESS {"message":"Lost the idle handoff race; retrying cooperatively"}'
    sleep "$POLL_SECONDS"
    continue
  fi
  exit "$status"
done
