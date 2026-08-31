#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/ubuntu/kv_cache
CAMPAIGN="$ROOT/results/kv-transfer-speculative-20260830/high-tps-b2"
LOG="$CAMPAIGN/followups/streak-confirmation/4b-smoke-watcher.log"
LOCK="$CAMPAIGN/followups/streak-confirmation/4b-smoke-watcher.lock"
LEASE_HELPER="$CAMPAIGN/gpu_dual_lease.py"
LEASE_READY="$CAMPAIGN/followups/streak-confirmation/.4b-gpu-lease.ready"
CONTENTION="$CAMPAIGN/followups/streak-confirmation/.4b-contention-abort"
LEASE_PID=""

mkdir -p "$(dirname "$LOG")"
exec 9>"$LOCK"
if ! flock -n 9; then
  printf '%s another watcher already owns %s\n' "$(date -u +%FT%TZ)" "$LOCK" >>"$LOG"
  exit 0
fi

cleanup() {
  if [[ -n "$LEASE_PID" ]]; then
    kill "$LEASE_PID" 2>/dev/null || true
    wait "$LEASE_PID" 2>/dev/null || true
  fi
  rm -f "$LEASE_READY"
}
trap cleanup EXIT

compute_pids() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
    | tr -d ' ' | sed '/^$/d' | sort -u
}

start_lease() {
  local owner_pgid deadline
  owner_pgid="$(ps -o pgid= -p "$$" | tr -d ' ')"
  rm -f "$LEASE_READY" "$CONTENTION"
  "$ROOT/research/kv-transfer/.venv/bin/python" "$LEASE_HELPER" \
    --devices 0,1 \
    --ready-file "$LEASE_READY" \
    --contention-marker "$CONTENTION" \
    --expected-pgid "$owner_pgid" \
    --expected-parent-pid "$$" \
    --allocation-bytes 1 \
    --poll-seconds 1 &
  LEASE_PID=$!
  deadline=$((SECONDS + 30))
  while [[ ! -s "$LEASE_READY" ]]; do
    if ! kill -0 "$LEASE_PID" 2>/dev/null || (( SECONDS >= deadline )); then
      kill "$LEASE_PID" 2>/dev/null || true
      wait "$LEASE_PID" 2>/dev/null || true
      LEASE_PID=""
      rm -f "$LEASE_READY"
      return 1
    fi
    sleep 0.1
  done
}

attempt=0
while true; do
  attempt=$((attempt + 1))
  gpu="$(compute_pids || printf 'query-failed')"
  if [[ -z "$gpu" ]] && start_lease; then
    printf '%s atomically leased both H100s; launching 4B-to-32B smoke with lease PID %s\n' \
      "$(date -u +%FT%TZ)" "$LEASE_PID" >>"$LOG"
    cd "$ROOT"
    export JCODE_ALLOWED_GPU_PIDS="$LEASE_PID"
    "$CAMPAIGN/run_streak_confirmation.sh" >>"$LOG" 2>&1
    exit 0
  fi
  if (( attempt == 1 || attempt % 120 == 0 )); then
    printf '%s queued behind active CUDA owners; retrying cooperative lease\n' \
      "$(date -u +%FT%TZ)" >>"$LOG"
  fi
  sleep 0.5
done
