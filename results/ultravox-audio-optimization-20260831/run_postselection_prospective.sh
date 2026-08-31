#!/usr/bin/env bash
# Separate post-development entry point. This file is never sourced by live drivers.
set -Eeuo pipefail
IFS=$'\n\t'
umask 077

usage() {
  cat >&2 <<'EOF'
usage: run_postselection_prospective.sh freeze|execute

freeze requires:
  REPO SELECTION_SUMMARY MAPPER_70B_TO_8B MAPPER_8B_TO_1B LOCK_DIR

execute requires:
  REPO LOCK LOCK_SHA256 VOICEBENCH_DATA_ROOT VOICEBENCH_CHECKOUT
  LATENCY_AUDIO_FILE RUN_ROOT and ENABLE_PROSPECTIVE_OPEN_ONCE=1
  Execute must be launched as: setsid bash run_postselection_prospective.sh execute

Optional: PYTHON_BIN (default: python3), LOCAL_FILES_ONLY=1
EOF
  exit 64
}

[[ $# -eq 1 ]] || usage
ACTION=$1
: "${REPO:?REPO is required}"
PYTHON_BIN=${PYTHON_BIN:-python3}
CONTROL="$REPO/results/ultravox-audio-optimization-20260831/postselection_prospective_control.py"
LEASE_HELPER="$REPO/results/ultravox-audio-optimization-20260831/gpu_dual_lease.py"
[[ -f "$CONTROL" ]] || { echo "missing control plane: $CONTROL" >&2; exit 66; }

case "$ACTION" in
  freeze)
    : "${SELECTION_SUMMARY:?SELECTION_SUMMARY is required}"
    : "${MAPPER_70B_TO_8B:?MAPPER_70B_TO_8B is required}"
    : "${MAPPER_8B_TO_1B:?MAPPER_8B_TO_1B is required}"
    : "${LOCK_DIR:?LOCK_DIR is required and must not exist}"
    exec "$PYTHON_BIN" "$CONTROL" freeze \
      --repo "$REPO" \
      --selection-summary "$SELECTION_SUMMARY" \
      --mapper-70b-to-8b "$MAPPER_70B_TO_8B" \
      --mapper-8b-to-1b "$MAPPER_8B_TO_1B" \
      --lock-dir "$LOCK_DIR"
    ;;
  execute) ;;
  *) usage ;;
esac

[[ ${ENABLE_PROSPECTIVE_OPEN_ONCE:-0} == 1 ]] || {
  echo "refusing irreversible run without ENABLE_PROSPECTIVE_OPEN_ONCE=1" >&2
  exit 77
}
: "${LOCK:?LOCK is required}"
: "${LOCK_SHA256:?LOCK_SHA256 is required}"
: "${VOICEBENCH_DATA_ROOT:?VOICEBENCH_DATA_ROOT is required}"
: "${VOICEBENCH_CHECKOUT:?VOICEBENCH_CHECKOUT is required}"
: "${LATENCY_AUDIO_FILE:?LATENCY_AUDIO_FILE is required and must not be prospective}"
: "${RUN_ROOT:?RUN_ROOT is required and must not exist}"
[[ -f "$LEASE_HELPER" ]] || { echo "missing lease helper: $LEASE_HELPER" >&2; exit 66; }
OWNER_PGID="$(ps -o pgid= -p "$$" | tr -d ' ')"
[[ "$OWNER_PGID" == "$$" ]] || {
  echo "execute must be a dedicated process-group leader; use setsid bash" >&2
  exit 64
}

LEASE_READY="${LOCK}.gpu-lease.ready"
CONTENTION_MARKER="${LOCK}.contention-abort"
LEASE_PID=""
GUARD_PID=""
CONTROL_PID=""
LEASE_RESERVATION_BYTES=$((16 * 1024 * 1024 * 1024))

abort_group() {
  trap - TERM INT HUP
  if [[ "$BASHPID" != "$$" ]]; then
    exit 0
  fi
  echo "termination requested; stopping only prospective process group $OWNER_PGID" >&2
  kill -TERM -- "-$OWNER_PGID"
}
trap abort_group TERM INT HUP

cleanup() {
  trap - EXIT
  if [[ -n "$CONTROL_PID" ]]; then
    kill "$CONTROL_PID" 2>/dev/null || true
    wait "$CONTROL_PID" 2>/dev/null || true
  fi
  if [[ -n "$GUARD_PID" ]]; then
    kill "$GUARD_PID" 2>/dev/null || true
    wait "$GUARD_PID" 2>/dev/null || true
  fi
  if [[ -n "$LEASE_PID" ]]; then
    kill "$LEASE_PID" 2>/dev/null || true
    wait "$LEASE_PID" 2>/dev/null || true
  fi
  rm -f "$LEASE_READY"
}
trap cleanup EXIT

compute_pids() {
  local output
  output="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" || return 1
  printf '%s\n' "$output" | tr -d ' ' | sed '/^$/d' | sort -u
}

scheduler_pids() {
  local output status
  set +e
  output="$(pgrep -f '^bash -s$' 2>/dev/null)"
  status=$?
  set -e
  if (( status == 1 )); then
    return 0
  fi
  (( status == 0 )) || return "$status"
  printf '%s\n' "$output" | sort -u
}

wait_for_initial_idle() {
  while true; do
    local compute schedulers
    if ! compute="$(compute_pids)"; then
      echo "ownership query failed; GPUs remain busy" >&2
    elif ! schedulers="$(scheduler_pids)"; then
      echo "scheduler query failed; GPUs remain busy" >&2
    elif [[ -z "$compute" ]]; then
      if [[ -n "$schedulers" ]]; then
        echo "parked schedulers observed (non-owning): $schedulers" >&2
      fi
      return
    fi
    sleep 30
  done
}

start_lease() {
  rm -f "$LEASE_READY"
  "$PYTHON_BIN" "$LEASE_HELPER" \
    --devices 0,1 \
    --ready-file "$LEASE_READY" \
    --contention-marker "$CONTENTION_MARKER" \
    --expected-pgid "$OWNER_PGID" \
    --expected-parent-pid "$$" \
    --allocation-bytes "$LEASE_RESERVATION_BYTES" \
    --poll-seconds 1 &
  LEASE_PID=$!
  local deadline=$((SECONDS + 30)) status
  while [[ ! -s "$LEASE_READY" ]]; do
    if ! kill -0 "$LEASE_PID" 2>/dev/null; then
      set +e; wait "$LEASE_PID"; status=$?; set -e
      LEASE_PID=""
      echo "dual-GPU lease failed before readiness: $status" >&2
      return "$status"
    fi
    if (( SECONDS >= deadline )); then
      echo "dual-GPU lease readiness timed out" >&2
      return 70
    fi
    sleep 0.1
  done
  kill -0 "$LEASE_PID" 2>/dev/null
}

validate_quiet_window() {
  local check
  for check in 1 2 3 4; do
    kill -0 "$LEASE_PID" 2>/dev/null && [[ -s "$LEASE_READY" ]] || return 75
    (( check == 4 )) || sleep 30
  done
}

stop_group_on_contention() {
  local compute pid pgid schedulers
  while true; do
    if ! kill -0 "$LEASE_PID" 2>/dev/null || [[ ! -s "$LEASE_READY" ]]; then
      echo "dual-GPU lease lost; terminating prospective process group" >&2
      kill -TERM -- "-$OWNER_PGID"
      return
    fi
    compute="$(compute_pids)" || {
      echo "ownership query failed; terminating prospective process group" >&2
      kill -TERM -- "-$OWNER_PGID"
      return
    }
    while read -r pid; do
      [[ -n "$pid" ]] || continue
      pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')" || pgid=""
      if [[ -z "$pgid" || "$pgid" != "$OWNER_PGID" ]]; then
        echo "foreign GPU owner detected; terminating prospective process group" >&2
        kill -TERM -- "-$OWNER_PGID"
        return
      fi
    done <<< "$compute"
    schedulers="$(scheduler_pids)" || {
      echo "scheduler observation failed; terminating prospective process group" >&2
      kill -TERM -- "-$OWNER_PGID"
      return
    }
    if [[ -n "$schedulers" ]]; then
      echo "parked schedulers observed (non-owning): $schedulers" >&2
    fi
    sleep 3
  done
}

wait_for_initial_idle
start_lease
stop_group_on_contention &
GUARD_PID=$!
validate_quiet_window

EXTRA=()
if [[ ${LOCAL_FILES_ONLY:-0} == 1 ]]; then
  EXTRA+=(--local-files-only)
fi
"$PYTHON_BIN" "$CONTROL" execute \
  --lock "$LOCK" \
  --lock-sha256 "$LOCK_SHA256" \
  --data-root "$VOICEBENCH_DATA_ROOT" \
  --voicebench-checkout "$VOICEBENCH_CHECKOUT" \
  --latency-audio-file "$LATENCY_AUDIO_FILE" \
  --run-root "$RUN_ROOT" \
  --lease-ready "$LEASE_READY" \
  --lease-guard-pid "$GUARD_PID" \
  --python "$PYTHON_BIN" \
  --execute-final RUN_LOCKED_ULTRAVOX_PROSPECTIVE_ONCE \
  "${EXTRA[@]}" &
CONTROL_PID=$!
wait "$CONTROL_PID"
CONTROL_PID=""
