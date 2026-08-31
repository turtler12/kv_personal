#!/usr/bin/env bash
# Separate post-development entry point. This file is never sourced by live drivers.
set -euo pipefail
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

Optional: PYTHON_BIN (default: python3), LOCAL_FILES_ONLY=1
EOF
  exit 64
}

[[ $# -eq 1 ]] || usage
ACTION=$1
: "${REPO:?REPO is required}"
PYTHON_BIN=${PYTHON_BIN:-python3}
CONTROL="$REPO/results/ultravox-audio-optimization-20260831/postselection_prospective_control.py"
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
  execute)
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
    EXTRA=()
    if [[ ${LOCAL_FILES_ONLY:-0} == 1 ]]; then
      EXTRA+=(--local-files-only)
    fi
    exec "$PYTHON_BIN" "$CONTROL" execute \
      --lock "$LOCK" \
      --lock-sha256 "$LOCK_SHA256" \
      --data-root "$VOICEBENCH_DATA_ROOT" \
      --voicebench-checkout "$VOICEBENCH_CHECKOUT" \
      --latency-audio-file "$LATENCY_AUDIO_FILE" \
      --run-root "$RUN_ROOT" \
      --python "$PYTHON_BIN" \
      --execute-final RUN_LOCKED_ULTRAVOX_PROSPECTIVE_ONCE \
      "${EXTRA[@]}"
    ;;
  *) usage ;;
esac
