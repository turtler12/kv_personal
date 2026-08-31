#!/usr/bin/env bash
set -Eeuo pipefail

RUN="$HOME/ultravox_campaign/overnight-audio-20260831"
DRIVER="$RUN/run_remote_campaign.sh"
SUPERVISOR_LOCK="$RUN/.supervisor.lock"
CHILD_PID=""

if ! mkdir "$SUPERVISOR_LOCK" 2>/dev/null; then
  echo "A campaign supervisor already owns $SUPERVISOR_LOCK" >&2
  exit 73
fi

cleanup() {
  if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
    child_pgid="$(ps -o pgid= -p "$CHILD_PID" | tr -d ' ')"
    kill -TERM -- "-$child_pgid" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
  fi
  rmdir "$SUPERVISOR_LOCK" 2>/dev/null || true
}
trap cleanup EXIT

quarantine_attempt() {
  local destination item
  destination="$RUN/failed-contention-$(date -u +%H%M%S)"
  mkdir -p "$destination"
  for item in \
    environment.txt \
    nf4-ridge-sweep \
    selected-nf4-mapper.json \
    selected-nf4-mapper.safetensors \
    teacher-trajectories-r4 \
    teacher-capture \
    teacher-capture.log \
    70b-8b-kl-anchor005-scale030 \
    70b-8b-kl-anchor005-scale030.log \
    70b-8b-kl-anchor020-scale015 \
    70b-8b-kl-anchor020-scale015.log \
    8b-1b-residual-r8 \
    8b-1b-residual-r8.log \
    8b-1b-residual-r32 \
    8b-1b-residual-r32.log \
    selection-summary.json \
    selection-summary.log \
    artifact-manifest.json; do
    [[ ! -e "$RUN/$item" ]] || mv "$RUN/$item" "$destination/"
  done
  mv "$RUN/.contention-abort" "$destination/contention-abort.txt"
  cp "$RUN/driver.log" "$destination/driver.log.snapshot"
  # The child is already reaped, so any remaining driver lock is stale. Bash
  # normally runs the child's EXIT cleanup on SIGTERM, but remove it here too
  # so a signal timing edge cannot turn a safe retry into a false lock failure.
  rmdir "$RUN/.driver.lock" 2>/dev/null || true
  echo "$(date -u +%FT%TZ) quarantined contended attempt at $destination" \
    | tee -a "$RUN/supervisor.log"
}

while [[ ! -f "$RUN/selection-summary.json" ]]; do
  rm -f "$RUN/.contention-abort"
  echo "$(date -u +%FT%TZ) launching clean audio driver" \
    | tee -a "$RUN/supervisor.log"
  setsid bash "$DRIVER" &
  CHILD_PID=$!
  echo "$CHILD_PID" > "$RUN/driver.pid"
  set +e
  wait "$CHILD_PID"
  status=$?
  set -e
  CHILD_PID=""

  if [[ -f "$RUN/selection-summary.json" ]]; then
    echo "$(date -u +%FT%TZ) audio campaign completed" \
      | tee -a "$RUN/supervisor.log"
    exit 0
  fi
  if [[ -f "$RUN/.contention-abort" ]]; then
    quarantine_attempt
    sleep 10
    continue
  fi
  echo "$(date -u +%FT%TZ) audio driver failed without a contention marker: $status" \
    | tee -a "$RUN/supervisor.log" >&2
  exit "$status"
done
