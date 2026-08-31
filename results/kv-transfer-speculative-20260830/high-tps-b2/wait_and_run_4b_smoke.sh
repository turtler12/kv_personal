#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/ubuntu/kv_cache
CAMPAIGN="$ROOT/results/kv-transfer-speculative-20260830/high-tps-b2"
LOG="$CAMPAIGN/followups/streak-confirmation/4b-smoke-watcher.log"
LOCK="$CAMPAIGN/followups/streak-confirmation/4b-smoke-watcher.lock"
AUDIO_PATTERN='[u]ltravox_campaign/overnight-audio-20260831'

mkdir -p "$(dirname "$LOG")"
exec 9>"$LOCK"
if ! flock -n 9; then
  printf '%s another watcher already owns %s\n' "$(date -u +%FT%TZ)" "$LOCK" >>"$LOG"
  exit 0
fi

while true; do
  audio="$(pgrep -af "$AUDIO_PATTERN" || true)"
  gpu="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')"
  if [[ -z "$audio" && -z "$gpu" ]]; then
    sleep 30
    audio="$(pgrep -af "$AUDIO_PATTERN" || true)"
    gpu="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')"
    if [[ -z "$audio" && -z "$gpu" ]]; then
      printf '%s both H100s exclusively free; launching 4B-to-32B smoke\n' "$(date -u +%FT%TZ)" >>"$LOG"
      cd "$ROOT"
      exec "$CAMPAIGN/run_streak_confirmation.sh" >>"$LOG" 2>&1
    fi
  fi
  printf '%s waiting for audio campaign and CUDA process list to clear\n' "$(date -u +%FT%TZ)" >>"$LOG"
  sleep 60
done
