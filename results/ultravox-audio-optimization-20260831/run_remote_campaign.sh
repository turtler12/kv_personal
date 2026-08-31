#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$HOME/ultravox_campaign"
RUN="$ROOT/overnight-audio-20260831"
REPO="$HOME/kv_cache"
PY="$REPO/research/kv-transfer/.venv/bin/python"
LOG="$RUN/driver.log"
LEASE_HELPER="$RUN/gpu_dual_lease.py"
LEASE_READY="$RUN/.gpu-lease.ready"
mkdir -p "$RUN"
exec > >(tee -a "$LOG") 2>&1

if ! mkdir "$RUN/.driver.lock" 2>/dev/null; then
  echo "A campaign driver already owns $RUN/.driver.lock" >&2
  exit 73
fi
GUARD_PID=""
LEASE_PID=""
cleanup() {
  if [[ -n "$GUARD_PID" ]]; then
    kill "$GUARD_PID" 2>/dev/null || true
    wait "$GUARD_PID" 2>/dev/null || true
  fi
  if [[ -n "$LEASE_PID" ]]; then
    kill "$LEASE_PID" 2>/dev/null || true
    wait "$LEASE_PID" 2>/dev/null || true
  fi
  rm -f "$LEASE_READY"
  rmdir "$RUN/.driver.lock" 2>/dev/null || true
}
trap cleanup EXIT

progress() {
  printf 'JCODE_PROGRESS {"kind":"indeterminate","message":"%s"}\n' "$1"
}

compute_pids() {
  local output
  output="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null)" \
    || return 1
  printf '%s\n' "$output" | tr -d ' ' | sed '/^$/d' | sort -u
}

external_scheduler_pids() {
  # Long-lived `ssh host 'bash -s'` schedulers can launch a new GPU process
  # during a momentary zero-PID gap. Wait for the scheduler itself to finish.
  local output status
  set +e
  output="$(pgrep -f '^bash -s$' 2>/dev/null)"
  status=$?
  set -e
  if (( status == 1 )); then
    return 0
  fi
  (( status == 0 )) || return "$status"
  printf '%s\n' "$output" | sed '/^$/d' | sort -u
}

record_contention() {
  local reason="$1"
  ( set -o noclobber
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$reason" > "$RUN/.contention-abort"
  ) 2>/dev/null || true
}

wait_for_initial_idle() {
  progress "waiting to atomically lease both H100s after a genuine idle snapshot"
  while true; do
    local compute schedulers
    if ! compute="$(compute_pids)"; then
      echo "$(date -u +%FT%TZ) nvidia-smi ownership query failed; treating GPUs as busy" >&2
    elif ! schedulers="$(external_scheduler_pids)"; then
      echo "$(date -u +%FT%TZ) scheduler ownership query failed; treating GPUs as busy" >&2
    elif [[ -z "$compute" && -z "$schedulers" ]]; then
      echo "$(date -u +%FT%TZ) zero compute PIDs and zero remote schedulers observed"
      return 0
    else
      echo "$(date -u +%FT%TZ) queued behind compute PIDs: $(tr '\n' ' ' <<< "$compute"); schedulers: $(tr '\n' ' ' <<< "$schedulers")"
      nvidia-smi --query-gpu=index,memory.free,memory.used --format=csv,noheader || true
    fi
    # Competing jobs leave only short handoff gaps. Poll frequently while idle
    # acquisition is pending, then start model loading under continuous guards.
    sleep 2
  done
}

start_gpu_lease() {
  local owner_pgid startup_deadline
  [[ -r "$LEASE_HELPER" ]] || {
    echo "Missing GPU lease helper: $LEASE_HELPER" >&2
    return 70
  }
  owner_pgid="$(ps -o pgid= -p "$$" | tr -d ' ')"
  [[ -n "$owner_pgid" ]] || {
    echo "Cannot determine audio driver PGID" >&2
    return 70
  }
  rm -f "$LEASE_READY"
  "$PY" "$LEASE_HELPER" \
    --devices 0,1 \
    --ready-file "$LEASE_READY" \
    --contention-marker "$RUN/.contention-abort" \
    --expected-pgid "$owner_pgid" \
    --expected-parent-pid "$$" \
    --poll-seconds 1 &
  LEASE_PID=$!
  startup_deadline=$((SECONDS + 30))
  while [[ ! -s "$LEASE_READY" ]]; do
    if ! kill -0 "$LEASE_PID" 2>/dev/null; then
      set +e
      wait "$LEASE_PID"
      local status=$?
      set -e
      LEASE_PID=""
      echo "GPU lease failed before atomic readiness (exit $status)" >&2
      return "$status"
    fi
    if (( SECONDS >= startup_deadline )); then
      echo "GPU lease did not become ready within 30 seconds" >&2
      kill "$LEASE_PID" 2>/dev/null || true
      wait "$LEASE_PID" 2>/dev/null || true
      LEASE_PID=""
      return 70
    fi
    sleep 0.1
  done
  kill -0 "$LEASE_PID" 2>/dev/null || {
    echo "GPU lease exited while publishing readiness" >&2
    return 70
  }
  progress "one-byte CUDA lease is visible on both H100s in audio PGID $owner_pgid"
}

validate_leased_quiet_window() {
  local quiet_checks=0
  local required_quiet_checks=1

  # The lease helper repeats ownership checks immediately before and after each
  # CUDA context acquisition. Start real work as soon as that atomic handoff is
  # visible so other cooperative schedulers see the model allocation, rather
  # than leaving a 90-second low-memory lease that they may ignore.
  progress "validating the atomically leased exclusive window"
  while (( quiet_checks < required_quiet_checks )); do
    kill -0 "$LEASE_PID" 2>/dev/null || {
      record_contention "gpu_lease_exited_during_quiet_validation lease_pid=$LEASE_PID"
      return 75
    }
    [[ -s "$LEASE_READY" ]] || {
      record_contention "gpu_lease_readiness_lost_during_quiet_validation lease_pid=$LEASE_PID"
      return 75
    }
    # The one-second lease witness and three-second outer guard independently
    # fail closed on foreign compute, schedulers, and ownership-query failures.
    quiet_checks=$((quiet_checks + 1))
    echo "$(date -u +%FT%TZ) leased exclusive-access quiet check ${quiet_checks}/${required_quiet_checks}"
    (( quiet_checks == required_quiet_checks )) || sleep 30
  done
  progress "leased exclusive H100 window confirmed; continuous guards remain active"
}

guard_exclusive_window() {
  local owner_pgid
  owner_pgid="$(ps -o pgid= -p "$$" | tr -d ' ')"
  while true; do
    local compute pid process_pgid schedulers
    if ! kill -0 "$LEASE_PID" 2>/dev/null || [[ ! -s "$LEASE_READY" ]]; then
      echo "$(date -u +%FT%TZ) dual-GPU lease disappeared; terminating only audio PGID $owner_pgid" >&2
      record_contention "gpu_lease_lost lease_pid=$LEASE_PID audio_pgid=$owner_pgid"
      kill -TERM -- "-$owner_pgid"
      return
    fi
    if ! compute="$(compute_pids)"; then
      echo "$(date -u +%FT%TZ) compute ownership query failed; terminating only audio PGID $owner_pgid" >&2
      record_contention "compute_ownership_query_failed audio_pgid=$owner_pgid"
      kill -TERM -- "-$owner_pgid"
      return
    fi
    while read -r pid; do
      [[ -n "$pid" ]] || continue
      process_pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
      if [[ -z "$process_pgid" ]]; then
        echo "$(date -u +%FT%TZ) compute PID $pid disappeared during PGID lookup; terminating only audio PGID $owner_pgid" >&2
        record_contention "compute_pid_disappeared_during_pgid_lookup=$pid audio_pgid=$owner_pgid"
        kill -TERM -- "-$owner_pgid"
        return
      fi
      if [[ "$process_pgid" != "$owner_pgid" ]]; then
        echo "$(date -u +%FT%TZ) foreign compute PID $pid entered during audio campaign; terminating only audio PGID $owner_pgid" >&2
        record_contention "foreign_compute_pid=$pid audio_pgid=$owner_pgid"
        kill -TERM -- "-$owner_pgid"
        return
      fi
    done <<< "$compute"
    if ! schedulers="$(external_scheduler_pids)"; then
      echo "$(date -u +%FT%TZ) scheduler ownership query failed; terminating only audio PGID $owner_pgid" >&2
      record_contention "scheduler_ownership_query_failed audio_pgid=$owner_pgid"
      kill -TERM -- "-$owner_pgid"
      return
    fi
    if [[ -n "$schedulers" ]]; then
      echo "$(date -u +%FT%TZ) external schedulers entered during audio campaign: $(tr '\n' ' ' <<< "$schedulers"); terminating only audio PGID $owner_pgid" >&2
      record_contention "external_scheduler_pids=$(tr '\n' ',' <<< "$schedulers") audio_pgid=$owner_pgid"
      kill -TERM -- "-$owner_pgid"
      return
    fi
    sleep 3
  done
}

wait_for_initial_idle
start_gpu_lease
guard_exclusive_window &
GUARD_PID=$!
validate_leased_quiet_window

cd "$REPO/research/kv-transfer"
export PYTHONPATH="$REPO/research"
{
  date -u +%FT%TZ
  git -C "$REPO" rev-parse HEAD 2>/dev/null || true
  sha256sum \
    "$REPO/research/router/research/real_kv_transfer/ultravox_residual.py" \
    "$REPO/research/kv-transfer/ultravox_audio/run_ultravox_ridge_multiarm.py" \
    "$REPO/research/kv-transfer/ultravox_audio/train_ultravox_8b_to_1b_residual.py" \
    "$REPO/research/kv-transfer/ultravox_audio/summarize_overnight_results.py" \
    "$LEASE_HELPER" \
    "$ROOT/ridge-arms-nf4/normalized-k2-ridge-10-train0-319-eval320-383.safetensors" \
    "$ROOT/8b-to-1b-ridge-arms/normalized-k4-ridge-10-train0-319-eval320-383.safetensors"
  nvidia-smi --query-gpu=index,name,uuid,memory.total,driver_version --format=csv
  "$PY" - <<'PY'
import importlib.metadata
for distribution in sorted(importlib.metadata.distributions(), key=lambda item: item.metadata["Name"].lower()):
    print(f'{distribution.metadata["Name"]}=={distribution.version}')
PY
} > "$RUN/environment.txt"

progress "running the sealed resumable eight-arm NF4 ridge sweep on rows 0-383"
SWEEP="$RUN/nf4-ridge-sweep"
CHECKPOINT="$ROOT/resumable-checkpoints/overnight-audio-20260831/nf4-ridge-sweep-v2"
mkdir -p "$SWEEP" "$CHECKPOINT"
CUDA_VISIBLE_DEVICES=0 \
  "$PY" "$REPO/research/kv-transfer/ultravox_audio/run_ultravox_ridge_multiarm.py" \
  --source-root "$ROOT/source-70b-nf4-openbookqa-dev" \
  --target-root "$ROOT/target-8b-openbookqa-dev" \
  --baseline-path "$ROOT/target-8b-cache-capture.json" \
  --model-path "$ROOT/patched-8b" \
  --output-root "$SWEEP" \
  --checkpoint-root "$CHECKPOINT" \
  --contention-marker "$RUN/.contention-abort" \
  --parent-guard-pid "$GUARD_PID" \
  --guard-poll-seconds 1 \
  --device cuda:0 \
  > "$SWEEP/multiarm.log" 2>&1

"$PY" - <<'PY'
import json, shutil
from pathlib import Path

root = Path.home() / "ultravox_campaign"
run = root / "overnight-audio-20260831"
paths = [root / "ridge-arms-nf4/normalized-k2-ridge-10-train0-319-eval320-383.json"]
paths.extend(sorted((run / "nf4-ridge-sweep").glob("*.json")))
candidates = []
for path in paths:
    try:
        payload = json.loads(path.read_text())
        rows = payload["results"]
        accuracy = sum(bool(row["correct"]) for row in rows) / len(rows)
        mapping = sum(float(row["mapping_seconds"]) for row in rows) / len(rows)
        mapper = Path(payload["mapper_path"])
        if len(rows) == 64 and mapper.is_file():
            candidates.append((accuracy, -mapping, path, mapper, payload))
    except (KeyError, OSError, ValueError, ZeroDivisionError):
        continue
if not candidates:
    raise RuntimeError("NF4 ridge screen produced no valid 64-row candidate")
accuracy, neg_mapping, source_json, source_mapper, payload = max(
    candidates, key=lambda item: (item[0], item[1])
)
selected_mapper = run / "selected-nf4-mapper.safetensors"
selected_json = run / "selected-nf4-mapper.json"
shutil.copy2(source_mapper, selected_mapper)
selection = {
    "selection_metric": "accuracy_then_mean_mapping_seconds",
    "candidate_count": len(candidates),
    "selected_accuracy": accuracy,
    "selected_mean_mapping_seconds": -neg_mapping,
    "source_json": str(source_json),
    "source_mapper": str(source_mapper),
    "selected_mapper": str(selected_mapper),
    "all_candidates": [
        {
            "json": str(item[2]),
            "accuracy": item[0],
            "mean_mapping_seconds": -item[1],
        }
        for item in sorted(candidates, key=lambda item: (-item[0], -item[1]))
    ],
}
selected_json.write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n")
print(json.dumps(selection, sort_keys=True))
PY
MAPPER="$RUN/selected-nf4-mapper.safetensors"

TEACHERS="$RUN/teacher-trajectories-r4"
progress "capturing frozen four-step 70B teacher trajectories for development rows 0-383"
CUDA_VISIBLE_DEVICES=0,1 "$PY" -m router.research.real_kv_transfer.ultravox_residual \
  capture-teacher \
  --campaign-root "$ROOT" \
  --output-dir "$RUN/teacher-capture" \
  --teacher-dir "$TEACHERS" \
  --rollout-steps 4 \
  --seed 20260831 \
  2>&1 | tee "$RUN/teacher-capture.log"

progress "training two NF4-aware 70B-to-8B teacher-KL residual variants"
set +e
CUDA_VISIBLE_DEVICES=0 "$PY" -m router.research.real_kv_transfer.ultravox_residual \
  train-eval \
  --campaign-root "$ROOT" \
  --output-dir "$RUN/70b-8b-kl-anchor005-scale030" \
  --mapper "$MAPPER" \
  --source-cache-dir "$ROOT/source-70b-nf4-openbookqa-dev" \
  --teacher-dir "$TEACHERS" \
  --steps 80 --rollout-steps 4 \
  --native-anchor-weight 0.05 --residual-scale 0.30 \
  --seed 20260831 --device cuda:0 \
  > "$RUN/70b-8b-kl-anchor005-scale030.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" -m router.research.real_kv_transfer.ultravox_residual \
  train-eval \
  --campaign-root "$ROOT" \
  --output-dir "$RUN/70b-8b-kl-anchor020-scale015" \
  --mapper "$MAPPER" \
  --source-cache-dir "$ROOT/source-70b-nf4-openbookqa-dev" \
  --teacher-dir "$TEACHERS" \
  --steps 80 --rollout-steps 4 \
  --native-anchor-weight 0.20 --residual-scale 0.15 \
  --seed 20260831 --device cuda:0 \
  > "$RUN/70b-8b-kl-anchor020-scale015.log" 2>&1 &
P1=$!
wait "$P0"; R0=$?
wait "$P1"; R1=$?
echo "70B-to-8B wave exit codes: $R0 $R1"

progress "training two 8B-to-1B residual ranks against the frozen development split"
CUDA_VISIBLE_DEVICES=0 "$PY" "$REPO/research/kv-transfer/ultravox_audio/train_ultravox_8b_to_1b_residual.py" \
  --mapper "$ROOT/8b-to-1b-ridge-arms/normalized-k4-ridge-10-train0-319-eval320-383.safetensors" \
  --output-dir "$RUN/8b-1b-residual-r8" \
  --epochs 5 --rank 8 --patience 2 --seed 20260831 --device cuda:0 \
  > "$RUN/8b-1b-residual-r8.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" "$REPO/research/kv-transfer/ultravox_audio/train_ultravox_8b_to_1b_residual.py" \
  --mapper "$ROOT/8b-to-1b-ridge-arms/normalized-k4-ridge-10-train0-319-eval320-383.safetensors" \
  --output-dir "$RUN/8b-1b-residual-r32" \
  --epochs 5 --rank 32 --patience 2 --seed 20260831 --device cuda:0 \
  > "$RUN/8b-1b-residual-r32.log" 2>&1 &
P1=$!
wait "$P0"; S0=$?
wait "$P1"; S1=$?
echo "8B-to-1B wave exit codes: $S0 $S1"
set -e

"$PY" "$REPO/research/kv-transfer/ultravox_audio/summarize_overnight_results.py" \
  --run-root "$RUN" \
  --output "$RUN/selection-summary.json" \
  | tee "$RUN/selection-summary.log"

"$PY" - <<'PY'
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
run = Path.home() / "ultravox_campaign/overnight-audio-20260831"
artifacts = []
for path in sorted(run.rglob("*")):
    if path.is_file() and path.name not in {"artifact-manifest.json"}:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        artifacts.append({"path": str(path.relative_to(run)), "bytes": path.stat().st_size, "sha256": digest})
payload = {"completed_at_utc": datetime.now(timezone.utc).isoformat(), "artifacts": artifacts}
(run / "artifact-manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY

echo "$(date -u +%FT%TZ) campaign driver complete"
exit $(( R0 || R1 || S0 || S1 ))
