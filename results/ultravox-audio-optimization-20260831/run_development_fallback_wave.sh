#!/usr/bin/env bash
# Opt-in, development-only fallback. This file is intentionally not called by
# run_remote_campaign.sh or supervise_remote_campaign.sh.
set -Eeuo pipefail

if [[ "${ENABLE_ULTRAVOX_DEVELOPMENT_FALLBACK:-0}" != "1" ]]; then
  echo "Refusing to run without ENABLE_ULTRAVOX_DEVELOPMENT_FALLBACK=1" >&2
  exit 64
fi

ROOT="${ULTRAVOX_CAMPAIGN_ROOT:-$HOME/ultravox_campaign}"
BASE_RUN="${ULTRAVOX_BASELINE_RUN:-$ROOT/overnight-audio-20260831}"
FALLBACK_RUN="${ULTRAVOX_FALLBACK_RUN:-$ROOT/development-fallback-wave-20260831}"
REPO="${KV_CACHE_REPO:-$HOME/kv_cache}"
PY="${ULTRAVOX_PYTHON:-$REPO/research/kv-transfer/.venv/bin/python}"
export PYTHONPATH="$REPO/research${PYTHONPATH:+:$PYTHONPATH}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONTROL="$SCRIPT_DIR/fallback_wave_control.py"
# Reuse the hash-captured helper deployed beside the baseline driver. Never use
# a mutable checkout copy for the actual ownership lease.
LEASE_HELPER="${ULTRAVOX_GPU_LEASE_HELPER:-$BASE_RUN/gpu_dual_lease.py}"
BASELINE_SUMMARY="$BASE_RUN/selection-summary.json"
SELECTED_MAPPER="$BASE_RUN/selected-nf4-mapper.safetensors"
SMALL_MAPPER="$ROOT/8b-to-1b-ridge-arms/normalized-k4-ridge-10-train0-319-eval320-383.safetensors"
TEACHERS="$BASE_RUN/teacher-trajectories-r4"
DATA="$ROOT/data/openbookqa/test-00000-of-00001.parquet"
LARGE_OUT="$FALLBACK_RUN/70b-8b-task-aligned-full-train"
SMALL_OUT="$FALLBACK_RUN/8b-1b-r8-full-vocab-ce"
LOCK="$FALLBACK_RUN/.fallback-wave.lock"
GUARD_PID=""
LEASE_PID=""
LEASE_READY="$FALLBACK_RUN/.gpu-lease.ready"
P0=""
P1=""

mkdir -p "$FALLBACK_RUN"
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "A fallback driver already owns $LOCK" >&2
  exit 73
fi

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
  rmdir "$LOCK" 2>/dev/null || true
}
trap cleanup EXIT
exec > >(tee -a "$FALLBACK_RUN/driver.log") 2>&1

progress() {
  printf 'JCODE_PROGRESS {"kind":"indeterminate","message":"%s"}\n' "$1"
}

compute_pids() {
  local output
  if ! output="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)"; then
    return 1
  fi
  printf '%s\n' "$output" | tr -d ' ' | sed '/^$/d' | sort -u
}

external_scheduler_pids() {
  # Preserve the baseline contract: an SSH `bash -s` scheduler can create a GPU
  # child during a momentary zero-PID gap, so it also blocks acquisition.
  pgrep -f '^bash -s$' 2>/dev/null | sort -u || true
}

record_contention() {
  local reason="$1"
  ( set -o noclobber
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$reason" \
      > "$FALLBACK_RUN/.contention-abort"
  ) 2>/dev/null || true
}

mark_contention_and_stop_group() {
  local reason="$1"
  local owner_pgid
  owner_pgid="$(ps -o pgid= -p "$$" | tr -d ' ')"
  record_contention "reason=$reason fallback_pgid=$owner_pgid"
  echo "$(date -u +%FT%TZ) $reason; terminating only fallback PGID $owner_pgid" >&2
  kill -TERM -- "-$owner_pgid"
}

wait_for_initial_idle() {
  progress "waiting to atomically lease both H100s after a genuine idle snapshot"
  while true; do
    local compute schedulers
    if ! compute="$(compute_pids)"; then
      echo "$(date -u +%FT%TZ) nvidia-smi ownership query failed; treating GPUs as busy" >&2
    elif ! schedulers="$(external_scheduler_pids)"; then
      echo "$(date -u +%FT%TZ) scheduler query failed; treating GPUs as busy" >&2
    elif [[ -z "$compute" && -z "$schedulers" ]]; then
      echo "$(date -u +%FT%TZ) zero compute PIDs and zero remote schedulers observed"
      return 0
    else
      echo "$(date -u +%FT%TZ) queued behind compute PIDs: $(tr '\n' ' ' <<< "$compute"); schedulers: $(tr '\n' ' ' <<< "$schedulers")"
      nvidia-smi --query-gpu=index,memory.free,memory.used --format=csv,noheader || true
    fi
    sleep 30
  done
}

start_gpu_lease() {
  local owner_pgid startup_deadline status
  owner_pgid="$(ps -o pgid= -p "$$" | tr -d ' ')"
  rm -f "$LEASE_READY"
  "$PY" "$LEASE_HELPER" \
    --devices 0,1 \
    --ready-file "$LEASE_READY" \
    --contention-marker "$FALLBACK_RUN/.contention-abort" \
    --expected-pgid "$owner_pgid" \
    --expected-parent-pid "$$" \
    --poll-seconds 1 &
  LEASE_PID=$!
  startup_deadline=$((SECONDS + 30))
  while [[ ! -s "$LEASE_READY" ]]; do
    if ! kill -0 "$LEASE_PID" 2>/dev/null; then
      set +e
      wait "$LEASE_PID"
      status=$?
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
  progress "one-byte CUDA lease is visible on both H100s in fallback PGID $owner_pgid"
}

validate_leased_quiet_window() {
  local quiet_checks=0
  local required_quiet_checks=4
  progress "validating the leased exclusive window for the required 90 seconds"
  while (( quiet_checks < required_quiet_checks )); do
    kill -0 "$LEASE_PID" 2>/dev/null || {
      record_contention "gpu_lease_exited_during_quiet_validation lease_pid=$LEASE_PID"
      return 75
    }
    [[ -s "$LEASE_READY" ]] || {
      record_contention "gpu_lease_readiness_lost_during_quiet_validation lease_pid=$LEASE_PID"
      return 75
    }
    quiet_checks=$((quiet_checks + 1))
    echo "$(date -u +%FT%TZ) leased exclusive-access quiet check ${quiet_checks}/${required_quiet_checks}"
    (( quiet_checks == required_quiet_checks )) || sleep 30
  done
  progress "leased exclusive H100 window confirmed after four checks spanning 90 seconds"
}

guard_exclusive_window() {
  local owner_pgid
  owner_pgid="$(ps -o pgid= -p "$$" | tr -d ' ')"
  while true; do
    local compute pid process_pgid schedulers
    if ! kill -0 "$LEASE_PID" 2>/dev/null || [[ ! -s "$LEASE_READY" ]]; then
      mark_contention_and_stop_group "gpu_lease_lost_lease_pid_$LEASE_PID"
      return
    fi
    if ! compute="$(compute_pids)"; then
      mark_contention_and_stop_group "compute_ownership_query_failed"
      return
    fi
    while read -r pid; do
      [[ -n "$pid" ]] || continue
      if ! process_pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')" || [[ -z "$process_pgid" ]]; then
        mark_contention_and_stop_group "compute_process_group_query_failed_pid_$pid"
        return
      fi
      if [[ "$process_pgid" != "$owner_pgid" ]]; then
        mark_contention_and_stop_group "foreign_compute_pid_$pid"
        return
      fi
    done <<< "$compute"
    if ! schedulers="$(external_scheduler_pids)"; then
      mark_contention_and_stop_group "scheduler_ownership_query_failed"
      return
    fi
    if [[ -n "$schedulers" ]]; then
      mark_contention_and_stop_group "external_scheduler_pids_$(tr '\n' ',' <<< "$schedulers")"
      return
    fi
    sleep 3
  done
}

for required in "$PY" "$CONTROL" "$LEASE_HELPER" "$DATA"; do
  if [[ ! -f "$required" ]]; then
    echo "Required development-only input is missing: $required" >&2
    exit 66
  fi
done

# Require a dedicated process group so the continuous guard can never signal an
# unrelated caller. The documented invocation uses `setsid bash`.
OWNER_PGID="$(ps -o pgid= -p "$$" | tr -d ' ')"
if [[ "$OWNER_PGID" != "$$" ]]; then
  echo "Fallback must be started as a process-group leader (use setsid bash); refusing unsafe ownership" >&2
  exit 64
fi

progress "waiting for the atomic baseline selection-summary and exact input hashes"
while true; do
  set +e
  "$PY" "$CONTROL" validate-baseline \
    --run-root "$BASE_RUN" \
    --summary "$BASELINE_SUMMARY" \
    --selected-mapper "$SELECTED_MAPPER" \
    --small-mapper "$SMALL_MAPPER" \
    --teacher-dir "$TEACHERS" \
    --data-path "$DATA" \
    --seal-output "$FALLBACK_RUN/baseline-seal.json" \
    --decision-output "$FALLBACK_RUN/fallback-decision.json" \
    > "$FALLBACK_RUN/baseline-validation.log" 2>&1
  BASELINE_RC=$?
  set -e
  if [[ "$BASELINE_RC" == 0 ]]; then
    break
  fi
  if [[ "$BASELINE_RC" != 75 ]]; then
    cat "$FALLBACK_RUN/baseline-validation.log" >&2
    echo "Published baseline failed closed validation" >&2
    exit "$BASELINE_RC"
  fi
  tail -n 1 "$FALLBACK_RUN/baseline-validation.log" || true
  sleep 60
done

DECISION="$($PY - "$FALLBACK_RUN/fallback-decision.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))["decision"])
PY
)"
if [[ "$DECISION" != "run_parallel_fallback" ]]; then
  progress "baseline development gates did not jointly stall; fallback remains unrun"
  exit 0
fi

# A completed bounded run is idempotent. Revalidate and regenerate its summary,
# but never launch either lane a second time.
if [[ -f "$FALLBACK_RUN/70b-to-8b-outcome.json" && -f "$FALLBACK_RUN/8b-to-1b-outcome.json" ]]; then
  "$PY" "$CONTROL" summarize \
    --baseline-summary "$BASELINE_SUMMARY" \
    --baseline-seal "$FALLBACK_RUN/baseline-seal.json" \
    --large-output "$LARGE_OUT" \
    --small-output "$SMALL_OUT" \
    --large-outcome "$FALLBACK_RUN/70b-to-8b-outcome.json" \
    --small-outcome "$FALLBACK_RUN/8b-to-1b-outcome.json" \
    --output "$FALLBACK_RUN/selection-summary.json" \
    | tee "$FALLBACK_RUN/selection-summary.log"
  exit 0
fi
if [[ -e "$LARGE_OUT" || -e "$SMALL_OUT" ]]; then
  echo "Unclassified fallback output already exists; inspect it instead of overwriting" >&2
  exit 74
fi

cat > "$FALLBACK_RUN/run-config.json" <<'JSON'
{
  "development_only": true,
  "parallel_lanes": {
    "gpu0_70b_to_8b": {
      "phase": "train-task-aligned-eval",
      "train_rows": [0, 319],
      "validation_rows": [320, 383],
      "task_aligned_cycles": 1,
      "effective_training_steps": 320,
      "checkpoint_gate_interval_steps": 80,
      "rollout_steps": 4,
      "learning_rate": 0.0003,
      "minimum_learning_rate": 0.00003,
      "warmup_steps": 8,
      "weight_decay": 0.01,
      "native_8b_anchor_weight": 0.05,
      "teacher_aux_weight": 0.1,
      "residual_scale": 0.3,
      "seed": 20260831
    },
    "gpu1_8b_to_1b": {
      "objective": "full_vocab_ce",
      "rank": 8,
      "epochs": 5,
      "patience": 2,
      "learning_rate": 0.0003,
      "weight_decay": 0.0001,
      "gradient_accumulation": 8,
      "max_gradient_norm": 1.0,
      "stability_anchor_weight": 0.01,
      "max_invalid_output_rate": 0.0,
      "minimum_accuracy_gain_from_ridge": 0.015625,
      "max_new_tokens": 16,
      "seed": 20260831
    }
  },
  "prospective_final_opened": false
}
JSON

rm -f "$FALLBACK_RUN/.contention-abort"
wait_for_initial_idle
start_gpu_lease
guard_exclusive_window &
GUARD_PID=$!
validate_leased_quiet_window
"$PY" "$CONTROL" verify-seal \
  --seal "$FALLBACK_RUN/baseline-seal.json" \
  > "$FALLBACK_RUN/prelaunch-seal-verification.log"
{
  date -u +%FT%TZ
  git -C "$REPO" rev-parse HEAD
  sha256sum \
    "$CONTROL" \
    "$LEASE_HELPER" \
    "$REPO/research/router/research/real_kv_transfer/ultravox_residual.py" \
    "$REPO/research/kv-transfer/ultravox_audio/train_ultravox_8b_to_1b_residual.py" \
    "$BASELINE_SUMMARY" \
    "$SELECTED_MAPPER" \
    "$SMALL_MAPPER" \
    "$TEACHERS/manifest.json" \
    "$DATA"
  nvidia-smi --query-gpu=index,name,uuid,memory.total,driver_version --format=csv
} > "$FALLBACK_RUN/environment.txt"

progress "running both bounded development fallbacks in parallel"
set +e
CUDA_VISIBLE_DEVICES=0 "$PY" -m router.research.real_kv_transfer.ultravox_residual \
  train-task-aligned-eval \
  --campaign-root "$ROOT" \
  --output-dir "$LARGE_OUT" \
  --mapper "$SELECTED_MAPPER" \
  --source-cache-dir "$ROOT/source-70b-nf4-openbookqa-dev" \
  --teacher-dir "$TEACHERS" \
  --data-path "$DATA" \
  --steps 80 --task-aligned-cycles 1 --rollout-steps 4 \
  --lr 3e-4 --min-lr 3e-5 --warmup-steps 8 --weight-decay 0.01 \
  --native-anchor-weight 0.05 --teacher-aux-weight 0.10 --residual-scale 0.30 \
  --seed 20260831 --device cuda:0 \
  > "$FALLBACK_RUN/70b-8b-task-aligned-full-train.log" 2>&1 &
P0=$!

CUDA_VISIBLE_DEVICES=1 "$PY" "$REPO/research/kv-transfer/ultravox_audio/train_ultravox_8b_to_1b_residual.py" \
  --mapper "$SMALL_MAPPER" \
  --model-path "$ROOT/patched-1b" \
  --source-root "$ROOT/target-8b-openbookqa-dev" \
  --data-path "$DATA" \
  --output-dir "$SMALL_OUT" \
  --epochs 5 --rank 8 --learning-rate 3e-4 --weight-decay 1e-4 \
  --gradient-accumulation 8 --max-grad-norm 1.0 --patience 2 \
  --max-new-tokens 16 --objective full_vocab_ce \
  --stability-anchor-weight 0.01 --max-invalid-rate 0.0 \
  --min-promotion-accuracy-gain 0.015625 \
  --seed 20260831 --device cuda:0 \
  > "$FALLBACK_RUN/8b-1b-r8-full-vocab-ce.log" 2>&1 &
P1=$!

wait "$P0"
R0=$?
wait "$P1"
R1=$?
set -e
P0=""
P1=""
echo "fallback wave raw exit codes: 70b_to_8b=$R0 8b_to_1b=$R1"

# RuntimeError after a persisted task-aligned early-stop marker is an expected,
# bounded scientific outcome. It is classified and hashed rather than mistaken
# for either successful completion or corrupt output.
CLASS0=0
"$PY" "$CONTROL" classify-outcome \
  --lane 70b_to_8b --output-dir "$LARGE_OUT" --exit-code "$R0" \
  --output "$FALLBACK_RUN/70b-to-8b-outcome.json" || CLASS0=$?
CLASS1=0
"$PY" "$CONTROL" classify-outcome \
  --lane 8b_to_1b --output-dir "$SMALL_OUT" --exit-code "$R1" \
  --output "$FALLBACK_RUN/8b-to-1b-outcome.json" || CLASS1=$?

SUMMARY_RC=0
"$PY" "$CONTROL" summarize \
  --baseline-summary "$BASELINE_SUMMARY" \
  --baseline-seal "$FALLBACK_RUN/baseline-seal.json" \
  --large-output "$LARGE_OUT" \
  --small-output "$SMALL_OUT" \
  --large-outcome "$FALLBACK_RUN/70b-to-8b-outcome.json" \
  --small-outcome "$FALLBACK_RUN/8b-to-1b-outcome.json" \
  --output "$FALLBACK_RUN/selection-summary.json" \
  | tee "$FALLBACK_RUN/selection-summary.log" || SUMMARY_RC=$?

if (( CLASS0 || CLASS1 || SUMMARY_RC )); then
  echo "Fallback produced an unbounded failure; inspect separate lane outcomes" >&2
  exit 1
fi
progress "bounded development fallback wave complete"
