#!/usr/bin/env bash
# Recover the two development-only v0.5 8B→1B lanes after the baseline driver
# failed before model loading because its tracked pair-profile module was absent
# from the remote checkout. This script never addresses prospective rows.
set -Eeuo pipefail

ROOT="${ULTRAVOX_CAMPAIGN_ROOT:-$HOME/ultravox_campaign}"
RUN="${ULTRAVOX_RUN_ROOT:-$ROOT/overnight-audio-20260831}"
REPO="${KV_CACHE_REPO:-$HOME/kv_cache}"
PY="${ULTRAVOX_PYTHON:-$REPO/research/kv-transfer/.venv/bin/python}"
HELPER="$RUN/gpu_dual_lease.py"
READY="$RUN/.small-recovery-lease.ready"
MARKER="$RUN/.small-recovery-contention"
MAPPER="$ROOT/8b-to-1b-ridge-arms/normalized-k4-ridge-10-train0-319-eval320-383.safetensors"
TRAINER="$REPO/research/kv-transfer/ultravox_audio/train_ultravox_8b_to_1b_residual.py"
SUMMARY="$REPO/research/kv-transfer/ultravox_audio/summarize_overnight_results.py"
P0=""
P1=""
LEASE_PID=""
GUARD_PID=""
export PYTHONPATH="$REPO/research${PYTHONPATH:+:$PYTHONPATH}"

owner_pgid="$(ps -o pgid= -p "$$" | tr -d ' ')"
if [[ "$owner_pgid" != "$$" ]]; then
  echo "run under setsid so cleanup cannot affect another process group" >&2
  exit 64
fi
for path in "$PY" "$HELPER" "$MAPPER" "$TRAINER" "$SUMMARY" \
  "$REPO/research/router/research/real_kv_transfer/ultravox_pairs.py" \
  "$ROOT/patched-1b" "$ROOT/target-8b-openbookqa-dev" \
  "$ROOT/data/openbookqa/test-00000-of-00001.parquet"; do
  [[ -e "$path" ]] || { echo "missing required input: $path" >&2; exit 66; }
done
for output in "$RUN/8b-1b-residual-r8" "$RUN/8b-1b-residual-r32"; do
  [[ ! -e "$output" ]] || { echo "refusing to overwrite $output" >&2; exit 74; }
done

cleanup() {
  for pid in "$P0" "$P1" "$GUARD_PID" "$LEASE_PID"; do
    [[ -z "$pid" ]] || kill -TERM "$pid" 2>/dev/null || true
  done
  for pid in "$P0" "$P1" "$GUARD_PID" "$LEASE_PID"; do
    [[ -z "$pid" ]] || wait "$pid" 2>/dev/null || true
  done
  rm -f "$READY"
}
trap cleanup EXIT

rm -f "$READY" "$MARKER"
while nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -q '[0-9]'; do
  echo "JCODE_PROGRESS {\"kind\":\"indeterminate\",\"message\":\"waiting for both H100s before small-pair recovery\"}"
  sleep 30
done

"$PY" "$HELPER" \
  --devices 0,1 \
  --ready-file "$READY" \
  --contention-marker "$MARKER" \
  --expected-pgid "$owner_pgid" \
  --expected-parent-pid "$$" \
  --allocation-bytes 8589934592 \
  --poll-seconds 1 &
LEASE_PID=$!
for _ in $(seq 1 300); do
  [[ -s "$READY" ]] && break
  kill -0 "$LEASE_PID" 2>/dev/null || { wait "$LEASE_PID"; exit $?; }
  sleep 0.1
done
[[ -s "$READY" ]] || { echo "lease readiness timed out" >&2; exit 70; }

# The helper writes the marker and exits on any foreign CUDA owner. This script
# is a dedicated process-group leader, so terminating its group cannot affect
# any unrelated scheduler or GPU process.
(
  while kill -0 "$LEASE_PID" 2>/dev/null; do sleep 1; done
  [[ -f "$MARKER" ]] || exit 0
  kill -TERM -- "-$owner_pgid"
) &
GUARD_PID=$!

echo "JCODE_PROGRESS {\"kind\":\"indeterminate\",\"message\":\"training recovered rank-8 and rank-32 v0.5 8B-to-1B lanes\"}"
set +e
CUDA_VISIBLE_DEVICES=0 "$PY" "$TRAINER" \
  --mapper "$MAPPER" \
  --model-path "$ROOT/patched-1b" \
  --source-root "$ROOT/target-8b-openbookqa-dev" \
  --data-path "$ROOT/data/openbookqa/test-00000-of-00001.parquet" \
  --output-dir "$RUN/8b-1b-residual-r8" \
  --epochs 5 --rank 8 --patience 2 --seed 20260831 --device cuda:0 \
  > "$RUN/8b-1b-residual-r8.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" "$TRAINER" \
  --mapper "$MAPPER" \
  --model-path "$ROOT/patched-1b" \
  --source-root "$ROOT/target-8b-openbookqa-dev" \
  --data-path "$ROOT/data/openbookqa/test-00000-of-00001.parquet" \
  --output-dir "$RUN/8b-1b-residual-r32" \
  --epochs 5 --rank 32 --patience 2 --seed 20260831 --device cuda:0 \
  > "$RUN/8b-1b-residual-r32.log" 2>&1 &
P1=$!
wait "$P0"; R0=$?
wait "$P1"; R1=$?
set -e
P0=""
P1=""
if [[ -f "$MARKER" ]]; then
  cat "$MARKER" >&2
  exit 75
fi
if (( R0 || R1 )); then
  echo "small-pair recovery exit codes: rank8=$R0 rank32=$R1" >&2
  exit 1
fi

"$PY" "$SUMMARY" --run-root "$RUN" --output "$RUN/selection-summary.json" \
  | tee "$RUN/selection-summary.log"
"$PY" - "$RUN/selection-summary.json" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1]))
assert payload["prospective_final_opened"] is False
assert payload["waves_complete"] is True
assert payload["8b_to_1b"]["complete_candidates"] == 2
print("JCODE_CHECKPOINT " + json.dumps({
    "message": "small-pair recovery complete",
    "winner": payload["8b_to_1b"]["winner"],
}))
PY
