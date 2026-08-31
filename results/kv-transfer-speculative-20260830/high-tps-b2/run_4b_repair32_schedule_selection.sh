#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/ubuntu/kv_cache}
PY=${PY:-$ROOT/research/kv-transfer/.venv/bin/python}
BASE=$ROOT/results/kv-transfer-speculative-20260830/high-tps-b2
OUT=$BASE/followups/4b-quality-repair/schedule-selection
PROMPTS=$BASE/prompts/selection-8k-prompts.txt
MAPPER=$ROOT/artifacts/qwen3-8b-to-32b-20260819T030800Z/fit/mapper-k1.safetensors
MODULE=research.real_kv_transfer.qwen3_speculative_greedy_benchmark
LEASE_READY=$OUT/.gpu-lease.ready
CONTENTION=$OUT/.contention-abort
LEASE_PID=""

mkdir -p "$OUT"
cd "$ROOT"
export PYTHONPATH="$ROOT/research:$ROOT/research/router"
export HF_HOME=/home/ubuntu/.cache/huggingface
export PYTORCH_ALLOC_CONF=expandable_segments:True
export JCODE_CODE_REVISION=${JCODE_CODE_REVISION:-f01678c}

cleanup() {
  if [[ -n "$LEASE_PID" ]]; then
    kill "$LEASE_PID" 2>/dev/null || true
    for _ in $(seq 1 50); do
      kill -0 "$LEASE_PID" 2>/dev/null || break
      sleep 0.1
    done
    kill -KILL "$LEASE_PID" 2>/dev/null || true
    wait "$LEASE_PID" 2>/dev/null || true
  fi
  rm -f "$LEASE_READY"
}
trap cleanup EXIT

if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -Eq '[0-9]'; then
  echo "Refusing to start while another CUDA process owns an H100." >&2
  exit 75
fi
owner_pgid="$(ps -o pgid= -p "$$" | tr -d ' ')"
rm -f "$LEASE_READY" "$CONTENTION"
"$PY" "$BASE/gpu_dual_lease.py" \
  --devices 0,1 \
  --ready-file "$LEASE_READY" \
  --contention-marker "$CONTENTION" \
  --expected-pgid "$owner_pgid" \
  --expected-parent-pid "$$" \
  --allocation-bytes 1 \
  --poll-seconds 1 &
LEASE_PID=$!
for _ in $(seq 1 300); do
  [[ -s "$LEASE_READY" ]] && break
  kill -0 "$LEASE_PID" 2>/dev/null || { echo "Dual-H100 lease failed." >&2; exit 75; }
  sleep 0.1
done
[[ -s "$LEASE_READY" ]] || { echo "Dual-H100 lease readiness timed out." >&2; exit 75; }

complete() {
  "$PY" - "$1" <<'PY'
import json
import pathlib
import sys
path = pathlib.Path(sys.argv[1])
try:
    ready = path.is_file() and json.loads(path.read_text())["status"] == "complete"
except Exception:
    ready = False
raise SystemExit(0 if ready else 1)
PY
}

run_candidate() {
  local name=$1
  local minimum=$2
  local maximum=$3
  local output="$OUT/$name.json"
  if complete "$output"; then
    echo "JCODE_CHECKPOINT {\"message\":\"Skipping complete schedule $name\"}"
    return
  fi
  echo "JCODE_CHECKPOINT {\"message\":\"Testing repair-32 schedule $name\"}"
  "$PY" -m "$MODULE" \
    --config configs/kv-transfer/qwen3-4b-to-32b.yaml \
    --mapper "$MAPPER" \
    --prompts-file "$PROMPTS" \
    --arms mapped_cache_approximate_speculative \
    --proposal-length "$maximum" \
    --proposal-schedule adaptive \
    --minimum-proposal-length "$minimum" \
    --proposal-growth-full-streak 1 \
    --known-next-token-fast-path \
    --bonus-token \
    --mapping-mode direct \
    --repair-suffix-tokens 32 \
    --max-new-tokens 256 \
    --warmups 1 \
    --repetitions 1 \
    --output "$output"
}

# The baseline is rerun in the same process-order campaign so ratios are not
# inferred from a different period of GPU contention.
run_candidate min8-max32 8 32
run_candidate min4-max32 4 32
run_candidate min2-max32 2 32
run_candidate min4-max16 4 16
run_candidate min2-max16 2 16
run_candidate min4-max24 4 24

"$PY" "$OUT/analyze.py"
