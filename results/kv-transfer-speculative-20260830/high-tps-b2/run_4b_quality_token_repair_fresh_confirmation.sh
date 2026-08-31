#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/ubuntu/kv_cache}
PY=${PY:-$ROOT/research/kv-transfer/.venv/bin/python}
BASE=$ROOT/results/kv-transfer-speculative-20260830/high-tps-b2
OUT=$BASE/followups/4b-quality-repair/fresh-quality
MAPPER=$ROOT/artifacts/qwen3-8b-to-32b-20260819T030800Z/fit/mapper-k1.safetensors
LEASE_READY=$OUT/.gpu-lease.ready
CONTENTION=$OUT/.contention-abort
LEASE_PID=""

mkdir -p "$OUT"
cd "$ROOT"
export PYTHONPATH="$ROOT/research:$ROOT/research/router"
export HF_HOME=/home/ubuntu/.cache/huggingface
export PYTORCH_ALLOC_CONF=expandable_segments:True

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

for tokens in 32 64; do
  echo "JCODE_CHECKPOINT {\"message\":\"Confirming fixed repair width $tokens on fresh task cases\"}"
  "$PY" -m research.real_kv_transfer.qwen3_8b_to_32b_fp8_mc_quality \
    --config configs/kv-transfer/qwen3-4b-to-32b.yaml \
    --mapper "$MAPPER" \
    --mapping-mode direct \
    --repair-suffix-tokens "$tokens" \
    --hellaswag-examples 64 \
    --piqa-examples 64 \
    --selection-namespace qwen3-4b-to-32b-bf16-repair-fresh-confirmation-20260831 \
    --source-device cuda:0 \
    --target-device cuda:1 \
    --dtype bfloat16 \
    --output "$OUT/repair-tokens-$tokens.json"
done
