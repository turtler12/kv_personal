#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/ubuntu/kv_cache}
PY=${PY:-$ROOT/research/kv-transfer/.venv/bin/python}
BASE=$ROOT/results/kv-transfer-speculative-20260830/high-tps-b2
OUT=$BASE/followups/4b-quality-repair/final-confirmation
PROMPTS=$BASE/prompts/final-confirmation-8k-prompts.txt
MAPPER=$ROOT/artifacts/qwen3-8b-to-32b-20260819T030800Z/fit/mapper-k1.safetensors
SCORER=$ROOT/results/kv-transfer-speculative-20260830/high-tps-b1/score_continuations.py
LEASE_READY=$OUT/.gpu-lease.ready
CONTENTION=$OUT/.contention-abort
LEASE_PID=""

mkdir -p "$OUT"
cd "$ROOT"
export PYTHONPATH="$ROOT/research:$ROOT/research/router"
export HF_HOME=/home/ubuntu/.cache/huggingface
export PYTORCH_ALLOC_CONF=expandable_segments:True
export JCODE_CODE_REVISION=${JCODE_CODE_REVISION:-627055d}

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

QUALITY=$OUT/repair32-quality-fresh128.json
RUN=$OUT/repair32-long-r3.json
NLL=$OUT/repair32-long-r3-target-nll.json

echo 'JCODE_CHECKPOINT {"message":"Running fresh 128-case repair-32 quality confirmation"}'
"$PY" -m research.real_kv_transfer.qwen3_8b_to_32b_fp8_mc_quality \
  --config configs/kv-transfer/qwen3-4b-to-32b.yaml \
  --mapper "$MAPPER" \
  --mapping-mode direct \
  --repair-suffix-tokens 32 \
  --hellaswag-examples 64 \
  --piqa-examples 64 \
  --selection-namespace qwen3-4b-to-32b-bf16-repair32-final-20260831 \
  --source-device cuda:0 \
  --target-device cuda:1 \
  --dtype bfloat16 \
  --output "$QUALITY"

echo 'JCODE_CHECKPOINT {"message":"Running repeated eight-prompt repair-32 latency confirmation"}'
"$PY" -m research.real_kv_transfer.qwen3_speculative_greedy_benchmark \
  --config configs/kv-transfer/qwen3-4b-to-32b.yaml \
  --mapper "$MAPPER" \
  --prompts-file "$PROMPTS" \
  --arms native_draft_greedy native_target_greedy mapped_cache_approximate_speculative \
  --proposal-length 32 \
  --proposal-schedule adaptive \
  --minimum-proposal-length 8 \
  --proposal-growth-full-streak 1 \
  --known-next-token-fast-path \
  --bonus-token \
  --mapping-mode direct \
  --repair-suffix-tokens 32 \
  --max-new-tokens 256 \
  --warmups 1 \
  --repetitions 3 \
  --output "$RUN"

echo 'JCODE_CHECKPOINT {"message":"Scoring repair-32 continuations under native 32B"}'
"$PY" "$SCORER" --input "$RUN" --prompts-file "$PROMPTS" --output "$NLL" --device cuda:1
