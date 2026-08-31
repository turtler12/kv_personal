#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/ubuntu/kv_cache}
PY=${PY:-$ROOT/research/kv-transfer/.venv/bin/python}
BASE=$ROOT/results/kv-transfer-speculative-20260830/high-tps-b2
OUT=$BASE/followups/4b-quality-repair/strict-final-confirmation
SCHEDULE=$BASE/followups/4b-quality-repair/schedule-selection/summary.json
SCHEDULE_DIR=$BASE/followups/4b-quality-repair/schedule-selection
SCHEDULE_COMBINED=$SCHEDULE_DIR/combined-for-target-nll.json
SCHEDULE_NLL=$SCHEDULE_DIR/combined-target-nll.json
SCHEDULE_QUALITY=$SCHEDULE_DIR/quality-aware-summary.json
PROMPTS=$BASE/prompts/repair32-final-8k-prompts.txt
EXCLUDE=$BASE/followups/4b-quality-repair/repair-tokens-32.json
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
export JCODE_CODE_REVISION=${JCODE_CODE_REVISION:-dda1b899c0117adb9a5e7625d811d49f13bc8bcb}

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

[[ -s "$SCHEDULE" ]] || { echo "Missing completed schedule summary: $SCHEDULE" >&2; exit 66; }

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

echo 'JCODE_CHECKPOINT {"message":"Scoring proposal schedules once under native 32B BF16"}'
"$PY" "$SCHEDULE_DIR/select_with_target_nll.py" prepare \
  --directory "$SCHEDULE_DIR" \
  --output "$SCHEDULE_COMBINED"
"$PY" "$SCORER" \
  --input "$SCHEDULE_COMBINED" \
  --prompts-file "$BASE/prompts/selection-8k-prompts.txt" \
  --output "$SCHEDULE_NLL" \
  --device cuda:1
"$PY" "$SCHEDULE_DIR/select_with_target_nll.py" select \
  --directory "$SCHEDULE_DIR" \
  --nll "$SCHEDULE_NLL" \
  --output "$SCHEDULE_QUALITY"
read -r MINIMUM MAXIMUM CANDIDATE < <("$PY" - "$SCHEDULE_QUALITY" <<'PY'
import json, sys
payload=json.load(open(sys.argv[1]))
if payload.get("status") != "complete": raise SystemExit("quality-aware schedule selection incomplete")
row=payload["selected"]
print(row["minimum_proposal_length"], row["maximum_proposal_length"], row["name"])
PY
)

QUALITY=$OUT/repair32-quality-strict128.json
RUN=$OUT/repair32-${CANDIDATE}-long-r3.json
NLL=$OUT/repair32-${CANDIDATE}-long-r3-target-nll.json

echo 'JCODE_CHECKPOINT {"message":"Running strictly disjoint 128-case repair-32 quality confirmation"}'
"$PY" -m research.real_kv_transfer.qwen3_8b_to_32b_fp8_mc_quality \
  --config configs/kv-transfer/qwen3-4b-to-32b.yaml \
  --mapper "$MAPPER" \
  --mapping-mode direct \
  --repair-suffix-tokens 32 \
  --hellaswag-examples 64 \
  --piqa-examples 64 \
  --selection-namespace qwen3-4b-to-32b-bf16-repair32-strict-final-20260831 \
  --exclude-cases-file "$EXCLUDE" \
  --source-device cuda:0 \
  --target-device cuda:1 \
  --dtype bfloat16 \
  --output "$QUALITY"

echo "JCODE_CHECKPOINT {\"message\":\"Running final ${CANDIDATE} repair-32 latency confirmation on the frozen 100k split\"}"
"$PY" -m research.real_kv_transfer.qwen3_speculative_greedy_benchmark \
  --config configs/kv-transfer/qwen3-4b-to-32b.yaml \
  --mapper "$MAPPER" \
  --prompts-file "$PROMPTS" \
  --arms native_draft_greedy native_target_greedy mapped_cache_approximate_speculative \
  --proposal-length "$MAXIMUM" \
  --proposal-schedule adaptive \
  --minimum-proposal-length "$MINIMUM" \
  --proposal-growth-full-streak 1 \
  --known-next-token-fast-path \
  --bonus-token \
  --mapping-mode direct \
  --repair-suffix-tokens 32 \
  --max-new-tokens 256 \
  --warmups 1 \
  --repetitions 3 \
  --output "$RUN"

echo 'JCODE_CHECKPOINT {"message":"Scoring final repair-32 continuations under native 32B BF16"}'
"$PY" "$SCORER" --input "$RUN" --prompts-file "$PROMPTS" --output "$NLL" --device cuda:1

echo "JCODE_CHECKPOINT {\"message\":\"Strict final confirmation complete for ${CANDIDATE}\"}"
