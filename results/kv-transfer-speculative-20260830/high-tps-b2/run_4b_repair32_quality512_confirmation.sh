#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/ubuntu/kv_cache}
PY=${PY:-$ROOT/research/kv-transfer/.venv/bin/python}
BASE=$ROOT/results/kv-transfer-speculative-20260830/high-tps-b2
REPAIR=$BASE/followups/4b-quality-repair
OUT=$REPAIR/strict-final-confirmation
EXCLUDE=$OUT/quality-exclusions-selection-plus-strict128.json
SELECTION=$REPAIR/repair-tokens-32.json
STRICT128=$OUT/repair32-quality-strict128.json
RESULT=$OUT/repair32-quality-strict512.json
MAPPER=$ROOT/artifacts/qwen3-8b-to-32b-20260819T030800Z/fit/mapper-k1.safetensors
LEASE_READY=$OUT/.quality512-gpu-lease.ready
CONTENTION=$OUT/.quality512-contention-abort
LEASE_PID=""

mkdir -p "$OUT"
cd "$ROOT"
export PYTHONPATH="$ROOT/research:$ROOT/research/router"
export HF_HOME=/home/ubuntu/.cache/huggingface
export PYTORCH_ALLOC_CONF=expandable_segments:True
export JCODE_CODE_REVISION=${JCODE_CODE_REVISION:-1c8ae1f}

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

"$PY" - "$SELECTION" "$STRICT128" "$EXCLUDE" <<'PY'
import json
import pathlib
import sys
selection, strict, output = map(pathlib.Path, sys.argv[1:])
rows = []
seen = set()
for path in (selection, strict):
    payload = json.loads(path.read_text())
    for row in payload["rows"]:
        key = (row["task"], row["content_hash"])
        if key not in seen:
            rows.append({"task": key[0], "content_hash": key[1]})
            seen.add(key)
payload = {
    "schema_version": "qwen3-4b-repair32-quality-exclusions/v1",
    "sources": [str(selection), str(strict)],
    "cases": rows,
}
output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(json.dumps({"exclusions": len(rows), "output": str(output)}, sort_keys=True))
PY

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

echo 'JCODE_CHECKPOINT {"message":"Running independent 512-case repair-32 quality confirmation"}'
"$PY" -m research.real_kv_transfer.qwen3_8b_to_32b_fp8_mc_quality \
  --config configs/kv-transfer/qwen3-4b-to-32b.yaml \
  --mapper "$MAPPER" \
  --mapping-mode direct \
  --repair-suffix-tokens 32 \
  --hellaswag-examples 256 \
  --piqa-examples 256 \
  --selection-namespace qwen3-4b-to-32b-bf16-repair32-strict512-20260831 \
  --exclude-cases-file "$EXCLUDE" \
  --source-device cuda:0 \
  --target-device cuda:1 \
  --dtype bfloat16 \
  --output "$RESULT"

echo 'JCODE_CHECKPOINT {"message":"Independent 512-case quality confirmation complete"}'
