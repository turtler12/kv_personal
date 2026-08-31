#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/ubuntu/kv_cache}
PY=${PY:-$ROOT/research/kv-transfer/.venv/bin/python}
RESULTS=$ROOT/results/kv-transfer-speculative-20260830/high-tps-b2
MODULE=research.real_kv_transfer.qwen3_speculative_greedy_benchmark
MAPPER=$ROOT/artifacts/qwen3-8b-to-32b-20260819T030800Z/fit/mapper-k1.safetensors
PROMPTS=$RESULTS/prompts/long-confirmation-8k-prompts.txt
OUT=$RESULTS/followups

cd "$ROOT"
export PYTHONPATH="$ROOT/research:$ROOT/research/router"
export HF_HOME=/home/ubuntu/.cache/huggingface
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"

if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -Eq '[0-9]'; then
  echo "Refusing to start while another CUDA process owns an H100." >&2
  nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader >&2
  exit 75
fi

complete() {
  "$PY" - "$1" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
try:
    ok = p.is_file() and json.loads(p.read_text())["status"] == "complete"
except Exception:
    ok = False
raise SystemExit(0 if ok else 1)
PY
}

run_if_missing() {
  local output=$1
  shift
  if complete "$output"; then
    echo "skip complete $output"
    return
  fi
  "$PY" -m "$MODULE" "$@" --output "$output"
}

common=(
  --config configs/kv-transfer/qwen3-8b-to-32b.yaml
  --mapper "$MAPPER"
  --prompts-file "$PROMPTS"
  --arms mapped_cache_approximate_speculative
  --proposal-length 32
  --proposal-schedule adaptive
  --minimum-proposal-length 8
  --proposal-growth-full-streak 1
  --known-next-token-fast-path
  --bonus-token
  --mapping-mode direct
  --repair-suffix-tokens 0
  --max-new-tokens 256
  --warmups 1
  --repetitions 3
)

run_if_missing "$OUT/bf16-serial-r3.json" "${common[@]}"
run_if_missing "$OUT/bf16-pending-fusion-r3.json" "${common[@]}" --pending-token-fusion
run_if_missing "$OUT/bf16-streak2-k64-r1.json" \
  --config configs/kv-transfer/qwen3-8b-to-32b.yaml \
  --mapper "$MAPPER" \
  --prompts-file "$PROMPTS" \
  --arms mapped_cache_approximate_speculative \
  --proposal-length 64 \
  --proposal-schedule adaptive \
  --minimum-proposal-length 8 \
  --proposal-growth-full-streak 2 \
  --known-next-token-fast-path \
  --bonus-token \
  --mapping-mode direct \
  --repair-suffix-tokens 0 \
  --max-new-tokens 256 \
  --warmups 1 \
  --repetitions 1

head -n 2 "$PROMPTS" > "$OUT/long-confirmation-first2.txt"
run_if_missing "$OUT/4b-to-32b-bf16-smoke.json" \
  --config configs/kv-transfer/qwen3-4b-to-32b.yaml \
  --mapper "$MAPPER" \
  --prompts-file "$OUT/long-confirmation-first2.txt" \
  --arms native_draft_greedy native_target_greedy mapped_cache_approximate_speculative \
  --proposal-length 32 \
  --proposal-schedule adaptive \
  --minimum-proposal-length 8 \
  --proposal-growth-full-streak 1 \
  --known-next-token-fast-path \
  --bonus-token \
  --mapping-mode direct \
  --repair-suffix-tokens 0 \
  --max-new-tokens 256 \
  --warmups 1 \
  --repetitions 1

"$PY" - "$OUT" <<'PY'
import json, math, pathlib, statistics, sys
root = pathlib.Path(sys.argv[1])
def rows(name):
    return json.loads((root / name).read_text())["results"]
base = rows("bf16-serial-r3.json")
fused = rows("bf16-pending-fusion-r3.json")
key = lambda r: (r["prompt_index"], r["repetition"])
a = {key(r): r for r in base}
b = {key(r): r for r in fused}
assert a.keys() == b.keys()
ratios = [a[k]["total_latency_ms"] / b[k]["total_latency_ms"] for k in a]
report = {
    "format": "b2-followup-summary-v1",
    "fusion": {
        "all_token_arrays_equal": all(a[k]["token_ids"] == b[k]["token_ids"] for k in a),
        "paired_geometric_speed_ratio": math.exp(statistics.fmean(math.log(x) for x in ratios)),
        "paired_median_speed_ratio": statistics.median(ratios),
        "faster_pairs": sum(x > 1 for x in ratios),
        "pairs": len(ratios),
        "serial_median_tps": statistics.median(r["committed_tokens_per_second"] for r in base),
        "fused_median_tps": statistics.median(r["committed_tokens_per_second"] for r in fused),
        "fusion_events": sum(r["pending_token_fusion_count"] for r in fused),
    },
}
(root / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
print(json.dumps(report, sort_keys=True))
PY
