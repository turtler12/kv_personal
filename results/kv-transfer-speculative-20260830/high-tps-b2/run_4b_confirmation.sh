#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/ubuntu/kv_cache}
PY=${PY:-$ROOT/research/kv-transfer/.venv/bin/python}
BASE=$ROOT/results/kv-transfer-speculative-20260830/high-tps-b2
OUT=$BASE/followups/4b-confirmation
PROMPTS=$BASE/prompts/4b-confirmation-8k-prompts.txt
MAPPER=$ROOT/artifacts/qwen3-8b-to-32b-20260819T030800Z/fit/mapper-k1.safetensors
MODULE=research.real_kv_transfer.qwen3_speculative_greedy_benchmark
SCORER=$ROOT/results/kv-transfer-speculative-20260830/high-tps-b1/score_continuations.py
LEASE_HELPER=$BASE/gpu_dual_lease.py
LEASE_READY=$OUT/.gpu-lease.ready
CONTENTION=$OUT/.contention-abort
LEASE_PID=""

mkdir -p "$OUT"
cd "$ROOT"
export PYTHONPATH="$ROOT/research:$ROOT/research/router"
export HF_HOME=/home/ubuntu/.cache/huggingface
export PYTORCH_ALLOC_CONF=expandable_segments:True
export JCODE_CODE_REVISION=${JCODE_CODE_REVISION:-f8e3670}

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
"$PY" "$LEASE_HELPER" \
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

common=(
  --mapper "$MAPPER"
  --prompts-file "$PROMPTS"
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
  --repetitions 1
)

FOUR=$OUT/4b-three-arm.json
FOUR_NLL=$OUT/4b-three-arm-target-nll.json
EIGHT=$OUT/8b-two-arm.json
EIGHT_NLL=$OUT/8b-two-arm-target-nll.json

"$PY" -m "$MODULE" \
  --config configs/kv-transfer/qwen3-4b-to-32b.yaml \
  --arms native_draft_greedy native_target_greedy mapped_cache_approximate_speculative \
  "${common[@]}" \
  --output "$FOUR"
"$PY" "$SCORER" --input "$FOUR" --prompts-file "$PROMPTS" --output "$FOUR_NLL" --device cuda:1

"$PY" -m "$MODULE" \
  --config configs/kv-transfer/qwen3-8b-to-32b.yaml \
  --arms native_draft_greedy mapped_cache_approximate_speculative \
  "${common[@]}" \
  --output "$EIGHT"
"$PY" "$SCORER" --input "$EIGHT" --prompts-file "$PROMPTS" --output "$EIGHT_NLL" --device cuda:1

"$PY" - "$FOUR" "$FOUR_NLL" "$EIGHT" "$EIGHT_NLL" "$OUT/summary.json" <<'PY'
import hashlib
import json
import math
import pathlib
import random
import statistics
import sys

four_path, four_nll_path, eight_path, eight_nll_path, output_path = map(pathlib.Path, sys.argv[1:])
four = json.loads(four_path.read_text())
eight = json.loads(eight_path.read_text())
four_nll = json.loads(four_nll_path.read_text())["summary"]
eight_nll = json.loads(eight_nll_path.read_text())["summary"]

def by_arm(payload, name):
    return [row for row in payload["results"] if row["arm"] == name]

def summarize(payload, nll, name):
    rows = by_arm(payload, name)
    result = {
        "median_ttft_ms": statistics.median(row["ttft_ms"] for row in rows),
        "median_total_latency_ms": statistics.median(row["total_latency_ms"] for row in rows),
        "median_tps": statistics.median(row["committed_tokens_per_second"] for row in rows),
        "macro_mean_target_nll": nll[name]["macro_mean_target_nll"],
    }
    if name == "mapped_cache_approximate_speculative":
        result["draft_acceptance"] = sum(row["draft_accepted"] for row in rows) / sum(row["draft_proposed"] for row in rows)
    return result

def tokens(payload, name):
    return {int(row["prompt_index"]): row["token_ids"] for row in by_arm(payload, name)}

m4 = by_arm(four, "mapped_cache_approximate_speculative")
m8 = by_arm(eight, "mapped_cache_approximate_speculative")
index4 = {int(row["prompt_index"]): row for row in m4}
index8 = {int(row["prompt_index"]): row for row in m8}
indices = sorted(index4)
assert indices == sorted(index8) == list(range(four["prompt_count"]))
speed_ratios = [index8[index]["total_latency_ms"] / index4[index]["total_latency_ms"] for index in indices]
ttft_ratios = [index8[index]["ttft_ms"] / index4[index]["ttft_ms"] for index in indices]
nll_delta = eight_nll["mapped_cache_approximate_speculative"]["macro_mean_target_nll"] - four_nll["mapped_cache_approximate_speculative"]["macro_mean_target_nll"]
rng = random.Random(20260831)
bootstrap = []
for _ in range(10_000):
    sample = [speed_ratios[rng.randrange(len(speed_ratios))] for _ in speed_ratios]
    bootstrap.append(math.exp(statistics.fmean(math.log(value) for value in sample)))
bootstrap.sort()

t4 = tokens(four, "native_target_greedy")
d4 = tokens(four, "native_draft_greedy")
a4 = tokens(four, "mapped_cache_approximate_speculative")
d8 = tokens(eight, "native_draft_greedy")
a8 = tokens(eight, "mapped_cache_approximate_speculative")
exact = lambda left, right: sum(left[index] == right[index] for index in indices)
report = {
    "schema_version": "kv-transfer-4b-confirmation/v1",
    "status": "complete",
    "prompt_count": len(indices),
    "generated_tokens_per_prompt": 256,
    "timing_repetitions": 1,
    "mapping_semantics": "Direct normalized-depth nearest-layer KV copy; no learned mapper coefficients are used.",
    "arms": {
        "native_4b": summarize(four, four_nll, "native_draft_greedy"),
        "mapped_4b_to_32b": summarize(four, four_nll, "mapped_cache_approximate_speculative"),
        "native_8b": summarize(eight, eight_nll, "native_draft_greedy"),
        "mapped_8b_to_32b": summarize(eight, eight_nll, "mapped_cache_approximate_speculative"),
        "native_32b": summarize(four, four_nll, "native_target_greedy"),
    },
    "paired_mapped_4b_vs_mapped_8b": {
        "geometric_total_latency_speedup": math.exp(statistics.fmean(math.log(value) for value in speed_ratios)),
        "prompt_bootstrap_95_ci": [bootstrap[249], bootstrap[9749]],
        "faster_prompts": sum(value > 1 for value in speed_ratios),
        "geometric_ttft_speedup": math.exp(statistics.fmean(math.log(value) for value in ttft_ratios)),
        "target_nll_reduction_8b_minus_4b": nll_delta,
    },
    "exact_prompt_outputs": {
        "mapped_4b_equals_native_4b": exact(a4, d4),
        "mapped_4b_equals_native_32b": exact(a4, t4),
        "mapped_8b_equals_native_8b": exact(a8, d8),
        "mapped_8b_equals_native_32b": exact(a8, t4),
        "mapped_4b_equals_mapped_8b": exact(a4, a8),
    },
    "inputs": {
        path.name: {"path": str(path), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in (four_path, four_nll_path, eight_path, eight_nll_path)
    },
    "limitation": "Eight-prompt confirmation with one timing repetition in fixed sequential arm order. NLL is a native-target likelihood proxy, not human quality. Mapped generation is approximate and not native-32B authoritative.",
}
output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
print(json.dumps(report, sort_keys=True))
PY
