#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/home/ubuntu/kv_cache}
PY=${PY:-$ROOT/research/kv-transfer/.venv/bin/python}
RESULTS=$ROOT/results/kv-transfer-speculative-20260830/high-tps-b2
OUT=$RESULTS/followups/streak-confirmation
PROMPTS=$RESULTS/prompts/streak-confirmation-8k-prompts.txt
MAPPER=$ROOT/artifacts/qwen3-8b-to-32b-20260819T030800Z/fit/mapper-k1.safetensors
MODULE=research.real_kv_transfer.qwen3_speculative_greedy_benchmark
SCORER=$ROOT/results/kv-transfer-speculative-20260830/high-tps-b1/score_continuations.py

cd "$ROOT"
export PYTHONPATH="$ROOT/research:$ROOT/research/router"
export HF_HOME=/home/ubuntu/.cache/huggingface
export PYTORCH_ALLOC_CONF=expandable_segments:True
export JCODE_CODE_REVISION=${JCODE_CODE_REVISION:-6405489e5f400babf3d01a21805c985683c5af17}
mkdir -p "$OUT"

# Respect other long-running campaigns. A cooperative launcher may hold a tiny
# reservation on both devices while this process starts. Only explicitly
# declared lease PIDs are allowed; every other CUDA owner remains a hard stop.
compute_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  | tr -d ' ' | sed '/^$/d' | sort -u)
if [[ -n "$compute_pids" ]]; then
  allowed=",${JCODE_ALLOWED_GPU_PIDS:-},"
  foreign=""
  while IFS= read -r pid; do
    [[ "$allowed" == *",$pid,"* ]] || foreign+="$pid "
  done <<<"$compute_pids"
  if [[ -n "$foreign" ]]; then
    echo "Refusing to start while another CUDA process owns an H100: $foreign" >&2
    nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader >&2
    exit 75
  fi
fi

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

request_fingerprint() {
  "$PY" - "$MODULE" "$@" <<'PY'
import hashlib
import sys

digest = hashlib.sha256()
for item in sys.argv[1:]:
    digest.update(item.encode())
    digest.update(b"\0")
print(digest.hexdigest())
PY
}

run_if_missing() {
  local output=$1
  shift
  local request_hash
  request_hash=$(request_fingerprint "$@")
  local request_sidecar="$output.request.sha256"
  if complete "$output" && [[ -f "$request_sidecar" ]] && \
    [[ $(<"$request_sidecar") == "$request_hash" ]]; then
    echo "skip complete $output"
    return
  fi
  if complete "$output"; then
    echo "Refusing to reuse or overwrite $output without its matching request fingerprint." >&2
    exit 76
  fi
  "$PY" -m "$MODULE" "$@" --output "$output"
  printf '%s\n' "$request_hash" > "$request_sidecar"
}

common=(
  --config configs/kv-transfer/qwen3-8b-to-32b.yaml
  --mapper "$MAPPER"
  --prompts-file "$PROMPTS"
  --arms mapped_cache_approximate_speculative
  --proposal-schedule adaptive
  --minimum-proposal-length 8
  --known-next-token-fast-path
  --bonus-token
  --mapping-mode direct
  --repair-suffix-tokens 0
  --max-new-tokens 256
  --warmups 1
  --repetitions 3
)

K32=$OUT/k32-streak1-r3.json
K64=$OUT/k64-streak2-r3.json
run_if_missing "$K32" "${common[@]}" \
  --proposal-length 32 \
  --proposal-growth-full-streak 1
run_if_missing "$K64" "${common[@]}" \
  --proposal-length 64 \
  --proposal-growth-full-streak 2

for name in k32-streak1-r3 k64-streak2-r3; do
  input=$OUT/$name.json
  nll=$OUT/$name-target-nll.json
  if ! complete "$nll"; then
    "$PY" "$SCORER" \
      --input "$input" \
      --prompts-file "$PROMPTS" \
      --output "$nll" \
      --device cuda:1
  fi
done

"$PY" - "$K32" "$K64" "$OUT/summary.json" <<'PY'
import hashlib
import json
import math
import pathlib
import random
import statistics
import sys

base_path, candidate_path, output_path = map(pathlib.Path, sys.argv[1:])
base = json.loads(base_path.read_text())
candidate = json.loads(candidate_path.read_text())
base_nll_path = base_path.with_name(f"{base_path.stem}-target-nll.json")
candidate_nll_path = candidate_path.with_name(
    f"{candidate_path.stem}-target-nll.json"
)
base_nll = json.loads(base_nll_path.read_text())["summary"][
    "mapped_cache_approximate_speculative"
]["macro_mean_target_nll"]
candidate_nll = json.loads(candidate_nll_path.read_text())["summary"][
    "mapped_cache_approximate_speculative"
]["macro_mean_target_nll"]
key = lambda row: (int(row["prompt_index"]), int(row["repetition"]))
a = {key(row): row for row in base["results"]}
b = {key(row): row for row in candidate["results"]}
assert a.keys() == b.keys()
ratios = {
    index: statistics.fmean(
        a[(index, repetition)]["total_latency_ms"]
        / b[(index, repetition)]["total_latency_ms"]
        for repetition in range(3)
    )
    for index in range(base["prompt_count"])
}
values = list(ratios.values())
rng = random.Random(20260831)
bootstrap = []
for _ in range(10_000):
    sample = [values[rng.randrange(len(values))] for _ in values]
    bootstrap.append(math.exp(statistics.fmean(math.log(value) for value in sample)))
bootstrap.sort()
all_keys = sorted(a)
report = {
    "schema_version": "kv-transfer-streak-confirmation/v1",
    "status": "complete",
    "definition": "Paired k32/streak1 versus k64/streak2 mapped-cache runs on a fourth disjoint prompt split; speed ratio above one favors k64/streak2.",
    "inputs": {
        "k32": {"path": str(base_path), "sha256": hashlib.sha256(base_path.read_bytes()).hexdigest()},
        "k64": {"path": str(candidate_path), "sha256": hashlib.sha256(candidate_path.read_bytes()).hexdigest()},
    },
    "paired_prompt_geometric_speed_ratio": math.exp(
        statistics.fmean(math.log(value) for value in values)
    ),
    "paired_prompt_bootstrap_95_ci": [bootstrap[249], bootstrap[9749]],
    "faster_prompts": sum(value > 1 for value in values),
    "prompt_count": len(values),
    "run_pairs": len(all_keys),
    "all_token_arrays_equal": all(a[item]["token_ids"] == b[item]["token_ids"] for item in all_keys),
    "exact_token_array_pairs": sum(a[item]["token_ids"] == b[item]["token_ids"] for item in all_keys),
    "k32_median_tps": statistics.median(row["committed_tokens_per_second"] for row in a.values()),
    "k64_median_tps": statistics.median(row["committed_tokens_per_second"] for row in b.values()),
    "k32_acceptance": sum(row["draft_accepted"] for row in a.values()) / sum(row["draft_proposed"] for row in a.values()),
    "k64_acceptance": sum(row["draft_accepted"] for row in b.values()) / sum(row["draft_proposed"] for row in b.values()),
    "k32_macro_mean_target_nll": base_nll,
    "k64_macro_mean_target_nll": candidate_nll,
    "k64_minus_k32_target_nll": candidate_nll - base_nll,
    "promoted": bootstrap[249] > 1.0 and candidate_nll <= base_nll + 1e-12,
    "promotion_gate": "Promote only if the prompt-cluster bootstrap lower bound exceeds 1.0 and the target-NLL result is not worse.",
}
output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
print(json.dumps(report, sort_keys=True))
PY

# The 4B mapper argument is required by the public API but is inert in direct
# mode. The result must be described as nearest-depth cache copying, not as a
# learned 4B-to-32B map.
SMOKE_PROMPTS=$OUT/4b-smoke-prompts.txt
SMOKE=$OUT/4b-to-32b-bf16-smoke.json
SMOKE_NLL=$OUT/4b-to-32b-bf16-smoke-target-nll.json
head -n 2 "$PROMPTS" > "$SMOKE_PROMPTS"
run_if_missing "$SMOKE" \
  --config configs/kv-transfer/qwen3-4b-to-32b.yaml \
  --mapper "$MAPPER" \
  --prompts-file "$SMOKE_PROMPTS" \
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

if ! complete "$SMOKE_NLL"; then
  "$PY" "$SCORER" \
    --input "$SMOKE" \
    --prompts-file "$SMOKE_PROMPTS" \
    --output "$SMOKE_NLL" \
    --device cuda:1
fi

"$PY" - "$SMOKE" "$SMOKE_NLL" "$OUT/4b-to-32b-bf16-smoke-summary.json" <<'PY'
import json
import pathlib
import statistics
import sys

benchmark_path, nll_path, output_path = map(pathlib.Path, sys.argv[1:])
benchmark = json.loads(benchmark_path.read_text())
nll = json.loads(nll_path.read_text())
grouped = {}
for row in benchmark["results"]:
    grouped.setdefault(row["arm"], []).append(row)
tokens = {
    (row["arm"], int(row["prompt_index"])): row["token_ids"]
    for row in benchmark["results"]
}
arms = {}
for arm, rows in sorted(grouped.items()):
    arm_summary = {
        "median_ttft_ms": statistics.median(row["ttft_ms"] for row in rows),
        "median_total_latency_ms": statistics.median(
            row["total_latency_ms"] for row in rows
        ),
        "median_tps": statistics.median(
            row["committed_tokens_per_second"] for row in rows
        ),
        "macro_mean_target_nll": nll["summary"][arm][
            "macro_mean_target_nll"
        ],
    }
    if arm == "mapped_cache_approximate_speculative":
        arm_summary["draft_acceptance"] = sum(
            row["draft_accepted"] for row in rows
        ) / sum(row["draft_proposed"] for row in rows)
        arm_summary["exact_native_4b_prompts"] = sum(
            tokens[(arm, index)] == tokens[("native_draft_greedy", index)]
            for index in range(benchmark["prompt_count"])
        )
        arm_summary["exact_native_32b_prompts"] = sum(
            tokens[(arm, index)] == tokens[("native_target_greedy", index)]
            for index in range(benchmark["prompt_count"])
        )
    arms[arm] = arm_summary
output = {
    "schema_version": "kv-transfer-4b-smoke-summary/v1",
    "status": "complete",
    "prompt_count": benchmark["prompt_count"],
    "mapping_semantics": "Direct normalized-depth nearest-layer KV copy; the required 8B mapper argument is inert metadata and no learned coefficients are used.",
    "limitation": "Two-prompt smoke for draft-size triage, not confirmation evidence.",
    "arms": arms,
}
output_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
print(json.dumps(output, sort_keys=True))
PY
