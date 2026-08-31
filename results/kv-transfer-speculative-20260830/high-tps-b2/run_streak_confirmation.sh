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
mkdir -p "$OUT"

# Respect the other long-running campaign. The lease helper itself is a CUDA
# process, so this gate catches both active training and a reserved GPU window.
if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -Eq '[0-9]'; then
  echo "Refusing to start while another CUDA process owns an H100." >&2
  nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader >&2
  exit 75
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
    "k32_acceptance": sum(row["accepted_draft_tokens"] for row in a.values()) / sum(row["proposed_draft_tokens"] for row in a.values()),
    "k64_acceptance": sum(row["accepted_draft_tokens"] for row in b.values()) / sum(row["proposed_draft_tokens"] for row in b.values()),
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
FOUR_PROMPTS=$OUT/4b-smoke-prompts.txt
head -n 2 "$PROMPTS" > "$FOUR_PROMPTS"
run_if_missing "$OUT/4b-to-32b-bf16-smoke.json" \
  --config configs/kv-transfer/qwen3-4b-to-32b.yaml \
  --mapper "$MAPPER" \
  --prompts-file "$FOUR_PROMPTS" \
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
