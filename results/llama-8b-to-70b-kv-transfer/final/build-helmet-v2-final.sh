#!/usr/bin/env bash
set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
result_root="$repo_root/results/llama-8b-to-70b-kv-transfer"
remote_dir="$result_root/remote"
benchmark_dir="$result_root/benchmarks"
final_dir="$result_root/final"

ruler="$remote_dir/sparse-exact-ruler-full80-b1536-halo8-clean256.json"
ruler_cases="$benchmark_dir/ruler-8192-full80.jsonl"
controls="$remote_dir/sparse-exact-controls-ruler80-v4.json"
helmet_target="$remote_dir/helmet-longqa-full229-target.json"
helmet_report="$remote_dir/helmet-longqa-full229-report.json"
helmet_cases="$benchmark_dir/helmet-longqa-full229/cases.jsonl"
helmet_freeze="$benchmark_dir/helmet-longqa-full229/manifest.json"
method_lock="$final_dir/helmet-full229-run-lock.json"
manifest="$final_dir/manifest.json"
acceptance="$final_dir/acceptance.json"

PYTHONPATH="$repo_root/research" pytest -q \
  "$repo_root/research/tests/real_kv_transfer/test_helmet_longqa.py" \
  "$repo_root/research/tests/real_kv_transfer/test_llama_8b_to_70b_sequential_longbench_v2.py" \
  "$repo_root/research/tests/real_kv_transfer/test_llama_8b_to_70b_saliency_longbench_v2.py" \
  "$repo_root/research/tests/real_kv_transfer/test_llama_8b_to_70b_manifest.py" \
  "$repo_root/research/tests/real_kv_transfer/test_llama_8b_to_70b_acceptance.py"

read -r native_peak mapped_peak < <(
  python - "$helmet_target" <<'PY'
import json
import sys
from pathlib import Path

artifact = json.loads(Path(sys.argv[1]).read_text())
peaks = {}
for row in artifact["rows"]:
    variant = row["variant"]
    values = row["peak_cuda_allocated_bytes"].values()
    peaks[variant] = max(peaks.get(variant, 0), sum(int(value) for value in values))
print(peaks["target_native"] / 2**30, peaks["saliency_repaired_kv"] / 2**30)
PY
)

sha256() {
  shasum -a 256 "$1" | awk '{print $1}'
}

PYTHONPATH="$repo_root/research" python -m \
  router.research.real_kv_transfer.llama_8b_to_70b_manifest \
  --schema-version llama-8b-to-70b-kv-final-manifest/v2 \
  --ruler "$ruler" \
  --helmet-target "$helmet_target" \
  --helmet-report "$helmet_report" \
  --controls "$controls" \
  --ruler-cases "$ruler_cases" \
  --helmet-cases "$helmet_cases" \
  --freeze-manifest "$helmet_freeze" \
  --method-lock "$method_lock" \
  --expected-ruler-artifact-sha256 "$(sha256 "$ruler")" \
  --expected-helmet-target-artifact-sha256 "$(sha256 "$helmet_target")" \
  --expected-helmet-report-sha256 "$(sha256 "$helmet_report")" \
  --expected-controls-artifact-sha256 "$(sha256 "$controls")" \
  --expected-ruler-cases-sha256 "$(sha256 "$ruler_cases")" \
  --expected-helmet-cases-sha256 "$(sha256 "$helmet_cases")" \
  --expected-freeze-manifest-sha256 "$(sha256 "$helmet_freeze")" \
  --expected-method-lock-sha256 "$(sha256 "$method_lock")" \
  --native-peak-gpu-memory-gib "$native_peak" \
  --mapped-peak-gpu-memory-gib "$mapped_peak" \
  --regression-tests-passed \
  --output "$manifest"

PYTHONPATH="$repo_root/research" python -m \
  router.research.real_kv_transfer.llama_8b_to_70b_acceptance \
  --manifest "$manifest" \
  --output "$acceptance"

shasum -a 256 "$manifest" "$acceptance"
