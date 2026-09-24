#!/usr/bin/env bash
set -euo pipefail

repo=/home/ubuntu/kv_cache_llama_8b_70b_20260923
python=/home/ubuntu/ultravox-live-venv/bin/python
run_root=/home/ubuntu/kv-runs/llama-8b-to-70b
freeze_dir="$run_root/helmet-longqa-full229"
cases="$freeze_dir/cases.jsonl"
controls="$run_root/sparse-exact-controls-ruler80-v4.json"
source_artifact="$run_root/helmet-longqa-full229-source.json"
target_artifact="$run_root/helmet-longqa-full229-target.json"
report="$run_root/helmet-longqa-full229-report.json"

cd "$repo"

while [[ ! -s "$cases" ]]; do
  if ! tmux has-session -t helmet-freeze 2>/dev/null; then
    echo "HELMET freeze ended without cases.jsonl" >&2
    exit 1
  fi
  sleep 30
done

PYTHONPATH=research "$python" - "$cases" <<'PY'
import sys
from pathlib import Path
from router.research.real_kv_transfer.helmet_longqa import validate_cases
from router.research.real_kv_transfer.ruler_recall import read_jsonl

cases = read_jsonl(Path(sys.argv[1]))
validate_cases(cases)
if len(cases) != 229:
    raise SystemExit(f"expected 229 HELMET cases, found {len(cases)}")
print("validated HELMET cases", len(cases))
PY

while true; do
  if "$python" - "$controls" <<'PY'
import json
import sys
from pathlib import Path

artifact = json.loads(Path(sys.argv[1]).read_text())
raise SystemExit(0 if artifact.get("complete") is True else 1)
PY
  then
    while tmux has-session -t kv-controls-final 2>/dev/null; do
      sleep 5
    done
    sleep 15
    break
  fi
  if ! tmux has-session -t kv-controls-final 2>/dev/null; then
    echo "RULER controls ended incomplete" >&2
    exit 1
  fi
  sleep 30
done

PYTHONPATH=research "$python" -m \
  router.research.real_kv_transfer.llama_8b_to_70b_sequential_longbench_v2 \
  source \
  --cases "$cases" \
  --output "$source_artifact" \
  --block-size 64 \
  --selected-token-budget 39680 \
  --selected-token-fraction 0.25 \
  --category-selected-token-fraction '{"Single-Document QA":0.395}' \
  --min-selected-token-budget 1536 \
  --raw-head 128 \
  --raw-tail 128 \
  --attention-layer-count 4 \
  --prefill-chunk-size 2048 \
  --attention-query-chunk-size 16 \
  --block-halo 8 \
  --selector-query-tail-tokens 0 \
  --selection-mode mean \
  --source-logit-weight 0.0 \
  --category-source-logit-weight \
    '{"Multi-Document QA":0.15,"Single-Document QA":0.4}' \
  --source-max-memory '{"1":"50GiB","cpu":"300GiB"}'

PYTHONPATH=research "$python" -m \
  router.research.real_kv_transfer.llama_8b_to_70b_sequential_longbench_v2 \
  target \
  --cases "$cases" \
  --source-artifact "$source_artifact" \
  --output "$target_artifact" \
  --target-max-memory '{"0":"16GiB","1":"50GiB","cpu":"300GiB"}'

PYTHONPATH=research "$python" -m \
  router.research.real_kv_transfer.helmet_longqa score \
  --cases "$cases" \
  --artifact "$target_artifact" \
  --output "$report" \
  --bootstrap-seed 42 \
  --bootstrap-samples 10000

sha256sum "$cases" "$source_artifact" "$target_artifact" "$report"
