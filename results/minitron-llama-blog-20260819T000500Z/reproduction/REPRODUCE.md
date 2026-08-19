# Exact reproduction commands

These commands reproduce the final evaluation from the frozen inputs without overwriting the original campaign. They assume the repository is at `/home/ubuntu/kv_cache`, the two H100s are `cuda:0` and `cuda:1`, and the pinned Hugging Face assets are already present.

```bash
set -u
REPO=/home/ubuntu/kv_cache
INPUT_ROOT=/home/ubuntu/kv-runs/minitron-llama-blog-20260819T000500Z
REPRO_ROOT=/home/ubuntu/kv-runs/minitron-llama-blog-repro-$(date -u +%Y%m%dT%H%M%SZ)
FIT_RUN=/home/ubuntu/kv-runs/llama31-minitron-bidirectional-20260817T235930Z/minitron-4b-to-llama-8b/ridge
PY=$REPO/research/kv-transfer/.venv/bin/python
export PYTHONPATH=$REPO/research:$REPO/research/router
export HF_HOME=/home/ubuntu/kv-transfer-local/huggingface
export HF_HUB_CACHE=$HF_HOME/hub
mkdir -p "$REPRO_ROOT"/{ruler,longbench,ttft,report}

# Frozen-input integrity.
sha256sum \
  "$INPUT_ROOT/ruler/frozen/cases.jsonl" \
  "$INPUT_ROOT/longbench/frozen-v6/cases.jsonl" \
  "$INPUT_ROOT/frozen/fitted-pipeline-config.yaml" \
  "$INPUT_ROOT/frozen/optimized_mapped-checkpoint-step-00120-scale-0.75.pt"
# Expected respectively:
# e1f6bad8e2378db4eec122ad0aa32b11289f3221fb150e640dfd1f22dacbd770
# b9c3b32bd2d6d3c00f00daa2f37e6c131d065e13757c379f3fbef466fe72641c
# b8ad36fdd5d61d63d02e622b715425e857d0994b07abfec5193bbb2cab504bf0
# 08823ce07f75815d1b628eebc3a78fea910ffefb3201506938e2458de6b3e32f

# A. Official pinned RULER NIAH, 240 cases x six arms, 128-token budget.
# The case pool was generated with NVIDIA RULER commit
# c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a and its synthetic.yaml/niah.py
# public workflow, then outcome-blind selected to 20 cases per task-length cell.
$PY -m research.real_kv_transfer.ruler_recall_runner \
  --config "$INPUT_ROOT/frozen/fitted-pipeline-config.yaml" \
  --run-dir "$FIT_RUN" \
  --cases "$INPUT_ROOT/ruler/frozen/cases.jsonl" \
  --results "$REPRO_ROOT/ruler/results.jsonl" \
  --report "$REPRO_ROOT/ruler/evaluation.json" \
  --max-new-tokens 128 \
  --residual-checkpoint "$INPUT_ROOT/frozen/optimized_mapped-checkpoint-step-00120-scale-0.75.pt" \
  --residual-scale 0.75 \
  --source-device cuda:0 --target-device cuda:1 \
  --shuffle-seed 20260819

# Fail-closed acceptance. A nonzero exit is expected when any validity gate fails.
set +e
$PY -m research.real_kv_transfer.ruler_recall_acceptance \
  --cases "$INPUT_ROOT/ruler/frozen/cases.jsonl" \
  --results "$REPRO_ROOT/ruler/results.jsonl" \
  --candidate optimized_mapped \
  --output "$REPRO_ROOT/ruler/acceptance.json" \
  --noninferiority-margin 0.05 \
  --critical-cell-margin 0.10 \
  --min-cell-samples 20
RULER_ACCEPTANCE_EXIT=$?
set -e
printf '%s\n' "$RULER_ACCEPTANCE_EXIT" > "$REPRO_ROOT/ruler/acceptance-exit-code.txt"

# B. Frozen 60-item LongBench v2 pilot, four arms, constrained greedy A-D.
$PY -m research.real_kv_transfer.longbench_v2 run \
  --config "$INPUT_ROOT/frozen/fitted-pipeline-config.yaml" \
  --run-dir "$FIT_RUN" \
  --cases "$INPUT_ROOT/longbench/frozen-v6/cases.jsonl" \
  --results "$REPRO_ROOT/longbench/results.jsonl" \
  --residual-checkpoint "$INPUT_ROOT/frozen/optimized_mapped-checkpoint-step-00120-scale-0.75.pt" \
  --residual-scale 0.75 \
  --source-device cuda:0 --target-device cuda:1 \
  --max-new-tokens 1
$PY -m research.real_kv_transfer.longbench_v2 score \
  --cases "$INPUT_ROOT/longbench/frozen-v6/cases.jsonl" \
  --results "$REPRO_ROOT/longbench/results.jsonl" \
  --report "$REPRO_ROOT/longbench/report.json" \
  --bootstrap-seed 20260819 --bootstrap-samples 10000

# C and D. Split-H100 TTFT and cost, 10 warmups and 30 measured repetitions.
$PY -m research.real_kv_transfer.split_gpu_ttft_cost \
  --config "$INPUT_ROOT/frozen/fitted-pipeline-config.yaml" \
  --ridge-mapper "$FIT_RUN/fit/mapper-k1.safetensors" \
  --ridge-nn-checkpoint "$INPUT_ROOT/frozen/optimized_mapped-checkpoint-step-00120-scale-0.75.pt" \
  --output "$REPRO_ROOT/ttft/ttft-cost.json" \
  --prefix-lengths 128 512 2048 4096 8192 16384 \
  --warmups 10 --repetitions 30 \
  --source-device cuda:0 --target-device cuda:1 \
  --dtype bfloat16 --h100-hourly-price 3.5

# Blog-ready aggregate report.
$PY -m research.real_kv_transfer.campaign_report \
  --audit-json "$INPUT_ROOT/audit/candidate-audit.json" \
  --ruler-eval-json "$REPRO_ROOT/ruler/evaluation.json" \
  --ruler-acceptance-json "$REPRO_ROOT/ruler/acceptance.json" \
  --longbench-json "$REPRO_ROOT/longbench/report.json" \
  --ttft-cost-json "$REPRO_ROOT/ttft/ttft-cost.json" \
  --summary-out "$REPRO_ROOT/report/summary.json" \
  --markdown-out "$REPRO_ROOT/report/BLOG_RESULTS.md" \
  --manifest-out "$REPRO_ROOT/report/report-manifest.json"

# Hash every reproduction artifact.
find "$REPRO_ROOT" -type f -print0 | sort -z | xargs -0 sha256sum > "$REPRO_ROOT/SHA256SUMS"
```

## LongBench case freezing

The final IDs are already frozen above. To repeat the outcome-blind selection from the pinned 503-row dataset:

```bash
$PY -m research.real_kv_transfer.longbench_v2 freeze \
  --dataset-revision 2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9 \
  --out-dir "$REPRO_ROOT/longbench/frozen" \
  --source-tokenizer nvidia/Llama-3.1-Minitron-4B-Width-Base \
  --target-tokenizer NousResearch/Meta-Llama-3.1-8B \
  --source-revision 5205ef7d36204947e3b973cb8b147a816ccd7e6a \
  --target-revision 1f47e50cdbe801ad8a5174156ec3a0655108fb9f \
  --seed 20260819 --per-category 10
sha256sum "$REPRO_ROOT/longbench/frozen/cases.jsonl"
# Expected: b9c3b32bd2d6d3c00f00daa2f37e6c131d065e13757c379f3fbef466fe72641c
```

## Validation commands

```bash
cd /Users/medha/Desktop/yc/kv_cache
PYTHONPATH=. pytest -q tests/test_campaign_report.py
PYTHONPATH=research:research/router pytest -q research/tests/real_kv_transfer
ruff check research/router/research/real_kv_transfer research/tests/real_kv_transfer tests/test_campaign_report.py
```
