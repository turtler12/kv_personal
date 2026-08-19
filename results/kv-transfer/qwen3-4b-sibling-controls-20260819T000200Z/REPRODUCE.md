# Exact reproduction commands

These commands reproduce the retained final artifacts on the two-H100 host. They assume the pinned repository checkout and model/checkpoint files listed in `audit-selection.json` are already present.

```bash
export WORK=/home/ubuntu/kv_cache-qwen-controls-20260819T000200Z
export RUN=/home/ubuntu/kv-runs/qwen-sibling-controls-20260819T000200Z
export RULER=/home/ubuntu/ruler-c3f5e3b4
export SOURCE_REV=cdbee75f17c01a7cc42f958dc650907174af0554
export TARGET_REV=768f209d9ea81521153ed38c47d515654e938aea
export MAPPER=/home/ubuntu/kv-runs/sibling-20260815T053200Z/instruct-to-thinking/fit/mapper-k8.safetensors
export RESIDUAL=/home/ubuntu/kv-runs/ridge-residual-20260816T000745Z/rank8-lr3e-4/checkpoint-step-00080.pt
cd "$WORK"
source /home/ubuntu/kv_cache/research/kv-transfer/.venv/bin/activate
export PYTHONPATH=research
export HF_HOME=/home/ubuntu/.cache/huggingface
```

## Verify immutable inputs

```bash
sha256sum \
  "$MAPPER" \
  "$RESIDUAL" \
  "$RUN/ruler-cases-balanced-atoms-v2.jsonl" \
  "$RUN/ruler-selection-balanced-atoms-v2.json" \
  "$RUN/longbench-v2-final-v5/cases.jsonl" \
  "$RUN/longbench-v2-final-v5/manifest.json"
```

Expected SHA-256 values, in order:

```text
d30d77e86b3f98891a12847c230d5f59f9486794427ec97c19bf6c1061fe8eb7
76b13ca0ea521393a685a511a1c7d5c21b59c6268222092c2e607535e85bd128
3f15d8922969e7fcd179abd6bc60c6912e4576c4f0837f63a152270d8349c7f8
318bd73e08d391189450dc2caae4e2c8baa960f4402132cbe494a80cade47326
95323679397dad15de5ee104a213bec936727e10d2c43d65ac9c4c1553d47f12
9ff11ca267aeba5c01f6906eb399d8b37ffc00bfddb2cc457e2d1211f628f25e
```

## NVIDIA RULER NIAH

The retained `ruler-cases-balanced-atoms-v2.jsonl` is the exact frozen 240-case input. It was produced with RULER commit `c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a`, target tokenizer revision `$TARGET_REV`, 128 reserved generation tokens, seeds 42 for single-key, multikey and multiquery, seed 44 for multivalue, and the task arguments in the pinned `scripts/synthetic.yaml`. The final selection contains 20 examples for every task-length cell and 7 early, 6 middle, 7 late examples per cell using mean answer-atom position.

Split the frozen cases by alternating canonical rows:

```bash
python - <<'PY'
import json
from pathlib import Path
run = Path('/home/ubuntu/kv-runs/qwen-sibling-controls-20260819T000200Z')
rows = [json.loads(line) for line in (run / 'ruler-cases-balanced-atoms-v2.jsonl').read_text().splitlines()]
for part in (0, 1):
    selected = rows[part::2]
    (run / f'ruler-cases-final-part{part}.jsonl').write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in selected))
PY
```

Run one 120-case partition on each physical H100. Source and target share the assigned H100 for this recall-only parallelization. Do not use these runs for latency claims.

```bash
CUDA_VISIBLE_DEVICES=0 python -m router.research.real_kv_transfer.ruler_recall_runner \
  --config configs/kv-transfer/qwen3-4b-instruct-2507-to-thinking-2507.yaml \
  --run-dir /home/ubuntu/kv-runs/sibling-20260815T053200Z/instruct-to-thinking \
  --cases "$RUN/ruler-cases-final-part0.jsonl" \
  --results "$RUN/ruler-results-final-part0.jsonl" \
  --report "$RUN/ruler-report-final-part0.json" \
  --max-new-tokens 128 \
  --residual-checkpoint "$RESIDUAL" \
  --source-device cuda:0 \
  --target-device cuda:0 \
  --shuffle-seed 20260819 &
PID0=$!

CUDA_VISIBLE_DEVICES=1 python -m router.research.real_kv_transfer.ruler_recall_runner \
  --config configs/kv-transfer/qwen3-4b-instruct-2507-to-thinking-2507.yaml \
  --run-dir /home/ubuntu/kv-runs/sibling-20260815T053200Z/instruct-to-thinking \
  --cases "$RUN/ruler-cases-final-part1.jsonl" \
  --results "$RUN/ruler-results-final-part1.jsonl" \
  --report "$RUN/ruler-report-final-part1.json" \
  --max-new-tokens 128 \
  --residual-checkpoint "$RESIDUAL" \
  --source-device cuda:0 \
  --target-device cuda:0 \
  --shuffle-seed 20260819 &
PID1=$!

wait "$PID0"
wait "$PID1"
```

Merge in frozen case and arm order, validate, evaluate, and run both static and optimized acceptance reports:

```bash
python - <<'PY'
import json
from pathlib import Path
run = Path('/home/ubuntu/kv-runs/qwen-sibling-controls-20260819T000200Z')
cases = [json.loads(line) for line in (run / 'ruler-cases-balanced-atoms-v2.jsonl').read_text().splitlines()]
rows = []
for part in (0, 1):
    rows.extend(json.loads(line) for line in (run / f'ruler-results-final-part{part}.jsonl').read_text().splitlines())
by_key = {(row['case_id'], row['variant']): row for row in rows}
arms = ('target_native', 'direct', 'mapped', 'no_context', 'shuffled_cache', 'optimized_mapped')
ordered = [by_key[(case['id'], arm)] for case in cases for arm in arms]
assert len(ordered) == 1440
(run / 'ruler-results-final.jsonl').write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in ordered))
PY

python -m router.research.real_kv_transfer.ruler_recall validate \
  --cases "$RUN/ruler-cases-balanced-atoms-v2.jsonl" \
  --results "$RUN/ruler-results-final.jsonl"

python -m router.research.real_kv_transfer.ruler_recall evaluate \
  --cases "$RUN/ruler-cases-balanced-atoms-v2.jsonl" \
  --results "$RUN/ruler-results-final.jsonl" \
  --output "$RUN/ruler-report-final.json" \
  --per-example-output "$RUN/ruler-scored-final.jsonl"

python -m router.research.real_kv_transfer.ruler_recall_acceptance \
  --cases "$RUN/ruler-cases-balanced-atoms-v2.jsonl" \
  --results "$RUN/ruler-results-final.jsonl" \
  --candidate mapped \
  --min-cell-samples 20 \
  --output "$RUN/ruler-acceptance-mapped-final.json" || test $? -eq 1

python -m router.research.real_kv_transfer.ruler_recall_acceptance \
  --cases "$RUN/ruler-cases-balanced-atoms-v2.jsonl" \
  --results "$RUN/ruler-results-final.jsonl" \
  --candidate direct \
  --min-cell-samples 20 \
  --output "$RUN/ruler-acceptance-direct-final.json" || test $? -eq 1

python -m router.research.real_kv_transfer.ruler_recall_acceptance \
  --cases "$RUN/ruler-cases-balanced-atoms-v2.jsonl" \
  --results "$RUN/ruler-results-final.jsonl" \
  --candidate optimized_mapped \
  --min-cell-samples 20 \
  --output "$RUN/ruler-acceptance-optimized-final.json" || test $? -eq 1
```

## LongBench v2 60-question pilot

Freeze the exact-fit sample from the pinned dataset revision. The manifest records the unavoidable category shortfalls and the 32K/64K length strata.

```bash
python -m router.research.real_kv_transfer.longbench_v2 freeze \
  --dataset-revision 2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9 \
  --out-dir "$RUN/longbench-v2-final-v5" \
  --source-tokenizer Qwen/Qwen3-4B-Instruct-2507 \
  --target-tokenizer Qwen/Qwen3-4B-Thinking-2507 \
  --source-revision "$SOURCE_REV" \
  --target-revision "$TARGET_REV" \
  --seed 20260819 \
  --per-category 10
```

Run all four paired arms with identical raw token IDs and frozen constrained A/B/C/D next-token scoring:

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m router.research.real_kv_transfer.longbench_v2 run \
  --cases "$RUN/longbench-v2-final-v5/cases.jsonl" \
  --results "$RUN/longbench-v2-final-results.jsonl" \
  --config configs/kv-transfer/qwen3-4b-instruct-2507-to-thinking-2507.yaml \
  --run-dir /home/ubuntu/kv-runs/sibling-20260815T053200Z/instruct-to-thinking \
  --residual-checkpoint "$RESIDUAL" \
  --source-device cuda:0 \
  --target-device cuda:1 \
  --max-new-tokens 1

python -m router.research.real_kv_transfer.longbench_v2 score \
  --cases "$RUN/longbench-v2-final-v5/cases.jsonl" \
  --results "$RUN/longbench-v2-final-results.jsonl" \
  --report "$RUN/longbench-v2-final-report.json" \
  --bootstrap-seed 20260819 \
  --bootstrap-samples 10000
```

## Split-H100 TTFT and cost

The price is an explicit configurable assumption of USD 3.50 per H100-hour. Timings, transferred bytes, and memory are measured independently of that assumption.

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m router.research.real_kv_transfer.split_gpu_ttft_cost \
  --config configs/kv-transfer/qwen3-4b-instruct-2507-to-thinking-2507.yaml \
  --ridge-mapper "$MAPPER" \
  --ridge-nn-checkpoint "$RESIDUAL" \
  --output "$RUN/ttft-cost-final.json" \
  --prefix-lengths 128 512 2048 4096 8192 16384 \
  --warmups 10 \
  --repetitions 30 \
  --source-device cuda:0 \
  --target-device cuda:1 \
  --dtype bfloat16 \
  --h100-hourly-price 3.5 \
  --sample-offset 1024
```

## Final report

From the repository root after copying the retained JSON artifacts into the local result directory:

```bash
export OUT=results/kv-transfer/qwen3-4b-sibling-controls-20260819T000200Z
PYTHONPATH=. python -m research.router.research.real_kv_transfer.sibling_controls_final_report \
  --metadata "$OUT/metadata.json" \
  --ruler-report "$OUT/ruler-report-final.json" \
  --ruler-acceptance-candidate "$OUT/ruler-acceptance-optimized-final.json" \
  --ruler-acceptance-direct "$OUT/ruler-acceptance-direct-final.json" \
  --longbench-report "$OUT/longbench-v2-final-report.json" \
  --ttft-cost "$OUT/ttft-cost-final.json" \
  --output-dir "$OUT" \
  --candidate optimized_mapped \
  --ruler-margin 0.05 \
  --longbench-margin 0.10 \
  --max-ci-width 0.15
```
