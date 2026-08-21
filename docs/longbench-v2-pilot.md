# LongBench v2 60-item pilot

Focused public workflow for a no-judge multiple-choice pilot over pinned `THUDM/LongBench-v2`.

## Freeze the sample

```bash
python -m router.research.real_kv_transfer.longbench_v2 freeze \
  --dataset-revision 2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9 \
  --source-tokenizer <source-model> --source-revision <source-rev> \
  --target-tokenizer <target-model> --target-revision <target-rev> \
  --seed 20260819 --out-dir artifacts/longbench-v2-pilot
```

The freezer maps the six official domains/categories and keeps only examples whose fully formatted evidence fits both tokenizers without truncation and within 64K tokens. Ten examples per category is the preferred quota. If the pinned revision has fewer than ten exact-fit rows in a category, the freezer retains all available rows and deterministically redistributes the unavoidable shortfall while preserving 60 total examples. The manifest records actual category counts and shortfalls. Short and medium slices are split at 32K within the capped 64K pool.

## Run on split GPUs

```bash
python -m router.research.real_kv_transfer.longbench_v2 run \
  --cases artifacts/longbench-v2-pilot/cases.jsonl \
  --results artifacts/longbench-v2-pilot/results.jsonl \
  --config <exact-fitted-pipeline-config.yaml> \
  --run-dir <completed-fitted-pipeline-run> \
  --residual-checkpoint <checkpoint-declaring-base-and-feature-mode.pt> \
  --residual-scale <frozen-scale> \
  --source-device cuda:0 --target-device cuda:1 --max-new-tokens 1
```

The runner is resumable and writes atomic per-example raw rows for `target_native`, `direct`, `mapped` (the fitted ridge baseline), and `optimized_mapped` on identical frozen tokenized inputs. It uses constrained greedy A/B/C/D token logits, never an LLM judge. Rows record model revisions, mapper/checkpoint hashes, prompt token hashes, decoding settings, parsed answer, and malformed/truncation provenance.

## Score

```bash
python -m router.research.real_kv_transfer.longbench_v2 score \
  --cases artifacts/longbench-v2-pilot/cases.jsonl \
  --results artifacts/longbench-v2-pilot/results.jsonl \
  --report artifacts/longbench-v2-pilot/report.json
```

The scorer reports accuracy, optimized minus native paired-bootstrap 95% CI, improvement over direct/ridge, actual sample composition, category and short/medium length slices, detailed disagreements, malformed rates, and truncation rates. This is a 60-item pilot, not the full 503-question benchmark.
