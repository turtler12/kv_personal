# LongBench v2 60-item pilot

Focused public workflow for a no-judge multiple-choice pilot over pinned `THUDM/LongBench-v2`.

## Freeze the sample

```bash
python -m research.real_kv_transfer.longbench_v2 freeze \
  --dataset-revision a8696f4b2243f9b30fcaaf5a7dab86bff0b9fc24 \
  --source-tokenizer <source-model> --source-revision <source-rev> \
  --target-tokenizer <target-model> --target-revision <target-rev> \
  --seed 20260819 --out-dir artifacts/longbench-v2-pilot
```

The freezer maps the six official domains/categories, keeps only examples whose fully formatted evidence fits both tokenizers without truncation and within 64K tokens, and deterministically writes exactly 10 examples per category. Outputs include `cases.jsonl` and `manifest.json` with IDs, token counts, frozen prompt text/hash, dataset revision, and seed.

## Run on split GPUs

```bash
python -m research.real_kv_transfer.longbench_v2 run \
  --cases artifacts/longbench-v2-pilot/cases.jsonl \
  --results artifacts/longbench-v2-pilot/results.jsonl \
  --source-model <source> --source-revision <source-rev> --source-gpu cuda:0 \
  --target-model <target> --target-revision <target-rev> --target-gpu cuda:1 \
  --ridge-mapper <ridge-map.pt> \
  --optimized-checkpoint <checkpoint-declaring-base-and-feature-mode.pt>
```

The runner is resumable and appends atomic per-example raw rows for `target_native`, `direct`, `ridge_mapped`, and `optimized_mapped` on identical frozen tokenized inputs. Rows record model revisions, mapper/checkpoint hashes, prompt token hashes, decoding settings, parsed A-D answer, and malformed/truncation provenance. Do not use an LLM judge.

## Score

```bash
python -m research.real_kv_transfer.longbench_v2 score \
  --cases artifacts/longbench-v2-pilot/cases.jsonl \
  --results artifacts/longbench-v2-pilot/results.jsonl \
  --report artifacts/longbench-v2-pilot/report.json
```

The scorer reports accuracy, optimized minus native paired-bootstrap 95% CI, improvement over direct/ridge, category and short/medium/long length slices, disagreements, malformed rates, and truncation rates.
