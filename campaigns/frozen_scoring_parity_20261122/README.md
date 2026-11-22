# Frozen Qwen3.5-4B → Qwen3.8-27B scoring parity

This campaign converts the 2026-11-22 scoreboard acceptance gate into one executable same-harness run.

## Contract

- Required parity arms: `map:sup1k_s2_tok` and local-HF `native:receiver`. The flagship hill-climb publication also retains the fit-identical `task_deveval_qwen38_frozen` and `task_bcb_t1024_qwen38_frozen` map aliases. No API, paid, source-native, or q-only arm.
- Receiver chat rendering is shared byte-for-byte. Thinking is off.
- Mapped span and native suffix follow `BENCHMARKS.md` section 1. ARC maps question plus options. MRCR and LoCoMo map prior chat history. Other tasks map context and leave question/instruction plus assistant opening receiver-native.
- Canonical populations: MBPP 257, HumanEval 164, BigCodeBench 100, MATH 500 with a preregistered 200-prefix view, ARC-chat 300, ContractNLI 300, LongHealth 200, BAMBOO 84. Coverage prefixes are 200 each for RULER, MRCR, LoCoMo, QuALITY, and LongBench v2.
- Every publication must retain per-item output and score, paired bootstrap CI, native retention, and per-length buckets for RULER/MRCR.

`manifest.json` pins external revisions and selection rules. `materialize_lock.py` resolves restored immutable pins into `item-lock.json`, containing every item ID and a SHA-256 of its rendered context, question, options, and history. Treat a missing or changed lock as a launch blocker.

## CPU validation

```bash
source scripts/env.sh
CUDA_VISIBLE_DEVICES='' uv run python campaigns/frozen_scoring_parity_20261122/materialize_lock.py
CUDA_VISIBLE_DEVICES='' uv run python -m pytest tests/campaigns/test_frozen_scoring_parity.py -q
CUDA_VISIBLE_DEVICES='' uv run python -m kvt run configs/pipelines/qwen3.5-4b-q38-frozen-parity-20261122.toml --plan --gpus 4x80 --no-restore
```

## Deterministic evidence extraction

After the all-map run has produced and scored every locked item, extract a read-only publication bundle from the KVT hot root:

```bash
source scripts/env.sh
CUDA_VISIBLE_DEVICES='' uv run python campaigns/frozen_scoring_parity_20261122/extract_evidence.py \
  --root "$KVT_HOT" \
  --output-dir "$KVT_DURABLE/frozen-parity-evidence-20261122"
```

The extractor discovers result files by validated RowLog headers, not guessed result keys. It requires exactly one executable result for every population and each arm in `qwen3.5-4b-q38-taskmaps-frozen-parity-20261122.toml`: the generic map, both frozen task maps, and `native:receiver`. The preregistered MATH200 population is derived as the locked prefix view of the single MATH500 result rather than regenerated. Base files and shards are unioned using KVT's reader, first-pass/out-of-budget retries use KVT's merge rule, and external score rows are joined by `(item_id, pass, text_sha)`. Missing, duplicate, score/result-key-mismatched, or lock-drifted inputs fail closed.

Outputs are deterministic for identical artifacts:

- `items.jsonl` follows item-lock order and retains the prompt digest, metadata, length bucket, completion, stop reason, score availability, retry state, and score for every arm.
- `evidence.json` inventories every result/shard and score file with SHA-256 and reports one comparison per eval and map versus receiver-native: scored counts, means, native retention, KVT-paired bootstrap percentile-95 CI, and RULER/MRCR bucket comparisons.
- Bootstrap sampling follows KVT pairing: full-split choice rows are independent item clusters, while other evaluations cluster by `BenchItem.doc`. Sampling is deterministically seeded from the ordered paired observations. The default is 10,000 replicates. Missing scores remain visible and are excluded only from paired estimates, never converted to zero.

Use repeated `--eval <resolved-id>` arguments for a partial diagnostic export. Publication extraction should omit `--eval` so every item-lock population is required. Keep `--bootstrap-replicates` fixed across compared publications.

## First GPU commands

Run the priority shared-quality slice first, then the coverage gaps. These commands do not use secrets or paid endpoints.

```bash
# Plan on the target pod first.
source scripts/env.sh
CUDA_VISIBLE_DEVICES='' uv run python -m kvt run configs/pipelines/qwen3.5-4b-q38-frozen-parity-priority-20261122.toml --plan --gpus 4x80 --no-restore

# Exact first GPU launch: coding, math, ARC, and shared long-document rows.
uv run python -m kvt run configs/pipelines/qwen3.5-4b-q38-frozen-parity-priority-20261122.toml --no-restore

# Exact second GPU launch: the complete campaign resumes priority artifacts and adds coverage gaps.
uv run python -m kvt run configs/pipelines/qwen3.5-4b-q38-frozen-parity-20261122.toml --no-restore
```
