# Qwen2.5 context-quality suite

This directory adds the quality companion to the transfer-page latency campaign. It prepares one immutable case file, runs the same cases through the existing Qwen2.5 full runner/factory, scores paired outputs, and renders a paper-style table. No command in this directory runs a model directly.

## Protocol

Arms are fixed to `native-3b`, `native-7b`, `transfer-3b-72b`, and `native-72b`. The transfer arm inherits the full runner's frozen `sink=1`, `native_window=128` configuration from `campaign/q25-full-benchmark/runner.py`.

Requested lengths are 2K, 8K, 16K, 32K, 64K, and 128K, subject to model/resource feasibility. The repository's frozen RULER protocol contains official cells at 4K, 8K, and 16K. Because this page's requested grid omits 4K, only imported 8K and 16K cells are labeled **official RULER-compatible**. The 2K, 32K, 64K, and 128K repository-needle cells are labeled **synthetic extensions**. They are useful controlled stress tests but are not official RULER results.

Official provenance is pinned to NVIDIA RULER revision `c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a`, matching `configs/kv-transfer/ruler-recall-pilot-protocol.json`. Synthetic cases cite `kvt/benchmarks/needle.py` and `needle2.py`, preserve seed/corpus hashes, and set `benchmark_claim_eligible=false`.

## Prepare cases

Import official generated RULER rows. Repeat each flag once per task/length cell:

```bash
python campaign/q25-transfer-page/context_quality/cli.py prepare-official \
  --input data/niah_single_2.8192.jsonl --task niah_single_2 --length 8192 \
  --input data/niah_single_2.16384.jsonl --task niah_single_2 --length 16384 \
  --output artifacts/cases.official.jsonl
```

Build deterministic synthetic extensions from a frozen corpus text file. This may load the pinned Qwen2.5 tokenizer but does not load a model or use a GPU:

```bash
python campaign/q25-transfer-page/context_quality/cli.py prepare-synthetic \
  --corpus artifacts/frozen-corpus.txt --model q25-3B \
  --lengths 2048 32768 65536 131072 --cases-per-length 20 \
  --output artifacts/cases.synthetic.jsonl
cat artifacts/cases.official.jsonl artifacts/cases.synthetic.jsonl > artifacts/cases.all.jsonl
```

## Sharding and resume

Cases, not arms, are sharded, so all four arms for a prompt remain paired. Assignment is `sha256(case_id) mod shard_count` and is independent of input ordering.

```bash
python campaign/q25-transfer-page/context_quality/cli.py plan \
  --cases artifacts/cases.all.jsonl --shards 8 \
  --output artifacts/plan.json --shard-dir artifacts/shards
```

Run each shard with the existing runner. Set `PYTHONPATH=.` and the same resource factory used by the full campaign:

```bash
Q25_FULL_RESOURCES=my_q25_resources:create PYTHONPATH=.:campaign/q25-full-benchmark \
python campaign/q25-full-benchmark/runner.py run \
  --cases artifacts/shards/cases.shard-000-of-008.jsonl \
  --output results/context-quality.shard-000.jsonl \
  --factory kvt_factory:build_runners
```

The runner checkpoints after every case/arm pair and resumes by `(case_id, arm)`. Reuse exactly the same shard case file, sweep, arm list, and output path. A changed case hash is rejected. Resource factories should reject or explicitly skip lengths beyond a model's supported context or hardware capacity. Never silently truncate a case.

## Score and render

```bash
python campaign/q25-transfer-page/context_quality/cli.py score \
  --cases artifacts/cases.all.jsonl --results results/context-quality.shard-*.jsonl \
  --scored results/context-quality.scored.jsonl \
  --analysis results/context-quality.analysis.json \
  --paper results/CONTEXT_QUALITY.md --bootstrap-samples 10000
```

The analysis reports exact-set match, answer-atom precision/recall/F1, missing and hallucinated atoms, truncation, and deterministic paired-prompt bootstrap 95% intervals versus native 72B. Tables are split by benchmark class and context length so synthetic extensions cannot be mistaken for official RULER-compatible evidence.

## Tests

```bash
pytest -q research/kv-transfer/tests/test_q25_context_quality.py
```

Tests use fake tokenizers and fake result rows only. They do not load checkpoints or invoke CUDA.
