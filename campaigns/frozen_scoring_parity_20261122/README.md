# Frozen Qwen3.5-4B → Qwen3.8-27B scoring parity

This campaign converts the 2026-11-22 scoreboard acceptance gate into one executable same-harness run.

## Contract

- Arms: `map:sup1k_s2_tok` and local-HF `native:receiver` only. No API, paid, source-native, or q-only arm.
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
