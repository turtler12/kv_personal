# KV-transfer + speculative-decoding experiment outputs

## Status

**Running.** Results will be appended only after commands complete and artifacts are checked.

## Experiment identity

- Host: `ubuntu@68.209.74.213`
- Hardware: 2 × NVIDIA H100 80GB HBM3
- Draft: Qwen3-8B (`cuda:0`)
- Target: Qwen3-32B (`cuda:1`)
- Decode mode: greedy first, exact sampling only after greedy correctness
- Result root: to be created under `results/kv-transfer-speculative-20260830/`

## Required arms

| Arm | Description | Purpose |
|---|---|---|
| Native 8B | 8B prefill and decode | TTFT/draft-speed reference |
| Native 32B | 32B prefill and decode | quality and latency reference |
| Standard speculative | 8B drafts, exact 32B cache verifies | exact-quality TPS reference |
| Mapped bootstrap | 8B prefill, mapped 32B cache, approximate verification | provisional-TTFT diagnostic |
| Hybrid | mapped bootstrap plus exact 32B revalidation/takeover | requested design |

## Results

Pending.

## Output samples

Pending.

## Reproduction

Pending.

## Final recommendation

Pending measured evidence.
