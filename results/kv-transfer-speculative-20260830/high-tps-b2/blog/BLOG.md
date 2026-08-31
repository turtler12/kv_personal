---
title: "KV Cache Transfer: 32B-Level Task Accuracy at 19% Higher Throughput"
description: "A two-GPU speculative decoding experiment combining a 4B draft, direct KV mapping, and bounded 32B repair."
date: 2026-08-31
status: draft
---

# KV Cache Transfer: 32B-Level Task Accuracy at 19% Higher Throughput

We tested whether a small model could prefill quickly, transfer its KV cache into a larger model, and preserve useful quality while accelerating generation. Our best **Qwen3-4B → Qwen3-32B BF16** configuration produced a real, independently audited operating point:

- **75.0% task accuracy**, versus 74.2% for native 32B and 69.5% for native 4B
- **399 ms TTFT**, 62.1% lower than native 32B
- **28.21 tokens/s**, 19.0% higher than native 32B
- **9.08 s total latency**, 15.1% lower than native 32B

![Results overview](assets/results-overview.png)

## The method

The 4B model prefills the prompt on GPU 0. We map its 36 KV layers into the 32B model's 64 layers using nearest normalized depth. The 32B model on GPU 1 then recomputes the latest 32 prompt tokens, repairing the most behaviorally important recent context. During decoding, the 4B model proposes adaptive blocks that grow from 4 to 24 tokens; fast mismatch handling and bonus-token commits reduce wasted verifier work.

![Method overview](assets/method.svg)

The key result was not a more complex learned mapper. Direct layer copying was faster than ridge and blended mappings. The quality recovery came from **small, fixed target repair**, while the throughput recovery came from **shorter adaptive proposal blocks**. This raised mapped-verifier agreement from 64.4% in the earlier repair-32 baseline to 84.1%.

## Quality retained, but not exact behavior

On 128 strictly disjoint HellaSwag and PIQA cases, mapped inference scored 96/128, native 32B scored 95/128, and native 4B scored 89/128. The mapped-versus-32B difference is statistically inconclusive, so the correct claim is **32B-level task-score retention**, not superiority.

![Quality retention](assets/quality-retention.png)

The method remains approximate. Across eight disjoint long-context prompts, mapped output matched native 32B exactly on 0/8 prompts, and native-32B NLL remained better. This is therefore a fast quality-retaining operating point, not exact 32B inference.

## What we learned

1. High cache cosine does not guarantee behavioral equivalence.
2. Learned ridge maps and K/V blends did not beat direct depth mapping.
3. Recomputing a fixed 32-token target suffix restored short-task quality without paying for full target prefill.
4. Proposal scheduling mattered: adaptive 4→24 blocks were more effective than simply increasing block size.

The experiment used two H100s, eight disjoint approximately 8K-token prompts with three measured repetitions, and a separate 128-case task evaluation. All reported aggregates, hashes, split checks, and figures passed independent read-only audit.
