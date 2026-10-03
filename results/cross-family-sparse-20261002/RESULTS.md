# Sparse alignment: Llama 3.1 8B → Qwen3 14B

Completed on the original two-H100 host. Native Qwen uses the receiver GPU; transfer uses both the source/mapper GPU and receiver GPU. All models remain resident. Batch size is one.

This fixed comparison changes only dense versus sparse character-overlap alignment. Both use the same step-256 checkpoint, BF16 folded mapper, batched cache construction, overlapping metadata preparation and BF16 SDPA receiver. Sparse retains all tokens and computes the nonzero overlap weights. No retraining or final-driven selection occurred.

## Measured results

All times below are median milliseconds to the first logits, including fresh Llama source prefill and cold metadata for transferred arms. Percentages are medians of paired request-level savings, not ratios of the aggregate medians. Each length has 64 cases and three balanced repetitions.

- **1,024 tokens:** native 66.15 ms; dense 84.53 ms; sparse 82.42 ms. Sparse has 24.64% more latency than native, and 2.44% less than dense. Paired savings vs native 95% case-cluster interval: [-24.79%, -24.49%].
  Quality: native 64/64; dense 62/64; sparse 62/64. Native/dense/sparse p95 latency: 66.49/86.19/83.89 ms.
- **2,048 tokens:** native 122.04 ms; dense 130.84 ms; sparse 121.23 ms. Sparse has 0.65% less latency than native, and 7.22% less than dense. Paired savings vs native 95% case-cluster interval: [0.50%, 0.75%].
  Quality: native 64/64; dense 63/64; sparse 63/64. Native/dense/sparse p95 latency: 122.65/133.44/123.29 ms.
- **4,096 tokens:** native 243.69 ms; dense 249.16 ms; sparse 207.28 ms. Sparse has 14.93% less latency than native, and 16.87% less than dense. Paired savings vs native 95% case-cluster interval: [14.86%, 15.01%].
  Quality: native 64/64; dense 62/64; sparse 62/64. Native/dense/sparse p95 latency: 244.60/252.86/209.50 ms.
- **8,192 tokens:** native 517.60 ms; dense 573.43 ms; sparse 411.65 ms. Sparse has 20.46% less latency than native, and 28.25% less than dense. Paired savings vs native 95% case-cluster interval: [20.41%, 20.50%].
  Quality: native 64/64; dense 61/64; sparse 61/64. Native/dense/sparse p95 latency: 519.07/577.73/413.28 ms.

Across the four lengths: native 256/256; dense 248/256; sparse 248/256. These are 64 fresh fact sets reused at four lengths, not 256 independent fact sets.

Exact dense/sparse generated-token and EOS parity: True. Frozen quality/control acceptance: True.

## What changed and what this establishes

Dense alignment materializes the source-token × target-token weight matrix and multiplies it through every source layer. Sparse alignment gathers and weights only overlapping token spans. Avoiding the mostly-zero matrix removes a cost that grows rapidly with context length.

The separate instrumented 8K preflight measured inverse-RoPE plus alignment at 186.78 ms dense versus 29.31 ms sparse. This is one development diagnostic, not the paired end-to-end result. Floating-point tensors were not bit-identical; the preflight maximum first-logit difference was 0.250.

These results cover synthetic box-color recall. The mapper was trained through 1K tokens; 2K–8K results are length extrapolation. They do not establish general-language quality, production throughput, equal-GPU-budget throughput, or speed under another inference engine. Bootstrap intervals describe case variation within this run, not variability across independent hardware runs.

## Validation and artifacts

Independent audit passed for 3,840 final raw rows and 576 development raw rows, including complete balanced pairing, checkpoint/data/source hashes, frozen case identities, original and counterfactual correctness, token/cache geometry, all six controls and reported-summary reconciliation.

- [Independent validation and complete metrics](/Users/medha/Desktop/yc/kv_cache/results/cross-family-sparse-20261002/independent-final-validation.json)
- [Raw final rows](/Users/medha/Desktop/yc/kv_cache/results/cross-family-sparse-20261002/remote-evidence/comparison-v1/final/rows.jsonl)
- [Frozen protocol](/Users/medha/Desktop/yc/kv_cache/results/cross-family-sparse-20261002/PLAN.md)
- [Figure (PNG)](/Users/medha/Desktop/yc/kv_cache/results/cross-family-sparse-20261002/sparse-alignment-results.png)
- [Figure (PDF)](/Users/medha/Desktop/yc/kv_cache/results/cross-family-sparse-20261002/sparse-alignment-results.pdf)
