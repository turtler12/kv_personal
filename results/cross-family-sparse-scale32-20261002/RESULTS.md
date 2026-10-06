# Sparse alignment: Llama 3.1 8B → Qwen3 32B

At 8K tokens, sparse transfer took **471 ms versus 1,217 ms natively**, with **61.3% lower paired first-logit latency**. It answered **61/64** synthetic recall questions correctly; native Qwen answered **64/64**.

**The run is valid, but the frozen quality acceptance criterion failed.** Transfer lost 7.8 percentage points at 2K and 6.25 points at 4K, exceeding the allowed five-point gap in those buckets. All control gates passed. Dense and sparse generated identical token sequences and EOS behavior across all 768 paired trials, so sparse alignment introduced no observed answer degradation relative to dense alignment.

Completed on the original two-H100 host. Native Qwen and transfer both use the same receiver placement across two GPUs: embeddings and first six layers on GPU0, the remaining 58 layers and output on GPU1. Source and mapper also use GPU0. All models remain resident. Batch size is one.

This fixed comparison changes only dense versus sparse character-overlap alignment. Both use the same step-512 checkpoint, BF16 folded mapper, eight-layer mapper/cache construction groups, overlapping metadata preparation and BF16 SDPA receiver. Sparse retains all tokens and computes the nonzero overlap weights. No retraining or final-driven selection occurred.

## Measured results

All times below are median milliseconds to the first logits, including fresh Llama source prefill and cold metadata for transferred arms. Percentages are medians of paired request-level savings, not ratios of the aggregate medians. Each length has 64 cases and three balanced repetitions.

- **1,024 tokens:** native 146.90 ms; dense 129.45 ms; sparse 127.29 ms. Sparse has 13.34% less latency than native, and 1.74% less than dense. Paired savings vs native 95% case-cluster interval: [13.19%, 13.52%].
  Quality: native 64/64; dense 64/64; sparse 64/64. Native/dense/sparse p95 latency: 147.45/132.08/129.58 ms.
- **2,048 tokens:** native 278.37 ms; dense 177.91 ms; sparse 167.82 ms. Sparse has 39.72% less latency than native, and 5.58% less than dense. Paired savings vs native 95% case-cluster interval: [39.64%, 39.80%].
  Quality: native 64/64; dense 59/64; sparse 59/64. Native/dense/sparse p95 latency: 279.20/181.48/171.26 ms.
- **4,096 tokens:** native 550.81 ms; dense 299.78 ms; sparse 257.52 ms. Sparse has 53.26% less latency than native, and 14.01% less than dense. Paired savings vs native 95% case-cluster interval: [53.20%, 53.31%].
  Quality: native 64/64; dense 60/64; sparse 60/64. Native/dense/sparse p95 latency: 552.98/366.81/260.74 ms.
- **8,192 tokens:** native 1216.53 ms; dense 633.06 ms; sparse 471.05 ms. Sparse has 61.26% less latency than native, and 25.61% less than dense. Paired savings vs native 95% case-cluster interval: [61.23%, 61.29%].
  Quality: native 64/64; dense 61/64; sparse 61/64. Native/dense/sparse p95 latency: 1222.85/637.01/472.78 ms.

Across the four lengths: native 256/256; dense 244/256; sparse 244/256. These are 64 fresh fact sets reused at four lengths, not 256 independent fact sets.

Exact dense/sparse generated-token and EOS parity: True. Frozen quality/control acceptance: False.

## What changed and what this establishes

Dense alignment materializes the source-token × target-token weight matrix and multiplies it through every source layer. Sparse alignment gathers and weights only overlapping token spans. Avoiding the mostly-zero matrix removes a cost that grows rapidly with context length.

The separate instrumented 8K preflight measured inverse-RoPE plus alignment at 185.50 ms dense versus 30.14 ms sparse. This is one development diagnostic, not the paired end-to-end result. Floating-point tensors were not bit-identical; the preflight maximum first-logit difference was 0.250.

These results cover synthetic box-color recall. The mapper was trained through 1K tokens; 2K–8K results are length extrapolation. They do not establish general-language quality, production throughput, equal-GPU-budget throughput, or speed under another inference engine. Bootstrap intervals describe case variation within this run, not variability across independent hardware runs.

## Validation and artifacts

Independent audit passed for 3,840 final raw rows and 576 development raw rows, including complete balanced pairing, checkpoint/data/source hashes, frozen case identities, original and counterfactual correctness, token/cache geometry, all six controls and reported-summary reconciliation.

- [Independent validation and complete metrics](/Users/medha/Desktop/yc/kv_cache/results/cross-family-sparse-scale32-20261002/independent-final-validation.json)
- [Raw final rows](/Users/medha/Desktop/yc/kv_cache/results/cross-family-sparse-scale32-20261002/remote-evidence/comparison-v2/final/rows.jsonl)
- [Frozen protocol](/Users/medha/Desktop/yc/kv_cache/results/cross-family-sparse-scale32-20261002/PLAN.md)
- [Quality figure (PNG)](/Users/medha/Desktop/yc/kv_cache/results/cross-family-sparse-scale32-20261002/sparse-alignment-quality.png)
- [Quality figure (PDF)](/Users/medha/Desktop/yc/kv_cache/results/cross-family-sparse-scale32-20261002/sparse-alignment-quality.pdf)
- [Latency figure (PNG)](/Users/medha/Desktop/yc/kv_cache/results/cross-family-sparse-scale32-20261002/sparse-alignment-results.png)
- [Latency figure (PDF)](/Users/medha/Desktop/yc/kv_cache/results/cross-family-sparse-scale32-20261002/sparse-alignment-results.pdf)

Failed frozen gates: [["2048", "sparse_native_gap_at_most_5pp"], ["4096", "sparse_native_gap_at_most_5pp"]]
