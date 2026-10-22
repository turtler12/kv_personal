# TTFT autoresearch, 2026-10-21 to 2026-10-22

Status: `OPT-08_PROMOTED`

Production now runs commit `f236b747` from `/opt/kv_cache-opt08-f236b747`, preserving the exact Lily mapper and pinned model/tokenizer identities while directly handing the target boundary `DynamicCache` into decoding.

## Frozen H200 baseline

The current single-H200 local service, output cap 1, cache-busted prompts, and concurrency 1 measured:

| workload | requests | prompt tokens | TTFT p50 | TTFT p95 |
|---|---:|---:|---:|---:|
| chat | 100 | 34 | 84.466 ms | 126.273 ms |
| classification | 100 | 37 | 79.234 ms | 120.932 ms |
| long prefix | 20 | 13,351 | 344.484 ms | 356.589 ms |

These are a noisy point-in-time baseline. Candidate promotion requires matched alternating measurements, not comparison against this table alone.

## Rejected target-boundary compilation

Compiling the Qwen3-8B one-token target boundary reduced a direct warm microbenchmark from about 26.3 ms to about 18.0 ms. It did not preserve the exact greedy decision reliably.

A 100-state H200 top-1 differential spanning lengths 8 through 4096 found 4 mismatches, at lengths 8, 16, 128, and 1024. Maximum absolute logit error was 0.2666. The candidate was removed and is classified `REJECTED_SEMANTIC_MISMATCH`.

## Rejected compiled mapper features

The OPT-05 `torch.compile` source-feature formulation accelerated the long key path but failed the preregistered numerical gate and made the value path and peak memory worse. At 13,350 tokens:

- key p50: 6.495 ms to 1.800 ms, but max error 2.0 and mean error 0.002019
- value p50: 1.054 ms to 4.341 ms
- key peak delta: 1.432 GB reference versus 1.538 GB candidate
- value peak delta: 0.766 GB reference versus 1.531 GB candidate

The formulation is `REJECTED_SEMANTIC_MISMATCH_AND_RESOURCE_REGRESSION`. A handwritten exact kernel remains a possible future direction.

## Public connection reuse

The RunPod proxy path adds substantial and variable latency. In a representative public test, reusing one HTTP connection reduced TTFT p50 from 364.906 ms to 277.429 ms, a 24.0% reduction. This is a client transport improvement rather than a model-kernel improvement. Production clients should pool and reuse connections. A direct serving ingress remains worth evaluating because the proxy still dominates local H200 TTFT.

## Rejected preallocated target cache

A DynamicCache-compatible cache with fixed backing storage and valid-prefix views preserved exact H200 logits and generated tokens across the boundary plus 32 decode steps. It did not improve latency: baseline p50 was 773.427 ms and candidate p50 was 786.331 ms, a 1.64% regression. The candidate was removed without service integration and is classified `REJECTED_BELOW_THRESHOLD`.

The result confirms that eliminating per-step concatenation alone does not recover its allocation and prefix-copy cost on this path.

## Rejected gather-free mapper kernel

The exact gather-free Triton mapper was bitwise exact and reduced peak request allocation by 1,820.25 MiB at 13,350 tokens. It was 29.96% to 37.89% slower across all tested lengths. At 13,350 tokens, combined K/V apply increased from 48.500 ms to 63.303 ms. It remains a useful memory-pressure prototype but is `REJECTED_BY_H200_TIMING` for TTFT.

## Rejected explicit-sync removal

Removing the explicit CUDA synchronize before first-token argmax preserved bitwise logits and tokens, but did not produce a repeatable p50 win. Short p50 improved only 0.17 ms while long p50 regressed 0.79 ms. This change was not integrated.

## Accepted direct DynamicCache handoff

The boundary forward already owns the target `DynamicCache`. OPT-08 preserves that exact object for serving instead of converting it to a legacy tuple and immediately rebuilding a new cache.

Matched H200 evidence preserved exact outputs and improved:

- short chat p50: 104.574 ms to 98.364 ms, **5.94% faster** across 100 pairs
- 13,351-token long-prefix p50: 340.773 ms to 334.736 ms, **1.77% faster** across 30 pairs
- 128-token full request wall p50: 3290.283 ms to 3182.756 ms, **3.27% faster** across 10 pairs

A 1,000-request soak completed with zero errors and zero HBM growth. Local and authenticated public API acceptance passed after production promotion. Public persistent-connection TTFT is now 267.162 ms p50 and 274.808 ms p95. The RunPod proxy remains the largest user-visible latency component.

## Rejected FlashAttention-3 source prefill

A thresholded FA3 source-only backend produced the largest long-context speedup seen in this iteration. At 13,350 source tokens, direct source-forward p50 improved from 179.807 ms to 148.455 ms. In 30 alternating service pairs, 13,351-token TTFT p50 improved from 332.841 ms to 287.949 ms, or 13.49%. Near the 32k context limit, measured paired savings were 82.9 to 167.0 ms.

The candidate is still `REJECTED_SEMANTIC_MISMATCH`. A broader deterministic differential changed actual generated output in 8 of 55 valid long-context cases. The experimental runtime code was removed and the isolated service was stopped. Production remains on exact OPT-08 SDPA. See `../optimizations/OPT-09-SOURCE-FA3/`.

## Next exact source-prefill direction

The next candidate should preserve the existing SDPA arithmetic and remove only first-write cache copies. Transformers DynamicCache currently concatenates each layer's prefill K/V into an empty cache. A contiguous-only adoption path could avoid substantial copy traffic without changing attention reductions, but it must pass bitwise source-cache, mapped-cache, boundary-logit, and generated-token gates.

## Raw evidence

See `raw/`, `../optimizations/OPT-05/raw/opt05-compiled-features.json`, and `../optimizations/OPT-08-DYNAMIC-CACHE-HANDOFF/`.
