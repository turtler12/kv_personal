# TTFT autoresearch, 2026-10-21 to 2026-10-22

Status: `IN_PROGRESS`

Production remains on the verified OPT-00 exact Lily 1.7B-to-8B service. Experimental candidates are default-off and are tested in disposable copies before any promotion.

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

## Current candidate

A default-off preallocated target KV cache is being evaluated. Unlike Hugging Face `StaticCache`, it will return only the valid prefix slice so SDPA masking semantics remain identical while removing per-layer `DynamicCache` concatenation. It must pass exact logits/tokens, API/SSE/cancellation, HBM, and matched H200 TTFT gates before promotion.

## Raw evidence

See `raw/` and `../optimizations/OPT-05/raw/opt05-compiled-features.json`.
