# Token-embedding adapter with overlapped cache mapping

## Decision

**Do not enable overlap by default for the token-embedding adapter on the current 8×H100 topology.** After tuning the pipeline from 2K to 8K chunks, overlap is numerically exact but TTFT is effectively tied with the simpler serial-chunked schedule. Use **8K chunks with serial mapping** for now.

## Optimized token-embedding results

All runs use Qwen2.5 3B on GPU 7 and sharded Qwen2.5 72B on GPUs 0–6. The exact token-embedding artifact SHA-256 is `cb21a362c434593de92a45b83ceb871432e7500c7238878614f8c2dadc1af881`.

| Context | Serial TTFT | Overlapped TTFT | Serial / overlap | Repetitions |
|---:|---:|---:|---:|---:|
| 32K | 4.306 s | 4.292 s | 1.003× | 3 |
| 64K | 13.591 s | 14.131 s | 0.962× | 3 |
| 127K | 45.654 s | 45.773 s | 0.997× | 3 |
| 262K | 182.244 s | 181.629 s | 1.003× | 1 |
| 524K | 703.649 s | 703.033 s | 1.001× | 1 |
| 1M | OOM | OOM | n/a | attempted |

At every completed point, serial and overlap produced an **exact cache match**, `logits_max_abs = 0`, and the same boundary argmax.

## What changed after tuning

The initial 2K-chunk token-embedding run was inefficient. At 127K it took 59.228 s serial and 68.453 s overlapped. Increasing to 8K chunks reduced those to 45.654 s and 45.773 s, respectively:

- Serial improved by **22.9%**.
- Overlapped improved by **33.1%**.
- The remaining overlap benefit is effectively zero.

At 524K, source prefill accounts for about 686.3 s of the 703.3 s serial pipeline, while mapping accounts for only 16.9 s. Overlap hides most mapping work, but the residual tail and scheduling contention erase almost all end-to-end gain.

## Quality

Overlap changes only scheduling, not adapter math, and the exact-logit checks confirm it preserves outputs. The prior decision-grade token-embedding pilot remains the quality evidence:

- Cache-only pooled accuracy: **0.4767**
- Token-embedding pooled accuracy: **0.4800**
- Delta: **+0.0033**, 95% paired bootstrap CI **[-0.0100, +0.0167]**
- Held-out KL: **0.4611** with embeddings vs **0.4516** cache-only

This is a quality tie, not evidence of improvement.

## 1M limitation

Both 1M schedules failed on source GPU 7 before a valid TTFT measurement. The allocation requested another 15.26 GiB with only 7.58 GiB free. Reaching 1M requires reducing source-cache memory, sharding/offloading the source prefill, or adding a higher-memory source GPU. This is a capacity limit, not an overlap correctness failure.

## Files

- Visual: `figures/overlap-context-scaling.png`
- Machine-readable summary: `summary.json`
- Raw campaign evidence: `raw/`
- Reproduction/plotting: `analyze.py`
- Validation traceability: `VALIDATION.md`

The cache-only reference in the visual uses its tested 2K-chunk configuration. It is contextual, not a matched estimate of token-embedding overhead.
