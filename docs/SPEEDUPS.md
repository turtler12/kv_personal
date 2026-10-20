# kvt speedups log

**Baseline:** the pre-cleanup code on 1×H200, Qwen3 1.7B→8B sup1k recipe (`docs/perf_baseline_old.md`).
**Measurement:** `kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --stage all --n 8` on the same H200 class. The raw JSON is in `docs/perf_logs/`.
**Correctness:** every change keeps outputs equal up to float precision. A CPU equivalence test (`tests/perf_eq/`) checks each one.

## Round 0: new code after integration (2026-10-20 14:40), before any speedup round

| stage | old baseline | new (round 0) | ratio |
|---|---|---|---|
| Stage 1 capture + moments, per 32k doc | 3.1 s | 8.58 s | 0.36× (regression) |
| Stage 1 solve + select | 13.4 s | 14.7 s | 0.9× |
| Stage 2 train step (eff_batch 8) | 5.70 s | 7.57 s | 0.75× (regression) |
| Held-out check (100 docs) | 26.0 s | 23.2 s | 1.1× |
| Answers (8B, cap 1024 vs 4096) | 520 tok/s | 215 tok/s | 0.41× (regression; caps differ) |
| Choice eval | 0.091 s/item | 0.11 s/item | 0.8× |
| Generate decode | 1463 tok/s (32 items) | 105 tok/s (8 items) | 0.07× (regression; items differ) |

The first rounds target the regressions, then go beyond the baseline.
