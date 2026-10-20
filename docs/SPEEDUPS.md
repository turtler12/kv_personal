# kvt speedups log

**Baseline:** the pre-cleanup code on 1×H200, Qwen3 1.7B→8B sup1k recipe (`docs/perf_baseline_old.md`).
**Measurement:** `kvt perf --pair qwen3-1.7b__qwen3-8b --map sup1k --stage all --n 8` on the same H200 class. The raw JSON is in `docs/perf_logs/`.
**Correctness:** every change keeps outputs equal up to float precision. A CPU equivalence test (`tests/perf_eq/`) checks each one.

## Directives for every speedup round (user, 2026-10-20)
1. **Go straight to the FASTEST way.** Do not port or revert to the old code's approach. The old numbers (`docs/perf_baseline_old.md`) are only a yardstick: every stage must at least beat them.
2. **Work the fastest way out from first principles, per stage:**
   - roofline: FLOPs and bytes vs H200 limits;
   - what must be computed at all vs what can be cached or skipped;
   - batching, padding waste, kernel choice (SDPA / flash), CUDA graphs, host↔device syncs, Python overhead.
3. **Implement only that fastest way.** Replace the slow path; do not add an option next to it. Delete what it supersedes.
4. **Outputs equal up to float precision.** Each change has an equivalence test and a measured before/after (`kvt perf` on the H200).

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
