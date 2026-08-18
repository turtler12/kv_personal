# Scheduled acceptance recheck (2026-08-18T00:52Z)

Read-only inspection of `ubuntu@192.222.52.220` followed by a local recompute
through the project's public analysis path. No remote jobs were launched or
stopped.

## Remote status

| Root | Marker | Process | Completed at (UTC) |
|---|---|---|---|
| `/home/ubuntu/kv-runs/qwen3-30b-ridge-nn-improved-20260816T190100Z` | `COMPLETE` (main, 23:05:36) and `conservative-scale-followup/COMPLETE` (00:04:46) | pids 130303 and 177338 both exited | 2026-08-17T23:05:36Z / 2026-08-18T00:04:46Z |
| `/home/ubuntu/kv-runs/qwen3-30b-legacy-r8-alpha025-final-n28-20260816T222900Z` | `COMPLETE` (V2, 00:19:03) | pids 137972 and 177949 both exited | 2026-08-18T00:19:03Z |

No FAILED markers. The legacy root has one superseded console log
(`console.failed-unrecognized-resume.log`); the V2 rerun completed cleanly.

## Provenance

- Improved campaign: mapper SHA-256 `4dc482e...eb51b`, remote repo commit
  `d08c0c9`, protocol train128/val32/final28/seq256/rollout32/seed20260816.
- Selection used the frozen 32-sample validation split only (n=32), with no
  final-set access. Selected candidate: `new-r8-lr3e-4-raw` (rank 8, LR 3e-4,
  step 80, scale 1.0), validation KL32 0.01095963 versus ridge 0.01177168.
- Legacy confirmation: untouched final n=28, checkpoint
  `ridge-residual-r8/checkpoint-step-00070.pt`
  (SHA-256 `132c367c...25a1312`), alpha 0.25, offset 0, seed 20260816. Its
  `final_summary.json` ridge/direct aggregates match the improved offset-0
  final to full precision, confirming the shared sample set.

## Recomputed paired metrics (public path)

Recomputed via `update_live_performance.py` then
`analyze_final_acceptance.py --require-complete` (exit 0). Delta is
`ridge+NN - ridge`; negative is better; n=28 per offset.

Scale-1.0 untouched finals (selected candidate):

| Final | Ridge KL32 | Residual KL32 | Paired delta | Paired 95% CI | Gate |
|---|---:|---:|---:|---|---|
| offset 0 | 0.01795632 | 0.01826586 | +0.00030954 | [-0.00106313, +0.00168220] | fail |
| offset 28 | 0.02066694 | 0.02071708 | +0.00005014 | [-0.00118184, +0.00128211] | fail |

Conservative scale-0.5 follow-up (offsets 0/28 development, 56/84 fresh
acceptance, rule frozen before opening 56/84):

| Class | Offset | Ridge KL32 | Residual KL32 | Paired delta | Paired 95% CI |
|---|---:|---:|---:|---:|---|
| Development | 0 | 0.01795632 | 0.01831927 | +0.00036294 | [-0.00046391, +0.00118979] |
| Development | 28 | 0.02066694 | 0.02028111 | -0.00038583 | [-0.00119441, +0.00042275] |
| Acceptance | 56 | 0.02194541 | 0.02154432 | -0.00040109 | [-0.00116293, +0.00036076] |
| Acceptance | 84 | 0.01968602 | 0.01970564 | +0.00001962 | [-0.00076298, +0.00080222] |

Legacy untouched n=28 (alpha 0.25, offset 0): residual 0.01806423 versus ridge
0.01795632, paired delta +0.00010790, 95% CI [-0.00042287, +0.00063867],
verdict `not_better`. Improved-minus-legacy on the shared final set:
+0.00020163, 95% CI [-0.00126775, +0.00167102], not significant.

## Acceptance thresholds

- Predeclared both-fresh-offsets rule: FAIL (offset 84 is +0.00001962).
- Paired 95% CI below zero on both untouched improved finals: FAIL.
- Beats legacy residual on shared final samples: FAIL (CI crosses zero).
- Pooled fresh acceptance delta -0.00019073 (95% CI [-0.00073469,
  +0.00035322]): favorable direction but not significant, and not a
  predeclared acceptance criterion.

## Verdict and recommendation

- Verdict: `tuned_residual_does_not_generalize` (status `complete`).
- Recommended Llama strategy: `ridge_only` (unchanged; no update to the
  tuned-NN/Llama recommendation is warranted).
- Tests: `test_analyze_final_acceptance.py` and
  `test_update_live_performance.py`, 23 passed. `verify_results.py` status
  `pass` with the expected recorded `residual_must_improve_both_fresh_offsets:
  fail` observation. SHA256SUMS refreshed for the regenerated artifacts and
  fully re-verified.
