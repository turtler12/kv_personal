# REPORT — Round 3: Beat the native ladder (2026-10-16, 10-hour campaign)

Branch `manifold-1015`. 6 workers, 8 hosts, ~8 wall hours. Goal: a transfer arm that is
**faster AND better than a pre-existing native model**. Protocol throughout: letters,
ctx split, seed 0, paired rows, reproduction gates, measured TTFT on H100-class only,
dominance = paired per-doc 10k doc-clustered bootstrap (tools/dominance_stats.py, ARM#digest).

## Dominance verdict table (final)

| arm | quality (pooled) | TTFT @32k | vs target native | verdict |
|---|---|---|---|---|
| **3B ν4+anc128** | **.640** (n=500) | **1377ms** | 7B native .616 @ 1453ms | **POINT DOMINANCE both axes** — pooled +.024, P(>)=.94, CI [−.008,+.056] misses strict by .008; split: CNLI +.114 (sig. win), QuALITY −.066 (sig. loss) |
| **3B ν4+sink1+anc1k** | **.682** (n=500) | 2144ms | 7B native .616 | **CI-grade quality win** +.066 [+.035,+.096] p<1e-4 at 1.47× its TTFT; new Pareto point between 7B and 14B natives |
| 7B ν4+sink1+anc1k | .727 (n=300) | 2720ms | 14B native .765 @ 3267ms | no dominance: −.038 [−.078,+.003] P=.03; faster by 547ms |
| 14B r64+anc1k | .740 | 4448ms | 32B native .794 | no: −.086 |
| 32B r64s480+anc1k | .750 | ~5.4s | 32B native .794 | no: −.065 |

**Bottom line: the fast tier broke.** 3B ν4+anc128 beats 7B native on both axes by point
estimate (first ever in the project), and 3B ν4+sink1+anc1k is a statistically certain
quality win over 7B native at moderate extra latency. The 14B/32B tiers did not fall.

## What moved the frontier this round

1. **Packed-path TTFT fix (W-B/flamingo): overhead 770→266ms, bitwise-exact.** The eval
   path was on an unpacked per-head loop re-staging weights per call. Map phase 655→92ms.
   Every arm inherited ~−250 to −500ms for free. (7B+anc1k 3224→2720ms; 3B line enabled.)
2. **The 3B→72B line (W-C/octopus)**: ν4 was worth +.11 pooled over v0; micro-anchors
   (m=128) cost only 275ms; the monotone anchor curve on a strong mapper + the round-2
   weak-mapper dip completes the anchor policy: short anchors help strong mappers, hurt weak.
3. **Native ladder at full n (W-D/dolphin)**: 7B .710/.522, 14B .830/.700(.706 n500),
   32B .872/.716, 72B .880/.776 + 8-bench panel; the ladder is per-bench non-monotone
   (32B>72B on longhealth; 1.5B>7B on bamboo), justifying pooled+per-bench reporting.

## What was falsified this round (all committed with evidence)

- **Anchor-aware distillation, both sources** (W-A 7B, W-A2 14B): identical signature —
  matched-anchor loss vs champion, anchor optimum shifts outward (~2m) without raising
  the peak, m=0 collapses (.46). The anchored objective buys co-adaptation, not quality.
  One secondary positive: the len4096 composition pathology is ABSENT under the AA
  objective (interference was objective-dependent, not data-dependent).
- **fp32 mapping as a quality lever** (zebra): redundant with sink1 at both 7B and 3B —
  identical headlines when composed. Unification: the bf16 CNLI leak, the sink-token
  pathology, and the AA-CNLI bump are all the SAME mechanism (outlier-position error);
  sink1 is the cheapest fix (1 token, ~1ms).
- **14B-tier dominance from the 7B line**: closed. Best pooled .740 vs needed .765+.

## Open problems (ranked, for the next campaign)

1. **longhealth transfer-fails-format** (m0 .553 ≈ m1024 .550, docs ~12k tok): the mapped
   cache breaks on multi-record contexts regardless of anchoring. Hypothesis: record-
   boundary scrambling (cf. scale72 record-order diagnostics). This is the universal
   collapse bench and the main blocker to 4-bench dominance claims.
2. **QuALITY deficit of small sources** (3B −.066 vs 7B native): source capacity, not
   mapping — try the fast tier from a 4B-class source if a tokenizer-compatible one exists.
3. **CI-grade m128 dominance**: the CI edge is −.008 at n=500; a second eval-doc batch
   (different doc sample, same protocol) would resolve it.
4. **32B line s480 anomaly** (beat its KL ordering): unreplicated; seed study pending.

## Artifacts
ROUND3-{WA,WA2,WB,WC,WD,FINAL-EVALS}.md; raw/ (35+ JSONs incl. dominance-*.json, phase
breakdowns, ttft-optimized); figures/frontier-quality-vs-speedup-v6.png; native ladder
row caches (full n) committed for future verdicts in minutes.
