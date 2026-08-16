# Instruct-to-Thinking quadratic KV residual

**Decision: NO-GO.** The selected factorized quadratic residual (rank 2, learning rate 0.001) recovered 33.3% of the direct-reuse KL gap. This is effectively identical to the frozen linear ridge mapper at 33.2%, below both the +15 percentage-point incremental-success rule and the 80% strict-promotion rule.

- Held-out WikiText chunks: 27 at offset 100, amended from 28 before final metrics because only 27 complete chunks existed.
- Direct KL32: 0.065068 ± 0.005522 SE.
- Ridge KL32: 0.043475 ± 0.003359 SE.
- Quadratic KL32: 0.043407 ± 0.004270 SE.
- Paired quadratic minus ridge: -0.000068, 95% t CI [-0.007645, 0.007509].
- Per-sample wins: quadratic 13, ridge 14.
- Top-1 agreement: direct 89.1%, ridge 92.4%, quadratic 91.7%.

The result does not support a useful pairwise nonlinear correction under this data budget and objective. It does not prove that all nonlinear mappings fail.
