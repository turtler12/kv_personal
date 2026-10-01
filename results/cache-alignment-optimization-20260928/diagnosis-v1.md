# Completed MPS benchmark diagnosis v1

This is a bounded post-run diagnosis of `mps-v1`. It does not rerun the
benchmark or its independent verifier and makes no quality or route
qualification claim.

## Bound evidence

- `mps-v1/score.json` SHA-256:
  `3dec2ca19d5f47f6d30718b918f8ee4d2769515cefa644bba5ddb206e62144ff`
- `mps-v1/raw-rows.jsonl` SHA-256:
  `21db9626b13a34cfc3e3cd99c8e6ae9eafbafcf13512801b53591f3e9b866918`
- Frozen sparse application snapshot SHA-256:
  `112e25621400919c1a8bbd1d37f13d37ff84c8191d3c7385f413e03c3e8f8bf2`
- Frozen fast pipeline snapshot SHA-256:
  `83a595f509f4ab5bb0932a697b16f692f712ccf51628d76657cb144fbab04179`
- Prior CPU construction/application evidence SHA-256:
  `ffb0a4440dd18610a0212c7b78bdc8cba2e87c6e0a1acdf1b93f4afa66ab83b0`

## Observations

The score contains 10,240 raw rows and 8,192 optimized-versus-dense
comparisons. Its 218 gate errors comprise 216 numerical errors and the 256-
and 512-token speed errors. There are no missing/duplicate-row, historic-output,
generated-output, trace, or dense-preservation errors.

All 216 numerical errors are sparse-only: 72 distinct case/control pairs each
fail in `sparse-sequential-cold`, `sparse-overlap-cold`, and
`sparse-metadata-hit`. The three sparse arms have identical values for every
reported numerical metric in every case/control pair. Of the 72 pairs, 33 are
`mapped` and 39 are `wrongsource`. No native, split-native, no-context,
source-zero, target-zero, or wrong-native logits fail a numerical gate.

The reported maxima are:

- First-logit maximum absolute difference: `0.25`, at
  `test-1024-13/wrongsource` in all three sparse arms.
- Dense-to-optimized KL: `0.005667325109243393`, at
  `20271021-115/wrongsource` in all three sparse arms.
- Raw source-content maximum and RMS differences: exactly `0.0` in all 8,192
  comparisons.
- Aligned-content maximum absolute difference: `3.814697265625e-06`; aligned
  RMS maximum: `3.903453560383241e-08`.
- Mapped-content maximum absolute difference: `3.0517578125e-05`; mapped RMS
  maximum: `1.0732022559523102e-07`.

The first nonzero tensor difference is at sparse alignment. Aligned differences
occur only in sparse `mapped`, `targetzero`, and `wrongsource` rows. Mapped
differences occur only in sparse `mapped` and `wrongsource` rows; target-zero
then zeros the mapped tensor and has zero logit difference. This locates the
perturbation at alignment and shows its propagation through the mapper for the
two controls that subsequently fail logits. The frozen CPU construction
evidence also reports exact Qwen/Phi nonzero alignment weights (`max_abs=0`,
`rms=0`), so the available evidence does not indicate a changed alignment map.

All 8,192 optimized rows match their dense row in generated IDs, EOS state,
decoded answer, normalization, gold/classification fields, receiver-forward
trace, and receiver-prefix-forwarding flag. Each arm has 1,535 EOS-terminated
rows out of 2,048. This is output parity for this run, including identical
non-EOS outcomes; it does not override the failed numerical gates.

The paired cold-overlap ratios are:

- 256: `0.9656421439290997` (3.44% faster than dense, but short of the strict
  `<0.95` gate).
- 512: `1.0117889151993251` (1.18% slower than dense).
- 1024: `0.8331570841054232` (16.68% faster and passing).

Metadata-hit pairs isolate application after metadata preparation. Their median
sparse/dense ratios are `1.0999` at 256, `1.1583` at 512, and `1.1690` at 1024,
with median sparse penalties of 38.8 ms, 116.6 ms, and 232.5 ms respectively.
Thus sparse construction/overlap savings overcome the slower sparse application
only at 1024 in the frozen cold benchmark. Per-case cold ratios remain noisy
(256 spans 0.725--1.317; 512 spans 0.806--1.460), but the medians are the frozen
gate statistic.

## Evidence-supported interpretation and hypotheses

The strongest supported localization is the sparse application reduction. The
frozen dense path uses one matrix multiplication. The sparse path gathers
canonical edges, materializes `messages * weights`, then reduces with
`sum(dim=-2)` and copies rows into the output. Raw tensors and alignment weights
are preserved, while the first discrepancy appears in the result of this
operation. The same discrepancy across all three sparse arms rules out overlap
scheduling and metadata-cache state as explanations.

It is a hypothesis, not directly measured by the score, that separate multiply
and reduction kernels round differently from the dense GEMM/FMA path on MPS.
The float32 aligned error is only a few ULPs, but the frozen mapper raises it to
about `3.05e-05`, and the FP16 receiver can amplify/quantize it into first-logit
steps as large as `0.25`. This explains the observed location and scale pattern,
but only an instrumented kernel comparison can establish the exact MPS rounding
mechanism.

It is also a hypothesis that small-tensor launch, gather, reduction, index-copy,
plan-transfer, and cold worker overheads cause the 256/512 shortfall. The
metadata-hit ratios directly prove that the current sparse application is
slower than dense matmul; they do not individually apportion that cost. The
1024 pass is consistent with the measured CPU construction advantage growing
with sequence length and finally dominating the application penalty.

## Candidate next repair

The narrow CPU candidate is to retain the exact sparse edge/weight plan,
canonical within-row ordering, degree grouping, and edge-chunk bound, but replace
the materialized elementwise multiply plus `sum` with a compact batched
`matmul`/`bmm` reduction over each gathered row group. This keeps gradients,
does not construct the full target-by-source dense matrix, and may both fuse a
kernel boundary and more closely follow GEMM accumulation semantics. It should
first be locked against the dense reference on real, randomized, duplicate-span,
and adversarial CPU plans for outputs and gradients, with unchanged sparse edge
indices/weights and an explicit temporary-memory bound.

CPU success would remain only candidate evidence. The numerical and speed gates
must be remeasured on MPS without threshold relaxation because compact batched
matmul is not guaranteed to reproduce the full dense GEMM's MPS accumulation or
performance.
