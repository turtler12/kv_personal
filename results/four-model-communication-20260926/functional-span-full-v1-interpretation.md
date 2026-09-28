# Functional-span full-v1 interpretation

Independent CPU-only verification passed with no discrepancies. The verifier
checked all 1,536 streamed optimization steps, all 24 frozen fit records and their
4.2 GiB of saved tensor payloads, the `FITS_FROZEN` phase boundary, all 48 final
rows, every recorded receiver trace, all lineage hashes, and the recomputed summary
and pairwise metrics. The native control remained valid at 8/8 exact with all four
natural documents scoring 64 tokens.

The optimized span arm reached 0/8 exact and a mean paired native natural-NLL delta
of `+0.5682987273`. The unrestricted full-cache arm reached 1/8 exact and
`+0.5610980690`. Mapped was 2/8 and `+0.6924830079`; native was 8/8 and `0.0`.
Neither fitted arm passed the predeclared descriptive rescue screen.

The unrestricted arm rescued one comparison prefix where the span arm failed. This
is a pairwise observation, not proof of a span restriction even for that prefix,
because the finite optimization is not a certified optimum. It does not establish a
general rank bound: the unrestricted comparator failed on the other seven exact
prefixes, and all four natural documents exceeded a per-document `+0.02` native-NLL
delta.

Calibration loss decreased descriptively for both fitted arms, but sealed-suffix
behavior did not broadly recover. Native calibration accuracy was 9/14 on comparison
probes and 14/14 for each of lookup, prose, and relation; the comparison errors further
weaken negative conclusions there. The result remains compatible with inadequate
probe coverage, finite optimization, or poor calibration-to-evaluation generalization.

This experiment used target-native teachers and per-prefix fitted parameters. It is
oracle evidence only: `oracle_target_prefill_used=true`, `quality_certified=false`,
and `checkpoint_promotion_allowed=false`. It provides no source-only transfer result
and no general cache-capacity impossibility conclusion. Machine-readable verification
is in `functional-span-full-v1-verification.json`.
