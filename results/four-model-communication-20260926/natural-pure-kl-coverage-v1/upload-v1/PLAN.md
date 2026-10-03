# Natural Pure-KL Coverage Study v1

Status: **PROSPECTIVE / NOT EXECUTED**

This TRAIN-only optimization study tests whether training-document coverage, at the same 8,192-update budget as the completed duration study, improves fresh-DEV Qwen-to-Phi transfer. It does not certify quality, qualify a route, select a winner, or authorize promotion.

## Fixed lineage and intervention

- Start from the original pre-fit adapter checkpoint `0bbb5ecb` used by the prior natural studies. Do not start from the 16-case fit endpoint, the one-pass endpoint, or the duration endpoint.
- Use pure teacher KL only, with the same optimizer, dtype, clipping, runtime seed `2026100112`, adapter architecture, rendering, 64 scored tokens, and source-only controls as the completed duration study.
- Construct one fixed 8,192-case TRAIN pass: the original 2,048 TRAIN cases followed by 6,144 new article-disjoint TRAIN cases. The first 2,048 update rows exactly replay epoch one of the completed duration schedule. The remaining rows are ordered once by selection seed `2026100114`.
- Use fresh AdamW state. Run exactly 8,192 updates with no intermediate evaluation, checkpoint selection, early stopping, or adaptive extension. Freeze only the endpoint `endpoint-08192` before DEV evaluation.
- Reuse the original 2,048 source captures byte-for-byte. Capture only the 6,144 new TRAIN sources and 64 fresh DEV sources.

The contrast changes document diversity and exposure frequency together: the duration arm saw 2,048 cases for four epochs, while the coverage arm sees 8,192 cases once. It distinguishes the fixed-compute schedules; it does not isolate diversity from repetition as separate causal variables.

## Outcome-blind cohort

`cases-v1.json` contains 8,192 unique TRAIN articles and 64 fresh DEV articles. All 6,208 new articles exclude the complete pre-construction history inventory of 6,612 article identities, including the 1,984 new Phi-to-Granite coverage articles. Original TRAIN reuse is the sole explicit identity exemption.

The original 2,048 TRAIN cases define Phi-prefix quartile cuts independently within the approximately-256 and approximately-512 buckets. Each bucket contains:

- 256 reused TRAIN cases per quartile;
- 768 new TRAIN cases per quartile; and
- 8 fresh DEV cases per quartile.

Thus each TRAIN bucket has 1,024 cases per quartile, and each fresh DEV bucket has 32 cases. Selection uses only article identity, rendering geometry, and tokenizer lengths. No model outcome is available to selection.

## Evaluation

Evaluate, in fixed order, these frozen candidates on the same 64 fresh DEV cases:

1. `starting_checkpoint`
2. `duration_endpoint`
3. `coverage_endpoint`

For every candidate and case, retain the established native full-prefix/cached parity record, correct-source mapped arm, physical pre-adapter zero, shuffled source, and frozen untrained control. Preserve parity failures as failed criteria while collecting all finite descriptive metrics. Never feed native-prefix cache content to a mapped arm.

The primary contrast is `coverage_endpoint` versus `duration_endpoint`. In **both** prefix buckets it requires all of:

- mean native-KL gain at least `0.10`;
- at least `20/32` cases with strictly lower native KL;
- mean native-NLL degradation no greater than `0.05`;
- no more than `8/32` cases with native-NLL degradation greater than `0.10`;
- at least `20/32` identical cases where correct-source mapping beats physical zero, shuffled source, and frozen untrained control on both KL and NLL; and
- native parity for `32/32` cases for both compared candidates.

Apply the same gates separately to the secondary `coverage_endpoint` versus `starting_checkpoint` contrast. The secondary result does not rescue or combine with the primary result.

Classify:

- `COVERAGE_GENERALIZATION_SUPPORTED` only when the primary gates all pass;
- `COVERAGE_HARMFUL_TRADEOFF` only when the KL gain and paired-improvement prerequisites pass in both buckets and at least one NLL-preservation requirement fails; or
- `COVERAGE_GENERALIZATION_NOT_SUPPORTED` otherwise.

Report the absolute mean native-NLL gap and native KL against `0.02` for all three candidates as separate descriptive references. These absolute references do not alter the relative classification. Report the first-2,048 update replay against duration epoch one at tolerance `1e-5` as a descriptive execution check, not a scientific gate.

All outputs must set `quality_certified`, `qualification_allowed`, `route_qualified`, `winner_selected`, and `promotion_allowed` to false. The fresh DEV cohort is retired after this single comparison.

## Feasibility and fixed limits

Completed duration timing provides the prospective basis:

- 8,192 updates spanned 5,562.647 seconds (`0.679117` seconds/update); the earlier one-pass study measured `0.683057` seconds/update.
- source capture measured about `0.23576` seconds/case; 6,208 captures project to about 24.4 minutes;
- evaluation measured about `0.97794` seconds/row; 192 rows project to about 3.1 minutes.

Observed original TRAIN captures occupy 247.439 GB. Geometry-weighted projection for 6,208 additional captures is 750.050 GB, leaving about 2.806 TB from the previously observed 3.556 TB free before ordinary outputs. Preserve the existing 30 GiB disk reserve and existing allocator/process caps.

Fixed stage deadlines are source capture 4,500 seconds, training 7,800 seconds, and evaluation 1,800 seconds. The inner deadline is 15,600 seconds, outer monitor deadline 15,660 seconds, and SSH deadline 15,750 seconds. Timeout or cleanup failure is execution-invalid and does not authorize a repeat with changed data or criteria.
