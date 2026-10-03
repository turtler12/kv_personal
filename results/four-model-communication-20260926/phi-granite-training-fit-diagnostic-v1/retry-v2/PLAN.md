# Phi-to-Granite fresh-TRAIN fitting diagnostic

Status: prospective, outcome-blind implementation plan. This is a fitting diagnostic on new TRAIN articles. It does not reuse or rerun the original 160 captures, 128-update schedule, or exposed 32-case evaluation cohort.

## Fixed lineage and question

Every arm starts from the independently accepted Phi-to-Granite update-128 adapter, SHA-256 `ead60c765403e222f2695e2f6c81401aecbc1c6243e94b996e0bcd228ce26fff`, size `616454265` bytes. The training-artifact acceptance is `retry-v3/training-completion-independent-acceptance-v1.json`, 7787 bytes, SHA-256 `d6d21eca7dccff5e41060936666488086b514823c576054868a9c479ae76eb50`. The completed evaluation recovery acceptance is `retry-v3/evaluation-retry-v2/completion-independent-acceptance-v1.json`, 3302 bytes, SHA-256 `13a341749330fbe7a444bd60770014b6c95f45235173eed618448b7e467837e0`. Its exposed-cohort comparison, SHA-256 `c5bda842db672ffa15e88fcb7d263a1523eb69f47ae7d10f0c48dbbfa50d57f6`, showed large relative gains but mean native KL remained about `1.08` to `1.11`, far above `0.02`.

The diagnostic asks whether this fixed adapter and training machinery can fit sixteen new source-conditioned Phi-to-Granite examples under three predeclared objectives. Because the accepted checkpoint contains adapter weights but no optimizer state, every arm creates a fresh AdamW optimizer. This is matched re-optimization from a shared endpoint, not continuation of the original 128-step optimizer trajectory.

## Fresh TRAIN data

Select sixteen WikiText train-partition articles with seed `2026100107`: eight approximately-256-prefix and eight approximately-512-prefix cases. Within each bucket, select four cases from the lower and four from the upper half of the eligible Granite prefix-token distribution. All selected article hashes must be absent from every historical, exposed, retired, staged, diagnostic, TRAIN, DEV, validation, and heldout artifact visible at freeze time, including the original Phi-to-Granite 160 cases and the Qwen-to-Phi fitting diagnostic's sixteen cases.

Bind all four roster tokenizations, exact 64 Granite target tokens, Phi source-capture declarations, article hashes, corpus and tokenizer files, and a within-bucket cyclic wrong-source derangement before model execution. Freeze the balanced order `(short/lower, long/lower, short/upper, long/upper)` repeated four times. Repeat that exact sixteen-case order for 32 epochs, producing 512 schedule rows `{step, epoch, case_id}`. Capture only these sixteen new Phi prefixes. Existing source captures cannot be substituted or recopied into this study.

## Matched objective arms

Reset adapter weights to the accepted update-128 checkpoint, RNG, counters, and a fresh AdamW optimizer before each arm. Use seed `2026100107`, learning rate `1e-5`, epsilon `1e-6`, weight decay `0.01`, `foreach=False`, and global clip norm `1.0`.

- `ce_kl_cache`: `CE(reference,Q) + KL(P_native||Q) + 0.02*normalized_prefix_cache_MSE`.
- `kl_cache`: `KL(P_native||Q) + 0.02*normalized_prefix_cache_MSE`.
- `pure_kl`: `KL(P_native||Q)`; CE and cache-MSE values remain measured with zero coefficients.

Phi and Granite remain frozen; only the adapter updates. Save checkpoints 0, 128, and 512 for every arm. Checkpoints 128 are evidence only. There is no early stopping, checkpoint selection, coefficient sweep, objective adaptation, or continuation from one arm into another.

Retain the accepted per-step and per-case lifetime barrier: delete transient references, `gc.collect`, synchronize, `empty_cache`, synchronize, then record allocated, reserved, peak, and own-process memory. Preserve the original H100 GPU-1 UUID, persistent lock and protected service, `43 GiB` process ceiling, `44 GiB` allocator ceiling, disk reserve, deterministic controls, failure journals, and strict-zero cleanup.

## Frozen TRAIN evaluation

Freeze all three update-512 endpoints before observing any fitting evaluation. Evaluate the shared starting checkpoint and all three endpoints, in fixed order, on the same sixteen TRAIN cases with no updates. Retain native Granite full-prefix and cached parity, mapped correct Phi source, physical pre-adapter zero, within-bucket shuffled Phi source, and independently seeded frozen default mapper. Mapped arms receive mapped cache plus suffix only and never receive native prefix cache.

Require exact source-only and suffix-only traces, physical-zero proof, shuffled-source binding and resampling proof, frozen-default construction, immutable captures, finite manifests, endpoint reload equality, optimizer deallocation, source/target frozen manifests, memory barriers, strict cleanup, and terminal lifecycle closure. Original parity criteria remain measured; parity failure is recorded and does not convert this exposed TRAIN diagnostic into quality evidence.

## Predeclared interpretation

For every candidate and each eight-case bucket, report mean mapped-correct-source native-to-arm KL, mean mapped-minus-native NLL, per-case values, parity failures, and all control advantages. The fitting criterion is mean native KL at most `0.02` in both buckets.

Objective attribution is allowed only in a bucket where the shared starting checkpoint fails the same `0.02` criterion:

- all three endpoints pass: the fixed system fits this small TRAIN cohort under every tested objective; a separately reviewed fresh-coverage study under the original objective may be considered;
- `kl_cache` and `pure_kl` pass while `ce_kl_cache` fails: reference-token CE bias is consistent with the local fitting result;
- only `pure_kl` passes: both reference-token CE and the cache regularizer are consistent with limiting local fit;
- none pass: fitting is not demonstrated under the fixed budget, so broader blind coverage is not supported by this diagnostic;
- any other pattern is mixed and receives no post-hoc ordering.

If the starting checkpoint already passes a bucket, label it already-fit/ceiling and make no objective attribution there. Controls are descriptive: correct-source fit does not establish source-conditioned transfer if zero, shuffled, or default controls also fit. No arm, checkpoint, or objective is selected for promotion. This TRAIN cohort is permanently exposed and cannot become DEV or heldout evidence. The result cannot certify generalization, quality, a route, or promotion.

## Runtime bounds and stop

Run sequential stages with source `600s`, all three training arms `3600s`, and evaluation `900s`, bounded by an inner `5400s` deadline and a separate `5460s` operator deadline for cleanup evidence. Root owns upload, remote dispatch, and lifecycle verification. Stop after 16 new captures, 1536 total updates, three frozen endpoints, and 64 evaluation rows. Any failure preserves partial evidence and does not authorize a rerun, case substitution, threshold change, cap increase, precision change, or DEV access.
