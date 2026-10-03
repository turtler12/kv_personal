# Next experiment: 2,048-unique one-pass scale test

## Recommendation

Run one prospectively frozen 2,048-unique-TRAIN study before changing the objective. The completed 512-unique run was valid and improved over both fixed comparators on mean NLL gap and teacher KL in both length buckets. Against the common parent, its gains were `0.09197`/`0.08209` for the approximately-256 bucket and `0.09669`/`0.09429` for the approximately-512 bucket. These remain failures of the fixed `0.10` gates. The four-way paired counts were `13/16` and `9/16`; the latter also failed. The result is evidence of useful coverage-schedule movement, not a near-pass that permits threshold relaxation.

A new objective is not yet the cleanest discriminator. CE and teacher KL improved together under broader training, and the endpoint retained strong separation from zero, shuffled-source, and untrained controls. There is no direct evidence that objective conflict caused the remaining fidelity gap. Changing objective weights now would combine a new optimization rule with the unresolved data/update scaling effect.

## Frozen design

- Start from the original step-4608 parent, not the exposed 512 endpoint. Use the same adapter, optimizer, objective, clipping, precision, renderer, 64-token target, seeds, and source-only controls.
- Freeze 2,048 distinct TRAIN articles in 16 ordered blocks of 128. The first 512 identities and order must exactly reproduce the completed one-pass study. The remaining 1,536 cases form 12 new blocks, each with 64 cases per length bucket and 16 cases per bucket-by-Phi-prefix-token quartile. Those 1,536 cases must exclude every historical TRAIN, DEV, and heldout article identity.
- Replay the first 512 updates before continuing. Every CE, KL, normalized MSE, and loss value must agree with the bound prior trace within `1e-5`. Any mismatch invalidates the controlled continuation and stops before the 1,536 new updates or DEV evaluation.
- Freeze 64 new DEV cases, 32 per bucket, before inference. They must be article-disjoint from all historical and new TRAIN/DEV/heldout cohorts. The completed 32-case DEV cohort is retired and cannot be inspected for selection, replacement, thresholds, or qualitative decisions.
- Evaluate exactly three fixed checkpoints on the new DEV cohort: the common parent, the completed 512-unique endpoint (`2f64d70bbe3990942c641c669ba2761b339ca80fef1f54709b5db4a070c91c1c`), and the sole step-2048 endpoint. Retain native full/cached, correct source, physical pre-adapter zero, within-bucket shuffled source, and frozen untrained mapper arms.

This design changes unique-document exposure and optimizer-update count together. It tests whether the complete 2,048-unique schedule is a useful scale direction; it cannot identify which of those two factors caused a difference.

## Fixed prospective criteria

Execution validity remains conjunctive: exact schedules and bindings, finite training and evaluation metrics, 2,048 teacher/mapped/source/optimizer calls, frozen Qwen and Phi manifests, exact first-512 replay, endpoint reload equality, exact native references across checkpoint evaluations, source-only and physical-zero proofs, strict cleanup, and terminal lifecycle closure.

For each 32-case length bucket, the step-2048 endpoint must:

1. improve mean mapped-minus-native NLL gap and mean teacher KL by at least `0.10` relative to the common parent;
2. improve both means by at least `0.10` relative to the frozen 512 endpoint;
3. improve both metrics relative to both comparators on the same at least `20/32` cases;
4. have strictly lower mean NLL and KL than each zero, shuffled-source, and untrained control; and
5. beat all three controls on both metrics on at least `20/32` cases.

The unchanged absolute diagnostics are mean mapped-minus-native NLL gap `<=0.02` and mean teacher KL `<=0.02` in each bucket. Report them separately without relaxing, averaging across buckets, or treating relative improvement as a substitute. No result from this DEV study certifies quality, qualifies a route, or permits promotion. A fully positive relative result authorizes only a fresh heldout confirmation.

Classify a valid run as `2048_UNIQUE_SCHEDULE_SUPPORTED` only if every relative and control criterion passes in both buckets. Use `IMPROVES_OVER_512_ONLY` when the new endpoint clears the fixed comparison against the 512 endpoint but not the parent, and `2048_UNIQUE_SCHEDULE_NOT_SUPPORTED` otherwise. Preserve invalid execution separately from scientific failure.

## Stop condition and alternative

The expected workload is about 20 minutes for 2,048 updates at the observed per-update rate, plus 2,112 source captures and three-checkpoint evaluation. An under-one-hour estimate is a resource plan, not evidence for the mechanism.

If the 2,048 schedule fails, do not add epochs or relax gates on the new DEV cohort. The strongest next discriminator is a separately frozen objective study on new TRAIN and another fresh DEV cohort, preceded by a no-update component-gradient audit. That study should compare the unchanged objective with one predeclared alternative while holding data, updates, capacity, and initialization fixed. It is preferable only after this scale test because it directly tests objective conflict without mixing that hypothesis with another coverage increase.

The study remains limited to WikiText natural continuations and one Qwen-to-Phi edge. Even a positive result would not establish transfer to the other model pairs, semantic tasks, longer continuations, or the full four-model routing system.

## Execution details

All2112 Qwen prefixes are freshly captured on GH200 in FP16. Train and evaluate frozen Phi in FP32 on that same GPU. Seed2026100101, AdamW(lr1e-5,eps1e-6,weight_decay0.01,foreachFalse), clip1.0, CE1+KL1+normalized-prefix-cache-MSE0.02 remain unchanged. Checkpoints0,1024,2048;1024 is audit-only;2048 sole endpoint. Dataset sampling seeds2026100106/2026100107; first512 TRAIN cases and order preserve the preceding coverage run.

Use the existing persistent lock without unlinking it. CUDA admission requires50GiB free,44GiB allocator cap,48GiB owned GPU cap;64GiB host available and RSS cap;30GiB disk reserve. Protect service25085. Source stage bound1200s, recipient2400s, complete run3600s. Models/public source text/configuration/code only; no new model/cache tensor upload. No local MPS run. Preserve every failure and all prior artifacts.
