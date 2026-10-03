# Qwen-to-Phi fresh-TRAIN fitting diagnostic

Status: prospective, outcome-blind implementation plan. This diagnostic is motivated by the completed TRAIN evidence that equal-weight reference-token CE targets a distribution different from the native teacher and that native KL and normalized cache MSE improved slowly. It does not use, reinterpret, or select from any retired DEV outcome.

## Fixed question and objectives

Test whether the existing Qwen-to-Phi mapper and optimizer can fit sixteen new article-disjoint TRAIN examples under three fixed objectives. Every arm starts from the same scale-2048 checkpoint, SHA `0bbb5ecbc3182170fa43cff360ee07739add3fa8ea94c8396c0d7cf63193ad37`, size 392,225,017 bytes. Reset the adapter, optimizer, RNG, counters, and runtime before each arm. The ordered schedule and all source captures are identical across arms.

- `ce_kl_cache`: `CE(reference,Q) + KL(P_native||Q) + 0.02*normalized_prefix_cache_MSE`.
- `kl_cache`: `KL(P_native||Q) + 0.02*normalized_prefix_cache_MSE`.
- `pure_kl`: `KL(P_native||Q)`; CE and cache-MSE coefficients are exactly zero, although both component values remain measured.

Each arm performs exactly 512 AdamW updates with learning rate `1e-5`, epsilon `1e-6`, weight decay `0.01`, `foreach=False`, and global gradient clipping at `1.0`. Recipient and source models remain frozen. Phi runs FP32/eager from the pinned FP16 checkpoint; Qwen capture runs FP16. Mapper architecture, normalization, rendering, 64-token targets, and all CUDA/resource limits match the frozen objective-ablation protocol. There is no coefficient sweep, early stopping, checkpoint selection, endpoint continuation, or alternate architecture.

## Fresh TRAIN data and schedule

Use sixteen new WikiText train-partition articles selected before model outcomes with seed `2026100106`: eight approximately-256-prefix and eight approximately-512-prefix cases. Each bucket contains four lower-half and four upper-half Phi-prefix cases. Article hashes, case IDs, rendered question-free continuation identities, and source files must be disjoint from every historical, exposed, retired, staged, or running cohort scanned at freeze time.

Freeze one deterministic sixteen-case order balanced by alternating bucket and prefix half. Repeat that exact order for 32 epochs, producing 512 schedule rows `{step, epoch, case_id}`. Capture each Qwen source prefix once, hash-bind all sixteen captures, and reuse the exact files for every arm. The frozen within-bucket cyclic derangement supplies shuffled-source donors; no donor crosses a prefix bucket.

Save checkpoint 0 before updates and checkpoints 128 and 512 for evidence only. Only checkpoint 512 is evaluated. Checkpoints 0 and 128 cannot be used for stopping, selection, or promotion. Freeze all three update-512 endpoints before any fitting evaluation.

## TRAIN-only evaluation and controls

Evaluate the starting checkpoint and all three frozen endpoints on the same ordered sixteen TRAIN cases after every endpoint is frozen. Evaluation performs no update. For every candidate and case retain the accepted native full-prefix distribution reference, native cached parity with the original exact-argmax/NLL `1e-4`/KL `1e-5` conjunctive gate, mapped correct source, physical pre-adapter zero, within-bucket shuffled source, and independently seeded frozen default mapper. A native parity failure is recorded and does not abort descriptive collection. Mapped arms receive only mapped cache plus the suffix and never receive the native prefix cache.

Require source-only capture traces, suffix-only recipient traces, physical-zero proof, shuffled-source binding/resampling proof, frozen-default construction proof, exact source-file hashes, immutable model/adapter manifests, optimizer deallocation, no evaluation update, and strict-zero cleanup. This exposed TRAIN cohort is diagnostic data and cannot later become DEV or held-out evidence.

## Predeclared fitting criterion and interpretation

For each objective and each eight-case prefix bucket, compute the mean mapped-correct-source native-to-arm KL at update 512. The fixed fitting criterion is mean KL at most `0.02` in both buckets. Also report mean mapped NLL delta, per-case KL, checkpoint-0 change, all control advantages, strict parity failures, update trajectories, and checkpoint bindings.

Objective-bias interpretations are permitted only in a bucket where the shared checkpoint-0 starting reference fails the same `0.02` mean-KL criterion. If checkpoint 0 already passes a bucket, classify that bucket as already-fit/ceiling and make no training or objective attribution there. The diagnostic records these outcome-blind interpretations without selecting a winner:

- `ce_kl_cache` fails while `kl_cache` and `pure_kl` pass: reference-token CE bias is supported on this TRAIN fit task.
- `kl_cache` fails while `pure_kl` passes: the `0.02` cache regularizer is supported as a limiting bias on this TRAIN fit task.
- all three pass: the fixed mapper/optimizer can fit this small TRAIN cohort under every tested objective.
- none pass: fitting was not demonstrated under the fixed 512-update budget; this is not proof of structural impossibility.
- every other pattern is reported as mixed, with no post-hoc ordering or threshold.

Passing is an expressivity/optimization diagnostic only. Correct-source fitting alone does not establish source-conditioned transfer when physical-zero, shuffled-source, or frozen-default controls also fit; control results remain descriptive and are always reported. The diagnostic does not certify generalization, quality, a route, or promotion. No objective, endpoint, or checkpoint is selected for another study from these results.

## Execution and stopping rules

Use the established GH200 UUID, persistent lock, protected service, 44-GiB allocator ceiling, 48-GiB process ceiling, host/disk reserves, deterministic settings, and strict cleanup. Run stages sequentially: fresh source capture, three reset training arms, endpoint freeze barrier, then four-candidate TRAIN evaluation. Predeclare source `600s`, training `2700s`, evaluation `900s`, and inner `4200s` bounds, with a separate `4260s` operator bound reserved for cleanup evidence; these are operational limits, not adaptive scientific choices.

Stop after the three update-512 endpoints and four-candidate sixteen-case comparison. Any failure preserves partial rows and lifecycle evidence. It does not authorize a rerun, data substitution, longer training, objective tuning, DEV access, or a quality claim. Root owns independent review, operator scripts, and any launch decision.
