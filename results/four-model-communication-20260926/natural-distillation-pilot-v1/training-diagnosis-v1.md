# Natural pilot training diagnosis

## Observed result

The run is valid and negative. The step-512 adapter preserved strong source-control separation, but it did not improve native-relative continuation fidelity on the fresh DEV cohort.

Training moved substantially on all 128 optimization documents. Epoch means from `retrieved-v1/gh200/run-v1/recipient/training/updates.jsonl` were:

| Epoch | CE | Native-to-mapped KL | Normalized cache MSE | Total loss | Pre-clip gradient norm |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.3481 | 0.7274 | 1.6683 | 3.1088 | 14.3068 |
| 2 | 2.0460 | 0.5360 | 1.6666 | 2.6153 | 9.4515 |
| 3 | 1.7753 | 0.4383 | 1.6664 | 2.2469 | 9.7068 |
| 4 | 1.5200 | 0.4038 | 1.6653 | 1.9571 | 11.2982 |

For every one of the 128 documents, the fourth visit had lower CE, lower KL, and lower total loss than the first visit. The matched mean changes were `-0.8280` CE, `-0.3236` KL, `-0.0030` MSE, and `-1.1517` total loss. CE and KL were positively correlated across the 512 updates (`r=0.648`). All 512 updates clipped; median clip scale rose only from `0.0840` in epoch 1 to `0.1258` in epoch 4, and the pre-clip norm remained positive with an observed maximum of `234.94`.

The frozen validation result moved in the opposite direction:

| Fresh DEV bucket | Parent NLL gap | Endpoint NLL gap | Endpoint minus parent | Parent KL | Endpoint KL | Endpoint minus parent | Joint improvements |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| approximately-256 | 0.4658 | 0.4760 | +0.0102 | 0.7845 | 0.8131 | +0.0286 | 3/16 |
| approximately-512 | 0.6743 | 0.7216 | +0.0473 | 0.7871 | 0.8440 | +0.0569 | 3/16 |

Across all 32 DEV cases, changes in NLL gap and KL were strongly positively correlated (`r=0.834`); 23/32 cases moved in the same direction on both measures. The endpoint still beat physical source-zero, shuffled source, and the frozen untrained mapper on both mean metrics in both buckets, and all 16 cases per bucket beat all three controls. The adapter retained source information, but the repeated-document optimization did not improve fidelity on unseen articles.

These observations do not show CE fighting teacher KL: both declined on every repeated TRAIN document and usually moved together on DEV. Scalar trajectories cannot establish gradient alignment, so objective conflict remains possible. They also do not establish overfitting from loss alone because the endpoint was not evaluated at a fixed state on the TRAIN cohort. The nearly unchanged, low-weight MSE term does not establish a capacity limit. The supported conclusion is narrower: four passes over 128 documents produced document-specific optimization progress with no transfer to the now-exposed DEV cohort.

## Fixed next discriminator: diversity at matched update count

The proposed 512-unique-TRAIN study is the smallest useful next test, provided it remains a comparison of data diversity rather than a new tuning sweep. Keep the parent checkpoint, adapter capacity, objective, optimizer, clipping, 512 updates, source/recipient precision, and all controls unchanged. Do not launch the conditional Phi-to-Granite study.

Use the original 128 TRAIN documents once plus 384 new article-disjoint TRAIN documents once. Freeze the schedule as four 128-update blocks:

1. Block 1 must exactly replay the old run's epoch-1 case order.
2. Blocks 2-4 each contain 128 different new documents, with 64 approximately-256 and 64 approximately-512 cases per block.
3. Within each bucket and block, preselect new cases into the old block's fixed prefix-token quantile strata before inference. Bind the entire order and all renderings before source capture.

This preserves an identical first 128 updates and replaces only the three repeated passes with matched novel articles. A single unconstrained shuffle of all 512 would confound diversity with the initial curriculum and should be avoided.

Evaluate three immutable checkpoints on one new, outcome-blind DEV cohort of exactly 32 article-disjoint documents, 16 per bucket: the common parent, the completed repeated-128 endpoint (`63b19995cc09555c3fa471c910f4c7bb7332c207f980974d95263e4d8c2b6046`), and the new 512-unique endpoint. The old validation cohort is retired and must not enter selection, thresholds, replacement, or qualitative review. Bind the old endpoint and new data before any new model execution. Native full/cached, correct source, physical source-zero, shuffled source, and frozen untrained mapper remain mandatory for all comparable endpoints.

The prospective classification should be conjunctive and per bucket:

- **Valid execution:** exact schedules and inventories; all metrics finite; frozen models and captures unchanged; native cache parity, source-only traces, checkpoint lineage, strict cleanup, and lifecycle pass.
- **Direct diversity advantage:** relative to the repeated-128 endpoint, the 512-unique endpoint improves mean mapped-minus-native NLL by at least `0.10`, improves mean teacher KL by at least `0.10`, and improves both metrics on at least `10/16` paired cases.
- **Useful fidelity rather than reduced harm:** relative to the common parent, the 512-unique endpoint also improves mean NLL gap by at least `0.10`, improves mean KL by at least `0.10`, and improves both on at least `10/16` cases.
- **Source-control integrity:** at the 512-unique endpoint, correct-source mapping has strictly lower mean NLL and KL than each zero, shuffled, and untrained control, and at least `10/16` cases beat all three controls on both metrics.
- **Preservation:** parent, repeated endpoint, and unique endpoint native Phi references have identical target IDs and argmax IDs, NLL differences no larger than `1e-4`, native-cache KL no larger than `1e-5`, and frozen recipient manifests match.

Classify `DIVERSITY_SUPPORTED` only if all five groups pass in both buckets. If the unique endpoint beats the repeated endpoint but not the parent, classify `REPETITION_HARM_REDUCED_ONLY`; that is evidence against repetition but not support for the mechanism. A valid run that fails the direct diversity gates is `DIVERSITY_NOT_SUPPORTED`. Any control or preservation failure is a harmful/invalid result under the existing priority, not a reason to adjust the cohort or thresholds.

For objective diagnosis, add a descriptive, no-update gradient audit on a predeclared 16-case subset of the original TRAIN cohort, eight per bucket. At the common parent, repeated endpoint, and unique endpoint, compute CE, KL, and MSE gradients separately with respect to the same mapped prefix content and report component norms and pairwise cosine similarities. Do not use these values as a selection gate. A negative CE/KL cosine on at least 12/16 cases with median at most `-0.10` would support objective conflict; otherwise the current scalar loss history and diversity comparison remain the stronger evidence. If diversity is not supported and CE/KL gradients are not conflicting, the study still cannot distinguish optimization from adapter capacity; that would require a separately frozen capacity contrast on another fresh cohort.

Passing this diagnostic would authorize only a subsequent fresh-data confirmation. It would not certify quality, qualify a route, or permit reuse of the new DEV cohort for another choice.
