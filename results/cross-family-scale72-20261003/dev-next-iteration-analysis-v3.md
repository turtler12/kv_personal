# V6 development diagnosis and next iteration

Scope: development data only. This analysis does not inspect final-set rows or outcomes and does not change the frozen quality, control, parity, or speed gates.

## Result

V6 fixed the V5 numerical failure, but it did not pass development. FP64 ridge accumulation restored finite, dense/sparse-identical behavior and brought 1K sparse recall back to the 95% threshold. The remaining errors are a mixture of two persistent identity/question errors and two to three additional errors at every longer length. This supports one controlled long-context training experiment rather than more updates on the existing 128–1,024-token training distribution.

| Campaign | Selected step | Short-context selection | Sparse recall at 1K / 2K / 4K / 8K | Interpretation |
|---|---:|---:|---:|---|
| V4 | 512 | 94.34% | 61/64, 61/64, 61/64, 62/64 | Stable, but failed the 8K unchanged wrong-source gate |
| V5 | 384 | 94.92% | 54/64, 33/64, 41/64, 1/64 | Numerically invalid FP32 ridge path; dense/sparse parity also failed |
| V6 | 384 | 94.92% | 61/64, 59/64, 60/64, 59/64 | Numerical defect fixed; 1K passes, longer lengths remain below 95% |

V6 failed seven gates: sparse recall and native-gap gates at 2K, 4K, and 8K, plus changed-answer wrong-source accuracy at 8K. Dense/sparse generated-token and EOS parity passed. Every listed V6 sparse error terminated normally with finite logits, so these are answer errors rather than decoding or EOS failures.

## Persistent versus length-dependent errors

V6 sparse errors are keyed below by `(development base, question index)`.

| Length | Total errors | Already wrong at 1K | New relative to 1K |
|---:|---:|---:|---:|
| 1K | 3 | 3 | 0 |
| 2K | 5 | 3 | 2 |
| 4K | 4 | 2 | 2 |
| 8K | 5 | 2 | 3 |

The two errors that persist at every length are:

- `dev-202610030-0001`, question 7: expected `white`, generated `red`.
- `dev-202610030-0007`, question 4: expected `blue`, generated `black`.

One additional 1K error, `dev-202610030-0003` question 7 (`purple` → `orange`), persists at 2K but recovers at 4K and 8K. The longer-context-only error set is small and structured:

- 2K adds base 3/question 2 and base 6/question 6.
- 4K adds base 4/question 5 and base 6/question 6.
- 8K adds base 3/question 2, base 4/question 5, and base 6/question 6.

Thus 40–60% of the errors at 2K–8K are new relative to 1K. The total error count does not explode with length, as it did in V5; it rises from three to four or five and stays near the acceptance boundary. Question 7 accounts for 6 of 17 errors across lengths, but the longer-only failures span questions 2, 5, and 6. Errors occur only in filler placements 0 and 1, but placement is confounded with identity in this eight-base development sample, so it is not evidence for a placement-specific change.

## Wrong-source controls

Counterfactual wrong-source accuracy in V6 is 61/64, 60/64, 59/64, and 58/64 from 1K through 8K. Its changed-answer subgroup is 15/16 at 1K, 2K, and 4K, then 14/16 at 8K. The sole additional changed-answer failure at 8K is `dev-202610030-0001`, question 6. Because the gate requires at least 15/16, that one 8K-specific error causes the changed-answer rejection.

The unchanged-answer subgroup declines from 46/48 at 1K to 44/48 at 4K and 8K. This is consistent with a modest length sensitivity across both ordinary recall and counterfactual controls, rather than a failure confined to a single control arm.

## Training trend

V6 checkpoint selection remained short-context-only. Step 384 was selected at 486/512 correct (94.92%) with mean NLL 0.1970. Continuing the same optimization to step 512 reduced accuracy to 480/512 (93.75%) and worsened mean NLL to 0.3185. Therefore, simply adding more updates to the current short-context training distribution is not supported by this run. Lowering the learning rate is possible, but the present evidence does not isolate excessive step size: 1K already passes, while new errors appear beyond the maximum 1,024-token training bucket.

## One bounded next experiment

Run one new immutable development-only campaign with **training buckets changed from `[128, 256, 512, 1024]` to `[1024, 2048, 4096, 8192]`**. Keep the same 128 training identities, original/counterfactual paired contexts, 512 total updates, rank 64, learning rate `1e-5`, loss, checkpoint schedule, FP64 ridge policy, mapper architecture, inference path, and frozen development gates.

This is a single-factor test of context-length coverage: it retains 128 bases × four lengths = 512 training rows and directly exposes the mapper to every evaluation length. The ridge objective is already normalized by row count, so the larger number of captured tokens does not implicitly weaken its regularization coefficient. Checkpoint selection must remain the existing 128–1,024-token development selection; do not use 2K–8K acceptance rows to choose a checkpoint. After selection, run the frozen full-length development evaluation once. Keep the final set untouched unless every existing development gate passes.

This experiment may trade some short-context fit for length robustness; the unchanged 1K bucket and frozen short-context selection guard that risk. If it still fails on the two persistent 1K identities while eliminating longer-only errors, that would separately motivate a later data-diversity experiment. That conclusion should not be assumed in advance.

## Evidence boundary

The exact error counts above come from repeat 0 of `paired-rows.jsonl` and the frozen `paired-cases.json` for campaigns V4–V6. Selection values come from each campaign's `selection.json`; failed gates come from `REJECTED.json`. The recommendation is a hypothesis derived from development evidence, not a demonstrated quality improvement. V6 remains scientifically rejected, and no general-language capability claim follows from this synthetic recall evaluation.
