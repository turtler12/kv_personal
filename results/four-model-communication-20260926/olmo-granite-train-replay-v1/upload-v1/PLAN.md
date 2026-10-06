# OLMo2 → Granite TRAIN Replay v1 — Draft

Status: **prospective plan pending independent review**. This is a bounded TRAIN-only diagnostic. It does not certify route quality, select a winner, or change the accepted route experiment. Execution is covered by the existing user authorization and requires verified code/configuration hashes, tests, independent readiness, and fresh resource admission.

## Question and limit

The completed route evaluation contains a small catastrophic tail in the long-prefix DEV bucket, while the one-pass TRAIN log records each case only at its original encounter. This study measures final-endpoint performance on an outcome-blind sample spanning the original TRAIN order, alongside each case's original pre-update KL. These comparisons describe training-example fit and changes from chronology-dependent encounter states. They cannot identify forgetting, interference, or undercoverage causally. DEV cases or outcomes must not choose the replay cases, gates, checkpoints, or controls.

The only classification is `TRAIN_REPLAY_COMPLETE_UNQUALIFIED`. Every quality, qualification, route, promotion, and winner flag remains false regardless of numerical results.

## Frozen TRAIN cohort

Source data is the accepted route `cases-v1.json` (SHA-256 `97720edec35e67686046342f0264d2e29244472987a051b7edceec32c9d10266`). Within each prefix bucket, preserve the original relative order of its 1,024 TRAIN cases, divide it into four consecutive 256-case order quartiles, and select one-based positions `16,48,80,112,144,176,208,240` from every quartile. This yields exactly 8 cases × 4 order quartiles × 2 buckets = 64 distinct TRAIN cases.

The selector reads only `training_cases`, `training_ids`, and `training_order`. DEV/validation records and loss or metric outcomes are forbidden inputs to selection. After selection is immutable, the accepted 2,048-row `updates.jsonl` is used only to verify each selected case's frozen original step and to support descriptive final-minus-original-preupdate reporting.

Frozen artifacts:

- `data-freeze-v1/selection-v1.json`: SHA-256 `68dc05fb5361a63025b3361d9590ce7dd8064a3fd84f94af9de88f93e4049c15`
- `data-freeze-v1/dependency-bindings-v1.json`: SHA-256 `eeacd70af7522227774d98f6fb4fb729e57abbe0bbc0537575de046b16dc793b`
- `freeze_cases.py`: SHA-256 `523dc4e4c26f617935171238ea7b9174e7cfae7ee8e7fa421c17e64fdd33fa73`

Each selected record freezes its global original step, bucket-local rank, order quartile, quartile offset, article identity, and canonical record digest. It also freezes a bijective within-bucket wrong-source derangement: the next selected case in bucket order, requiring a different case and article. The dependency receipt binds the accepted training config and acceptance, accepted source physical closure, full updates log, completed route evaluation comparison, and evaluation acceptance. The original route case payload remains the source of render and case details; this study copies only the 64 identities and order/control coordinates.

## Fixed execution

Reuse runtime seed `2026100222` and the accepted OLMo2-to-Granite execution domains, normalized-depth mapping, source captures, render records, adapter class, and helper implementations. No source recapture, optimizer, update, target selection, or new model is allowed.

Evaluate exactly two already-frozen checkpoints:

1. `initialized_start` — the accepted normalized-depth initialized checkpoint before the 2,048 updates.
2. `endpoint` — the accepted checkpoint after exactly 2,048 updates.

Create and freeze exactly 64 shared native-full Granite references before scoring either checkpoint. Both checkpoints use this identical reference set for all 64 frozen TRAIN cases, with the same five arms used in the completed route evaluation:

1. native cached parity,
2. mapped correct source,
3. physical source zero,
4. frozen within-bucket wrong source with correct-geometry resampling,
5. original seeded-untrained adapter.

Require native full/cached parity, source-only prefix construction, cached-suffix recipient proofs, exact model, geometry, source and render provenance, unchanged model and adapter manifests, checkpoint identities, strict CUDA cleanup, and all prior false flags. For native-full and cached-suffix token evidence, bind both the flat frozen render digest and the batch-of-one runtime proof digest rather than equating their different canonical encodings. The H100 resource and lifecycle ceilings remain: 1,800-second outer bound, 1,680-second inner cleanup-aware bound, and 600-second metadata/physical closure bound. Use GPU1 UUID `GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e`, protect PID68068, and preserve the original lock device64769/inode30718008. Require 50GiB free admission memory, a 44GiB allocator ceiling, 43GiB own-GPU ceiling, 64GiB host-RSS ceiling and available-host-memory floor, and 30GiB untouched disk reserve. At most 1GiB of new native-reference tensors may be written. Hash those 64 new files once during physical verification; the 64 reused source files and three checkpoint files receive stat/crosslink checks only. Transfer metadata only. No DEV forward is permitted.

## Predeclared reporting

Replay the existing relative gates separately for each 32-case bucket, without changing their arithmetic:

- mean initialized-start KL minus endpoint KL at least `0.10`;
- at least `20/32` paired endpoint KL improvements;
- endpoint mean NLL degradation relative to initialized start at most `0.05`;
- at most `8/32` cases with NLL degradation greater than `0.10`;
- at least `20/32` cases where endpoint beats all three source/control arms in both KL and NLL;
- `32/32` native parity passes.

Report the absolute references of mean KL at most `0.02` and mean native-relative NLL delta at most `0.02` for both checkpoints separately and descriptively. They are not qualification gates.

After the replay cohort and checkpoints are frozen, join the accepted original pre-update KL by exact `(original_step, case_id)` and report endpoint KL minus that value for each case. Summarize this descriptive delta by bucket × original-order quartile, with fixed denominators 32 per bucket and 8 per bucket-quartile, and report counts with endpoint KL at least `7`. Report means and paired counts only; no bootstrap, confidence interval, or optional statistic is allowed. This comparison does not alter the relative gates or classification and must not be used to select a subset, threshold, checkpoint, or follow-up during this study.

## Interpretation and stop rule

Final-vs-encounter degradation concentrated in early order quartiles would describe an order-associated retention pattern; it cannot identify forgetting or interference causally. Uniformly retained TRAIN performance alongside the already-observed held-out tail would be consistent with a generalization/coverage limitation. A replay tail spanning order quartiles would describe unstable or rare hard TRAIN modes. These are bounded interpretations of the fixed diagnostic.

Stop after publishing the 64-case replay, exact controls, predeclared summaries, and `TRAIN_REPLAY_COMPLETE_UNQUALIFIED`. Do not extend training, inspect DEV to tune a response, change thresholds, or certify route quality from this TRAIN-only study.
