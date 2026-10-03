# Qwen3 to Phi3 selected-layer comparison (prospective)

Status: prospective and not yet executed. Existing operator authorization is separate; this plan never authorizes quality certification, route qualification, winner selection, or promotion.

## Question

Does replacing the existing normalized-depth source-layer selection in the
Qwen3-to-Phi3 `PositionAwareAdapter` with the layer audit's frozen
`primary_monotone` selection improve held-out continuation fidelity when every other
initialization, optimization, data, and evaluation choice is matched?

The representation audit is motivation, not answer-quality evidence. On its
held-out audit documents, `primary_monotone` improved mean K R2 by
0.0187709264 (paired-document 95% bootstrap interval 0.0160226227 to
0.0212048531) and mean V R2 by 0.0305015147 (0.0285372239 to 0.0324878829).

## Frozen treatment

The two arms are:

- `normalized_depth`: `[0,1,2,3,5,6,7,8,9,10,11,12,14,15,16,17,18,19,20,21,23,24,25,26,27,28,29,30,32,33,34,35]`
- `primary_monotone`: `[1,1,2,2,7,7,8,8,9,9,9,22,22,22,22,23,23,23,23,26,26,27,27,27,30,30,30,30,30,35,35,35]`

Each list maps the 32 Phi3 target layers to the 36 Qwen3 source layers. The
audit mapping and its `FROZEN-MAPPINGS.json` hash are fixed before this study.

Both arms instantiate a fresh adapter with the same seed, install their map
before initialization, and independently run the same ridge initializer over
the same ordered 16 TRAIN cases. Sharing a previously fitted adapter is not a
valid control because its coefficients were fitted under one map. Each arm
then uses a fresh AdamW optimizer and the same ordered 2,048 unique TRAIN cases
once, with pure native-to-mapped KL and 2,048 updates. No optimizer state is
resumed and no intermediate checkpoint is selected or evaluated.

## Frozen execution domain and geometry

- source: Qwen3, 36 layers by width 2,048, FP16 load
- recipient: Phi3, 32 layers by width 6,144, FP16 load followed by the accepted
  FP32 execution conversion
- adapter rank 256 and residual rank 64
- eager attention, 64 scored continuation tokens
- training/runtime seed 2026100111; initializer seed 2026100112
- AdamW: learning rate 1e-5, eps 1e-6, weight decay .01, foreach false,
  gradient clip norm 1

The complete Phi3 parameter manifest from the completed GH layer audit is the
native-domain reference. It must match before each arm and evaluation and
remain unchanged afterward.

## Data and separation

Reuse the exact physical source captures and exact order for the original
2,048 TRAIN cases. Reusing those tensors avoids transfer or recapture and does
not expose new outcomes. The 16 initialization cases are prospectively fixed as the first 16 case IDs of the exact original TRAIN schedule (not capture-storage order), use seed 2026100112, and are identical across arms. Their prefix-length composition is reported without outcome-based replacement.

Select 64 new DEV articles prospectively with the existing deterministic
WikiText preparation machinery: 32 per prefix bucket and eight per frozen Phi
prefix quartile. Exclude every article in all historical training, evaluation,
fit, audit-selection, audit-validation, and active-study cohorts. Freeze the
IDs, renders, wrong-source derangement, and source-capture declarations before
training. Their Qwen source captures may be produced in place on GH200; no
tensor is uploaded or downloaded. Both endpoints must be frozen before the
first DEV row.

## Evaluation and decision

Evaluate `normalized_depth` then `primary_monotone` in frozen candidate and
case order. Each row retains native-full/native-cached parity,
mapped-correct-source, physical-source-zero, shuffled-source, and frozen
untrained-mapper evidence. All model, adapter, source-capture, call-trace,
target-proof, lifecycle, and strict-zero checks remain fail closed.

For each prefix bucket, support requires all of:

1. mean native-KL improvement (`normalized_depth - primary_monotone`) >= .10;
2. at least 20/32 cases have strict KL improvement;
3. mean mapped NLL degradation <= .05;
4. at most 8/32 cases have NLL degradation > .10;
5. primary-monotone mean NLL delta and native KL beat each of the three source
   controls, with at least 20/32 cases beating all controls on both metrics;
6. all 32 native-full/native-cached rows pass the original exact-argmax,
   1e-4 NLL, and 1e-5 KL parity gate.

The absolute .02 mean mapped-NLL-delta and native-KL references are reported
separately and do not alter the matched-arm classification. Every outcome is
non-qualifying: quality, qualification, route, winner, and promotion flags are
false.

## Practical bound

The run performs 4,096 matched updates total. The completed GH coverage run
measured 6,152.4 seconds for 8,192 updates (about .751 seconds/update), so the
matched training arithmetic alone projects to about 51 minutes. Fresh
initialization, 64 in-place DEV source captures, 128 evaluations, hashing, and
cleanup make a roughly one-hour run plausible but not guaranteed. Conservative
stage bounds are source 1,200 seconds, training 9,000 seconds, evaluation 1,800
seconds, with a 14,400-second inner bound. The existing GH lock, protected PID
25085, 50 GiB free-GPU admission floor, 44 GiB allocator limit, and 48 GiB
process ceiling remain unchanged.
