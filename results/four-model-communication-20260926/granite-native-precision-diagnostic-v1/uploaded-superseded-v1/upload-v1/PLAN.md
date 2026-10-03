# Granite native precision diagnostic v1

## Question and scope

This is a bounded native-recipient diagnostic. It asks whether the frozen Granite
revision behaves differently on an already frozen public TRAIN diagnostic cohort
when its stored BF16 coefficients are loaded without an intermediate FP16 cast,
compared with the historical Phi-to-Granite runtime that loaded the checkpoint
through FP16. Both arms then execute in FP32. This isolates checkpoint-load
precision while holding execution dtype fixed. It does not evaluate an adapter,
select a route, authorize training, or certify quality.

The motivation is exact, local evidence rather than a general claim about
Granite. In the historical `float16 load -> float32 execution` domain, layers
20, 23, 24, 26, 27, and 29 have exactly zero Q and K projection coefficients.
The frozen checkpoint stores nonzero BF16 coefficients at those layers, with
maximum magnitudes from approximately `1.94e-14` through `1.15e-13`; conversion
through FP16 rounds every Q/K coefficient in those six layers to signed zero.
The first native prefix consequently has exactly zero rotated and de-rotated key
variation at the same layers, while every value layer varies. This evidence is
bound by:

- `../layer-correspondence-audit-v2/checkpoint-zero-key-weights.json`, SHA256
  `aa3bef7dd07bda4abc509c43247e11ee54139cf53c8cde8c806e90ce9da07b30`;
- `../layer-correspondence-audit-v2/target-first-target-stats.json`, SHA256
  `38cf73f6422e5afe24da8157e55849045f328ec03c2dffd7ed1eca56ce65a9ef`;
- `../layer-correspondence-audit-v2/target-first-cka-attempt.json`, SHA256
  `d0b1c3face50ac0abd89139afab2c2111b82496c6fe15a6924bfa2425e609171`;
- `../layer-correspondence-audit-v2/failure-triage-v1.json`, SHA256
  `008d9c382f2d2ec14e9cbb102f6469eee4ab945cfc03283f8c47e86e417ee553`.

The model is fixed to
`ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b`
with artifact-manifest SHA256
`696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a`.
No checkpoint conversion is written, uploaded, or adopted.

## Frozen cases

Use exactly the 32 cases whose `audit_split` is `fit` in
`../layer-correspondence-audit-v1/cases-v1.json` (SHA256
`25418e12fe9db85542dee547f19d6cdc8f5b75ce8e1797821db2af8d3c68fa6d`).
Their ordered case-ID digest is
`529f219f386191a3e9e0a0fa035b6e873b622da354349069f4cb27aa98efea83`.
They were fixed before the zero-key result, contain 16 cases in each existing
prefix bucket and eight in each existing Granite prefix quartile, and all have
`study_split=training` and `split=train`. Use only each original public document
and its frozen 65-token continuation. Do not consume the selection or validation
partitions, create a fresh cohort, use counterfactual documents, or inspect any
route DEV result.

The exact 64 labels are `continuation_ids[1:]`; the consumed continuation input
is `continuation_ids[:-1]`. Bind the render, input-ID, label-ID, article, case,
and order hashes before either execution domain starts. Reuse the pure scoring
and trace contract in `continuation_scoring.py` SHA256
`f3de16243bf61fec81465c0919f27c0eabbe0eba0c705a4c0f1c4671533936cb`.

## Matched execution domains

Run on the same H100, Torch/Transformers environment, tokenizer, checkpoint
revision, eager-attention implementation, seed, case order, and input IDs.
TF32 is disabled. Models are frozen, in evaluation mode, with gradients off.
Only one model instance may be resident at a time.

1. `historical_fp16_load_fp32_execution`: load checkpoint shards as FP16, then
   convert the whole model to FP32 and execute in FP32. This must reproduce the
   accepted historical normalized model-manifest SHA256
   `cb28c70e5259b1d90172527e2f045e90134722fe21a8b112b34fd3fcb6fd7954`
   and the six exact-zero Q/K layers.
2. `bf16_load_fp32_execution`: load checkpoint shards as BF16, convert the whole
   model directly to FP32, and execute in FP32. This must preserve the frozen
   BF16 coefficient values exactly under BF16-to-FP32 conversion, including
   nonzero Q/K coefficients at all six implicated layers. Before behavioral
   measurement, freeze the complete loaded-state manifest hash and require the
   second repeat to match it exactly.

These are separate load domains, not interchangeable candidates. They share
FP32 eager execution; checkpoint-load dtype is the only intended model-numeric
difference. Do not mix caches or logits between domains. There is no BF16
execution arm: adding one would change a second factor and is outside this
minimal diagnostic. Run two deterministic matched repeats with counterbalanced load order:
historical then BF16 for repeat 1, BF16 then historical for repeat 2. Strictly
release the model, cache, hooks, and logits and prove CUDA allocated/reserved
zero between loads and at final cleanup. Within each domain, both repeats must
have identical input/render hashes, full-logit hashes, greedy token IDs, and
scalar Q/K evidence; otherwise classify the execution as nondeterministic and
stop interpretation.

## Native behavior measurements

For every case and domain, perform one native full-prefix teacher-forced forward
over the exact 64 continuation targets. Preserve the one-forward trace and
native-prefix proof. Retain output logits in FP32 for scoring/comparison. Record:

- mean 64-token cross-entropy NLL and all 64 gold-token log probabilities;
- all 64 argmax IDs, target-match booleans, top-two IDs/scores/margins, and total
  target argmax matches;
- a shape/dtype-bound SHA256 of every full `[64,vocab]` FP32 logit matrix;
- full-vocabulary KL in both directions, maximum absolute logit delta, RMS logit
  delta, gold-log-probability deltas, and argmax agreement between domains.

Full logits may remain temporarily in CPU memory while the other domain is
loaded so pairwise metrics can be computed. They must never be uploaded,
collected, retained as an output tensor, or used for selection. Persist only
hashes and finite JSON scalars/lists.

Also run the frozen native greedy behavior used by the reviewed native
calibration helper (`native_eval.py` SHA256
`e7369bad8836f19864c7450287588251a8a9f2ec32a22857c4953658c32f474c`):
at most eight generated tokens, accepted-stop evidence, decoded response,
first-token top five, exact token IDs, termination, and complete initial/cached
forward traces. Compare exact greedy token sequences and termination across
domains and repeats. This is behavior evidence, not a factual-answer benchmark.

Aggregate per-case NLL differences as `BF16 minus historical`, overall and by
the two frozen prefix buckets. Report mean, median, every case value, and a
10,000-sample paired bootstrap 95% interval resampled by article with a frozen
seed. Separately report total teacher argmax matches, number of cases with any
teacher argmax disagreement, number with a greedy sequence/termination
disagreement, and the existing descriptive `1e-4` native-NLL tolerance overlay.
Do not merge NLL and token outcomes into a quality score.

## Q/K numerical evidence

For each domain, before inference record finite parameter-manifest hashes and,
for every layer, Q-projection and K-projection coefficient dtype, shape,
nonzero count, minimum nonzero absolute value, maximum absolute value, RMS, and
sum of squares. During the exact native prefix forward, hooks may reduce Q and K
projection outputs immediately to finite scalar nonzero counts, RMS, maximum
absolute values, and token-centered energy per layer. Hooks must not retain
activations or change outputs.

For the resulting native prefix cache, record per-layer raw rotated-key,
de-rotated-key, and value finite status, centered energy, centered Gram norm,
RMS, and maximum absolute value. Record the exact zero-layer lists separately
for Q coefficients, K coefficients, Q activations, raw keys, and de-rotated
keys. The two repeats must agree exactly within each domain. These measurements
explain the precision domains; they are not layer-selection evidence and do not
authorize changing mapper geometry.

## Interpretation fixed before execution

Report two independent descriptive conclusions:

- `NATIVE_TOKEN_BEHAVIOR_CHANGED_ON_FROZEN_TRAIN_DIAGNOSTIC` iff any matched
  teacher argmax ID, greedy token sequence, or termination flag differs between
  the two deterministic domains; otherwise report
  `NO_NATIVE_TOKEN_BEHAVIOR_CHANGE_OBSERVED_ON_FROZEN_TRAIN_DIAGNOSTIC`.
- `PAIRED_NLL_SHIFT_DETECTED_ON_FROZEN_TRAIN_DIAGNOSTIC` iff the paired 95%
  bootstrap interval for mean `BF16 minus historical` NLL excludes zero;
  otherwise report `PAIRED_NLL_SHIFT_NOT_RESOLVED_ON_FROZEN_TRAIN_DIAGNOSTIC`.

Always report the sign and magnitude of the NLL difference, exact target-match
counts, full-logit/KL differences, and Q/K underflow evidence. Neither conclusion
means the BF16-load domain is generally more accurate, preserved on fresh held-out
data, suitable for the adapter, or preferred operationally. The cohort is
TRAIN-only and reused for diagnosis. Any later quality, route, adapter, or
deployment decision requires a separately frozen prospective study.

## Safety and terminal contract

No optimizer, adapter, source model, source capture, checkpoint write, tensor
upload, tensor download, weight mutation, or training is allowed. Require the
original GPU lock, protected service, process/allocator bounds, exclusive output,
bounded timeout, immutable model files, before/after model manifests, complete
trace inventory, strict-zero cleanup receipts, and dead owned PIDs. Output JSON
and logs only. Every protocol, row, receipt, result, and completion marker must
set `quality_certified`, `qualification_allowed`, `route_qualified`,
`promotion_allowed`, and `winner_selected` to `false`. The terminal result must
also set `adapter_used=false`, `training_performed=false`,
`checkpoint_written=false`, and `execution_domains_separate=true`.
