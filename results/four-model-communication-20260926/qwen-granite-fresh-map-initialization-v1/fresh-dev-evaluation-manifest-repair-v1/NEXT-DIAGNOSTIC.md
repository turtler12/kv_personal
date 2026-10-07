# Next diagnostic: fixed-endpoint FiLM block bypass on TRAIN

## Question and evidence

The accepted fresh comparison (`c9fe84a1…`) did not support the evaluated direct map. Its approximately-256/512 mean KL was `0.637875/0.746440`, versus `0.615745/0.745328` for normalized depth, with `8/32` and `18/32` paired KL wins. Both maps beat all three source controls on all 64 cases but missed the absolute native references. Earlier probe-only layer evidence favored the direct map, normalization recalibration was supported on fixed TRAIN weights, and cache-MSE supervision was negative. This makes another hard-map search, cache-loss change, or unbounded training extension poorly motivated.

The smallest unisolated implementation component is the complete learned FiLM block inside `PositionAwareAdapter.align_latent`. The proposed diagnostic measures the **directional contribution of that whole block at one fixed, co-adapted endpoint**. A bypass removes geometry weights and all learned scale/shift biases together. Therefore the result cannot identify a geometry cause, establish a quality bottleneck, or predict training an adapter without FiLM.

## Fixed contrast and inventory

Use only the exact 32 accepted Stage1 TRAIN measurement cases, in frozen order and fixed buckets (`16` each). They were fixed before fresh DEV outcomes. Do not read or reuse any fresh DEV source tensor, native reference, row, score, or donor assignment.

Load `fresh_normalized_depth_endpoint_00960` once and freeze every parameter and buffer. Construct the accepted sparse `AlignmentPlan` once per case. Run two sequential conditions:

1. **Control — `LEARNED_FILM_BLOCK`:** unchanged `align_latent`, including geometry weights plus learned scale and shift biases.
2. **Treatment — `FILM_BLOCK_BYPASS`:** use the same encoded latent, sparse source/target indices, row-stochastic weights, target-token count, and decoder, but bypass the entire FiLM block. Messages are exactly `latent[:, source_index] * weight` before the unchanged scatter-add.

Do not zero or modify endpoint state, retrain, recalibrate statistics, alter the map, or construct an optimizer. A CPU unit test must show `FILM_BLOCK_BYPASS` matches the accepted path within absolute/relative `1e-5` when all four FiLM tensors are zero.

For each condition and case, preserve the exact five-arm `fit_probe._measure` inventory: `native_cached`, `mapped_correct_source`, `physical_source_zero`, `within_bucket_wrong_source`, and `seeded_untrained`. Share the same 32 in-RAM full-native references across conditions. Native parity must pass independently in both conditions. Correct-source, physical-zero, within-bucket donor, and seeded-untrained methods must use the condition's declared FiLM setting consistently; no arm may silently use the other condition. Record exact trace/proof geometry and endpoint/model manifests before and after both conditions.

## Prospective directional gate

Report both bucket summaries and every paired row. Use `1e-5` for floating comparisons. The `0.02` absolute mean-KL effect floor is a chosen material-reference threshold, not a statistical-confidence claim.

Classify `FILM_BLOCK_BYPASS_DIRECTIONALLY_FAVORED_ON_TRAIN` only if, in **each** bucket:

- bypass mean KL is at least `0.02` lower than control after the `1e-5` tolerance;
- bypass has at least `9/16` paired KL improvements beyond the tolerance; and
- bypass mean NLL delta is no greater than control beyond the tolerance.

Classify `LEARNED_FILM_BLOCK_DIRECTIONALLY_FAVORED_ON_TRAIN` only under the exact symmetric conditions favoring control. Otherwise classify `FILM_BLOCK_DIRECTIONAL_EVIDENCE_INCONCLUSIVE`.

These are directional TRAIN findings at fixed co-adapted weights. They do not qualify a route, certify quality or speed, identify a geometry mechanism, select a layer map, authorize DEV reuse, or justify adaptive continuation.

## Forward, resource, and stop bounds

Code inspection of `fit_probe._measure` gives six Granite forwards per condition-case: one native-prefix prefill, one `native_cached` suffix, and four mapped suffixes. The shared bank adds one full-native forward per case. The fixed total is therefore `32 + (2 × 32 × 6) = 416` Granite forwards. It includes no Qwen forward because accepted TRAIN source captures are loaded stat-only.

Use exactly 102 resource receipts: target loaded `1`; native-reference cases `32`; native bank frozen `1`; endpoint loaded `1`; each condition has 32 case receipts plus one complete receipt (`66`); final completed `1`. The in-RAM native bank is `32 × 12,584,704 = 402,710,528` bytes under the existing 1 GiB cap. The accepted fresh evaluation used 192 case executions in 279.2838 seconds; this diagnostic has 96 case executions but explicitly counts 416 forwards. Retain fixed `600`-second outer and `480`-second inner deadlines with no extension, plus the accepted 44 GiB allocator, 43 GiB process-GPU, 64 GiB RSS, 64 GiB host-available floor, 30 GiB disk reserve, GH200 UUID, and exclusive lock.

Stat the 32 historical TRAIN source files and one endpoint without hashing, copying, or transporting them. Persist no native or mapped tensor and write no new tensor. Stop before classification if the exact 16/16 inventory is unavailable; parity fails; any arm uses an inconsistent condition; endpoint/model state changes; traces differ outside the declared FiLM bypass; controls fail; or a resource/time bound is crossed. Preserve partial failure evidence without a scientific classification.
