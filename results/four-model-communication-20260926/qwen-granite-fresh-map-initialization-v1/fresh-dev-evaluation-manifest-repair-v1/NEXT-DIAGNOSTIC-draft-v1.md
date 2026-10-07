# Next diagnostic: freeze the fresh adapter and ablate geometry FiLM on TRAIN

## Why this is the next smallest question

The accepted fresh comparison (`c9fe84a1…`) did not support the evaluated direct map. The direct route changed the approximately-256/512 mean KL from the normalized route's `0.615745/0.745328` to `0.637875/0.746440`, with only `8/32` and `18/32` paired KL wins. Both routes nevertheless beat all three source controls on all 64 cases, so mapped Qwen content contains useful signal, while both remain far from the absolute native references. The earlier probe-only layer evidence favored the direct map, normalization recalibration was supported on fixed TRAIN weights, and cache-MSE supervision was negative. Together, these results reduce the value of another hard-map search, longer training run, or cache-loss change. They leave the learned token-geometry modulation inside the otherwise fixed sparse alignment path as a small, unisolated mechanism.

The hypothesis is that the per-edge FiLM transform in `PositionAwareAdapter.align_latent` distorts useful source signal after the row-stochastic token alignment. This is narrower than claiming that semantic token alignment as a whole is wrong. It asks whether the learned geometry transform helps or hurts when the sparse indices and weights, endpoint weights, source content, scorer, and target execution are held fixed.

## Fixed prospective contrast

Use only the exact 32 accepted Stage1 TRAIN measurement cases, in their frozen order and fixed two buckets (`16` each). They were not selected using fresh DEV outcomes. Do not read or reuse any fresh DEV source tensor, native reference, row, score, or donor assignment.

Load the accepted `fresh_normalized_depth_endpoint_00960` once and freeze every parameter and buffer. For every TRAIN case, construct the accepted sparse `AlignmentPlan` once and run two conditions sequentially:

1. **Control — `learned_geometry_film`:** the current `align_latent` implementation, including learned FiLM scale and shift.
2. **Treatment — `geometry_film_bypass`:** use the same encoded latent tensor, sparse `target_index`, `source_index`, row-stochastic weights, target-token count, and decoded endpoint. Bypass all four FiLM tensors and compute only weighted scatter-add messages: `latent[:, source_index] * weight`. Do not zero parameters, retrain, recalibrate statistics, alter the layer map, or construct an optimizer.

Build one in-RAM native Granite reference per case and score the same fixed 64 continuation tokens under cached-suffix-only execution. Record native parity, mapped/native KL, NLL delta, exact trace/proof geometry, and a manifest proving the endpoint is unchanged before and after both conditions. The treatment implementation must have a tiny CPU equivalence test showing it equals the accepted alignment path when all FiLM weights and biases are zero.

## Prospective interpretation gate

Report both bucket summaries and all paired rows. Classify `GEOMETRY_FILM_HARM_SUPPORTED_ON_TRAIN` only if, in **each** bucket, bypass has lower mean KL, at least `9/16` paired KL improvements, and mean NLL delta no greater than control. Classify `GEOMETRY_FILM_HELP_SUPPORTED_ON_TRAIN` only under the exact symmetric conditions favoring control. Otherwise classify `GEOMETRY_FILM_DIAGNOSTIC_INCONCLUSIVE`.

These gates are mechanistic TRAIN evidence only. They do not qualify a route, certify quality or speed, select a layer map, authorize DEV reuse, or justify an adaptive extension. Any later intervention requires a separate prospective proposal and new held-out data.

## Bounds and stop conditions

The workload is 32 native prefix/full references plus 64 condition-case executions, half the 192 case executions in the accepted 279.2838-second fresh evaluation. Use a fixed `600`-second outer and `480`-second inner deadline with no extension. The in-RAM native bank is exactly `32 × 12,584,704 = 402,710,528` bytes and remains under the existing 1 GiB cap; persist no native or mapped tensor. Retain the accepted 44 GiB allocator cap, 43 GiB process-GPU cap, 64 GiB RSS cap, 64 GiB host-available floor, 30 GiB disk reserve, fixed GH200 UUID, and exclusive lock. Stat the 32 historical TRAIN source files and one endpoint without hashing, copying, or transporting them. Hash no historical tensor and write no new tensor.

Stop before scoring if native parity fails, either condition changes the endpoint/model manifest, traces differ outside the declared FiLM bypass, source-zero/source-only controls fail, resource or time bounds are crossed, or the exact 16/16 bucket inventory is unavailable. Preserve failures as evidence and make no scientific classification from a partial run.
