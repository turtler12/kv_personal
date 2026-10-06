# OLMo-to-Granite cache-supervision intervention v1

Prospective scientific plan only. This document does not select data, approve code or a payload, authorize GPU execution, qualify a route, or certify quality. Every artifact must keep `quality_certified`, `qualification_allowed`, `route_qualified`, `winner_selected`, and `promotion_allowed` false.

## Question and fixed intervention

Test one intervention: starting from the independently accepted `primary_monotone` initialized checkpoint, train the unchanged OLMo-to-Granite PositionAwareAdapter with

    KL(P_native || P_mapped) + 0.02 * normalized_prefix_cache_MSE

over the same 64 scored continuation tokens. Cross-entropy has coefficient zero. The accepted `primary_monotone` pure-KL endpoint at step 2,048 is the fixed historical reference and is not retrained. This is therefore an intervention comparison with run-era confounding, not a randomized concurrent causal estimate. A difference can support that adding this fixed cache-supervision term changes the endpoint under the recorded execution contracts; it cannot establish cache MSE as a mediator of NLL, isolate dataset effects, or prove global optimality.

The coefficient `0.02` is frozen from the accepted earlier objective-gradient design and its Qwen-to-Phi matched TRAIN diagnostic. That earlier diagnostic observed a small cache-MSE and NLL change with a small KL cost, but it did not test OLMo-to-Granite, the 32-to-40 `primary_monotone` map, or a one-pass 2,048-article schedule. There is no coefficient, loss-family, seed, architecture, data-order, duration, checkpoint, or gate sweep. No early stopping, intermediate evaluation, checkpoint selection, fallback coefficient, or outcome-dependent rerun is allowed.

## Evidence and limits motivating the test

The accepted selected-layer comparison improved mean mapped KL relative to normalized depth by about 26% in the short bucket and 49% in the long bucket, but it failed the frozen mapping hypothesis because candidate mean mapped-NLL deltas were about `0.229` and `0.286`, above `0.10`, and the short bucket had only 20/32 paired KL wins. Its TRAIN-only calibration improved outer K and V R2 broadly, while absolute V reconstruction remained weak. During the accepted pure-KL 2,048-update training, mean KL fell from about `1.951` over the first 128 updates to `0.713` over the last 128, while normalized prefix-cache MSE increased from about `0.771` to `0.866`. These are observations, not proof that omitted cache supervision caused the heldout NLL gap.

The accepted GH200 TRAIN-fit diagnostic is also contextual only: its later Qwen-to-Granite endpoint improved TRAIN KL and NLL but retained high residual mismatch. It neither selects this H100 loss nor makes H100 TRAIN or DEV outcomes interchangeable. The earlier K/V hybrid probe was an ambiguous inference-time oracle-component diagnostic and did not train a cache-supervised objective.

## Outcome-blind fresh DEV freeze

Before training, a separately reviewed metadata-only preparer must freeze exactly 64 new WikiText DEV cases: 32 in each accepted prefix bucket and 8 in each bucket-by-Granite-prefix-length quartile. DEV is selected first using only article/case identity, tokenizer/render metadata, frozen length cuts, and deterministic hashes. Cases and articles must be mutually unique and disjoint from the exact union of every recorded historical TRAIN, DEV, calibration, fit, diagnostic, capture, training, and evaluation exposure in the four-model study, including the selected-layer calibration 128, its accepted fresh DEV64, and all later Qwen coverage and TRAIN-fit cohorts.

The preparer, tests, exposure closure, candidate audit, final cases, construction receipt, exclusions, readiness, and independent acceptance must be reviewed before any tensor value or model outcome is read. The new DEV cohort must be frozen before treatment training. No DEV source tensor, native reference, logit, NLL, KL, answer, or correctness value may be loaded until the treatment endpoint is frozen and training is independently accepted. Data preparation is a separate future executable; this plan performs no selection.

## Fixed training contract

Use the accepted `primary_monotone` initialized checkpoint produced from the exact accepted 16 initialization IDs, map, normalization, coefficients, seed `2026100222`, and guarded initializer. Start a fresh AdamW with empty state, learning rate `1e-5`, epsilon `1e-6`, weight decay `0.01`, betas `[0.9, 0.999]`, `foreach=false`, and gradient-norm cap `1.0`.

Run exactly one epoch and 2,048 updates over the exact accepted original TRAIN source manifest, cases, and order, with schedule SHA-256 `ce32552aab226eefc733deb8a7cb81f38b7d2f559c9760b54fbe4d7930292b65`. The only intended scientific difference from the accepted primary pure-KL training is changing normalized prefix-cache MSE weight from `0.0` to `0.02`. Preserve:

- the frozen `primary_monotone` 40-entry source-layer map and source-layer-0 anchor;
- source 32 x 8,192 and target 40 x 2,048 content geometry;
- rank 256, residual rank 64, sparse alignment, and geometry-conditioned FiLM;
- OLMo FP16 load to FP32 execution and Granite BF16 load to FP32 eager execution;
- 64 scored suffix tokens, source-only transfer, native-full teacher, and cached-suffix mapped forward;
- deterministic algorithms, TF32 disabled, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`;
- frozen source and recipient parameters, finite positive mapped-cache and adapter gradients, and exact source/model/checkpoint invariance.

The accepted training helper already constructs graph-connected mapped prefix content, captures detached native Granite prefix content, computes normalized prefix-cache MSE with `adapter.y_scale`, then creates the mapped cache. The accepted pure-KL objective multiplies that MSE by zero. The treatment may reuse this exact path and change only the bound objective specification. Persist raw KL, total normalized prefix-cache MSE, CE, combined loss, gradient, clipping, trace, optimizer-step, and source-only proof evidence on every update. No additional channel split or new metric implementation is required.

Save only the final cache-supervised step-2,048 endpoint. No intermediate checkpoint may be saved, evaluated, selected, or used to alter execution. Successful training, lower TRAIN MSE, or lower TRAIN NLL is not heldout evidence.

## Fixed evaluation and controls

After independent training acceptance, capture source-only OLMo tensors for the new DEV64 and freeze 64 shared Granite native-full references before scoring either candidate. Evaluate exactly two candidates once in fixed order: the accepted historical `primary_monotone` pure-KL endpoint and the new cache-supervised endpoint. Both use identical cases, order, renderings, alignment plans, native references, scorer, and mapping-matched seeded control. The historical reference checkpoint and all historical TRAIN tensors are lstat/crosslink only and are never copied or content-hashed again.

Every candidate/case row contains five arms using the exact accepted runtime labels: `native_cached`, `mapped_correct_source`, physical pre-adapter `physical_source_zero`, deterministic `within_bucket_wrong_source` using correct-geometry resampling, and the frozen mapping-matched `seeded_untrained` control. Require exact source-zero proof, different-article donor proof, cached-suffix-only receiver execution, 64 scored target tokens, finite outputs, and unchanged model/adapter/checkpoint manifests.

For both candidates on all 64 cases, native-full versus native-cached parity requires KL at most `1e-5`, absolute NLL difference at most `1e-4`, and 64/64 argmax matches. Each 32-case bucket must also retain the selected-layer control gate: at least 31/32 mapped cases beat physical zero, wrong source, and seeded untrained on the frozen joint control predicate, and at most 3/32 cases may have mapped-NLL degradation greater than `0.10`.

## Predeclared intervention gates

Report short and long buckets separately; no aggregate can override a failed bucket or physical gate. Cache supervision supports this fixed intervention only if every bucket satisfies all of:

- 32/32 native parity passes for both candidates;
- cache-supervised mean mapped-NLL delta at most `0.10`;
- mean NLL-delta gain, defined as `reference_mean - treatment_mean`, at least `0.20 * abs(reference_mean)`; when `reference_mean == 0`, require treatment mean strictly below zero, and never replace the separately required 24/32 strict paired NLL wins with a ratio or aggregate convention;
- at least 24/32 paired cases have lower mapped-NLL delta than the accepted pure-KL reference;
- cache-supervised mean mapped-native KL no greater than `1.05` times the accepted pure-KL reference mean;
- at least 31/32 cache-supervised cases beat all three frozen source-control arms on the frozen predicate;
- at most 3/32 cache-supervised cases have mapped-NLL degradation greater than `0.10`.

The inherited absolute evidence targets remain unchanged: mean mapped-native KL at most `0.02` and mean mapped-NLL delta at most `0.02` in both buckets. Passing relative intervention gates while missing either absolute target is reported only as bounded relative evidence. Even joint passage does not qualify a route, prove mediation, certify another model pair, or authorize promotion. All five terminal flags remain false regardless of outcome.

## Physical closure and resource contract

Use H100 UUID `GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e`, preserve protected PID `68068`, and preserve the persistent lock at device `64769`, inode `30718008`. Require 50 GiB free GPU admission, 44 GiB allocator limit, 43 GiB own-GPU ceiling, 64 GiB process-RSS ceiling, 64 GiB available-host-memory floor, and 30 GiB untouched disk reserve. Training has conservative 5,400/5,280-second outer/inner bounds; evaluation retains 1,800/1,680-second bounds; each physical collector is bounded to 600 seconds.

Use one-case tensor lifetimes and strict-zero cleanup. Inventory physical files before hashing. Historical source tensors, initializer, accepted pure-KL endpoint, seeded control, model artifacts, and native tensors from prior studies are stat/crosslink only: zero historical tensor hashes, no copies, and no tensor transport. Each producer records the new file's content binding at finalization; after all metadata is validated, the independent physical collector performs exactly one content-verification hash of each genuinely new source capture, native reference, and treatment endpoint. No other phase rehashes those files. Preserve failure evidence, reap owned processes, release the unchanged lock, and leave the protected service present.

Implementation should reuse accepted selected-layer training/evaluation functions through exact hash-bound imports where their immutable contracts permit it. If those contracts reject a new objective or study root, a narrow study-specific driver or collector adaptation may be added while preserving the lifecycle, validation, resource, and cleanup semantics. It must introduce no new framework or dependency and may change only the objective mathematically.

## Stop conditions

This plan and `prospective-inputs-v1.json` authorize no data selection, code freeze, payload build, upload, tensor read, remote action, or GPU run. The next permissible work is a separate metadata-only fresh-DEV preparer and exposure audit, followed by independent review. Treatment training remains blocked until the DEV cohort, code, objective arithmetic, exact predecessor bindings, payload, CPU preflight, and phase-specific readiness are frozen. Evaluation remains blocked until independent treatment-training acceptance and accepted source capture. Any failed phase is preserved and never retried implicitly.
