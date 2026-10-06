# OLMo-to-Granite two-source gate v1

Prospective scientific plan only. This document does not select data, approve code, build a payload, authorize GPU work, or qualify a route. Every artifact must keep `quality_certified`, `qualification_allowed`, `route_qualified`, `winner_selected`, and `promotion_allowed` false.

## Question and fixed paired intervention

Test whether one learned scalar gate per Granite target layer can recover useful OLMo information discarded by the accepted `primary_monotone` map. Train two contemporaneous arms sequentially from the exact same independently accepted `primary_monotone` initialized checkpoint:

1. `contemporaneous_primary_pure_kl`: the unchanged accepted `primary_monotone` PositionAwareAdapter and pure-KL objective.
2. `two_source_scalar_gate_pure_kl`: the same adapter state plus one FP32 scalar `alpha_t` per target layer, initialized to exactly zero, with the selected source branch replaced by

       x_gate[t] = x_primary[t] + alpha[t] * (x_secondary[t] - x_primary[t])

The fixed layer-0 anchor branch remains unchanged and is concatenated with `x_gate` exactly where the accepted adapter currently concatenates `[source[selected], source[0]]`. Both selected source tensors are the accepted FP32 de-RoPE OLMo content, and mixing occurs before feature normalization, the 16,384-to-256 encoder, sparse alignment, geometry FiLM, and decoding. The treatment therefore adds a third information layer relative to the existing primary-plus-anchor feature pair; it does not replace or gate the anchor.

At `alpha == 0`, the treatment must implement the exact accepted initialized function. This identity is a code-review and executable-smoke requirement, not an assumption. The study adds no gate regularizer, clamp, sigmoid, temperature, schedule, per-token gate, or gate sweep. It uses only `KL(P_native || P_mapped)` over the accepted 64 scored tokens. No cache MSE or cross-entropy enters either arm.

The accepted cache-supervision intervention is bound as a negative predecessor: it was validly executed but classified `CACHE_SUPERVISION_INTERVENTION_NOT_SUPPORTED`, with only 19/32 and 17/32 paired NLL wins and small mean NLL gains. The accepted selected-layer evaluation likewise did not support its frozen mapping hypothesis. These failures motivate a narrow architecture intervention; they do not select its outcome, prove discarded source information is causal, or authorize threshold changes.

## Frozen secondary source map

Use only the accepted TRAIN-only selected-layer calibration. Its `selection_score_matrix[source][target]` is the fit-32-trained, selection-32-evaluated score

    0.5 * (K_R2 + V_R2) - 0.5 * (anchor_K_R2 + anchor_V_R2)

with fit-only normalization and the already accepted calibration provenance. For each target `t`, exclude the accepted primary source `primary[t]` and source layer 0, choose the remaining source with the greatest exact serialized score, and choose the lowest source index on an exact numerical tie. There is no monotonicity constraint, rescore, outer-diagnostic input, receiver outcome, or fallback.

This rule freezes the secondary map to:

    [4, 4, 4, 6, 8, 8, 7, 8, 7, 7, 8, 9, 9, 11, 11, 15, 17, 17, 17, 17,
     27, 17, 18, 27, 25, 20, 27, 25, 20, 27, 20, 20, 20, 20, 21, 21, 21, 21, 21, 28]

Its canonical JSON SHA-256 is `bbba55a56e22905dc2ff25f22b3044569feb68accf98d88e542a698edb6c2230`. Every entry is in `[1, 31]` and differs from the corresponding accepted primary entry. A future CPU validator must recompute this map directly from the hash-bound accepted matrix and reject any difference before Torch import.

## Code and initialization feasibility gate

The accepted frozen adapter seam is `DirectedAdapter.features`: it gathers the selected source layer, concatenates source layer 0, normalizes, and enters the encoder; `PositionAwareAdapter.forward` then aligns the encoded latent before decoding. Future code must modify only the selected branch at this canonical seam. It must bind the exact accepted helper bytes rather than an unreviewed mutable copy.

After the new DEV64 is independently accepted, a separately reviewed TRAIN-only feasibility package must prove all of the following using exactly four isolated disposable probes: control and treatment on the maximum-source case, then control and treatment on the maximum-target case. Each probe reloads the accepted initializer, creates the exact future AdamW with empty state, computes its forward and gradients, records pre-step identity/gradient evidence, performs exactly one real optimizer step, proves fully initialized AdamW `step`, `exp_avg`, and `exp_avg_sq` state for every trainable parameter, destroys all probe weights and optimizer state, and completes independent strict-zero cleanup. Probe-modified weights cannot be persisted, reused, or become either training start.

- the accepted initializer loads strictly and unchanged into the contemporaneous control;
- treatment construction copies every accepted parameter and buffer exactly, adds only the frozen secondary-map buffer and 40 FP32 zero scalars, and preserves primary-map and layer-0 provenance;
- on accepted TRAIN captures, `alpha == 0` produces exact primary selected features, normalized features, encoded latent, aligned latent, mapped content, mapped cache, cached-suffix logits, KL, and NLL under the actual runtime; exact equality is required where bitwise identity is feasible, and any proposed non-bitwise boundary must be rejected or independently justified before approval;
- before each disposable step, a pure-KL backward pass yields finite nonzero gate gradients and finite nonzero accepted adapter gradients without changing any frozen source or recipient parameter; the matched zero-gate treatment and control must agree on normal accepted-parameter gradients wherever their computations are mathematically identical;
- the implementation avoids materializing unnecessary full primary, secondary, and mixed tensors when an equivalent gather/encode formulation can reduce lifetime, while preserving the formula and gradients;
- the source extreme is accepted TRAIN step 1,692, case `wikitext-train-c0ab49320a3fd6cb02adf251`, with OLMo prefix length 639 and its real Granite prefix length 708;
- the distinct target extreme is the earliest accepted TRAIN-order case among the eight tied at Granite prefix length 720: step 30, case `wikitext-train-bd12b2c0f8b23d2eef92e248`, with OLMo prefix length 579; the deterministic rule is maximum frozen prefix length, then lowest accepted training step, then case ID;
- all four real forward/backward/AdamW-step probes stay below every frozen resource cap. The feasibility launcher has exact 900/780-second outer/inner bounds, permits exactly four optimizer steps total, and returns strict-zero cleanup after every isolated probe.

At the observed maximum source length 639, one 40 x 639 x 8,192 FP32 selected branch is about 0.7800 GiB, and the accepted primary-plus-anchor concatenation is about 1.5601 GiB before treatment delta/mix and autograd storage. The accepted resource evidence observed a 40.951 GiB own-process peak, leaving about 2.049 GiB below the 43 GiB process ceiling, and a 40.287 GiB peak-reserved value, leaving about 3.713 GiB below the separate 44 GiB allocator limit. Forty scalar parameters do not prove feasibility. Any smoke failure stops the study; it cannot relax either cap, shorten the sequence, change precision, reduce rank, or alter the gate formula.

## Outcome-blind shared DEV freeze

Before feasibility or either training arm, a separately reviewed metadata-only preparer must freeze one shared new WikiText DEV64: 32 cases in each accepted prefix bucket and 8 in every bucket-by-Granite-prefix-length quartile. Cases and articles must be unique and disjoint from the complete recorded exposure union at freeze time, including original TRAIN2048, calibration128, initialization16, all historical DEV/evaluation/diagnostic/replay cohorts, and the cache-supervision fresh DEV64.

Selection must adapt the exact independently reviewed selected-layer/cache-supervision metadata-only kernel and its hash-bound corpus, selector, rendering, mesh-data, four-tokenizer inventories, and parquet inventory. Freeze new seed `2026100306` before selection. Preserve the accepted two prefix buckets, accepted render boundaries, all four tokenizer checks (`granite`, `olmo2`, `phi3`, `qwen3`), Granite-prefix reference-quartile construction, deterministic 8-per-bucket-quartile selection, and uniqueness rules. Final order is ascending `(sha256('2026100306:fresh-dev-order:' + case_id), case_id)`. Within each bucket in that frozen order, the wrong-source donor is the cyclic next case and must have a different case and article identity. No fallback, resampling, alternate seed, or outcome-conditioned choice is permitted.

The preparer must discover and bind the complete current exposure union at execution time and fail closed on an unknown identity, unreadable relevant metadata, symlink, empty exposure inventory, or overlap. Selection may use only identities, corpus/tokenizer/render metadata, lengths, buckets, quartiles, and deterministic hashes. It may not read tensors, logits, losses, answers, KL, NLL, or model values. The exact cohort, ordering, donor plan, construction receipt, dependency inventory, and exposure closure must be frozen and independently accepted before feasibility. No DEV tensor or outcome may be loaded until both endpoints are frozen and independently accepted.

## Paired training contract

Run the control first and treatment second in one predeclared sequence. Before each arm, reload the exact accepted initialized checkpoint, verify its stat/crosslink identity, create a fresh AdamW with empty state, and restore the same deterministic seed and runtime controls. Arm-local state, optimizer, caches, model runtime, and CUDA allocations must be destroyed before the next arm. A failed or incomplete control stops before treatment; a failed treatment preserves both arms' evidence and stops without retry.

Both arms use exactly one epoch, 2,048 updates, and the accepted original TRAIN cases and order with schedule SHA-256 `ce32552aab226eefc733deb8a7cb81f38b7d2f559c9760b54fbe4d7930292b65`. Preserve seed `2026100222`, AdamW learning rate `1e-5`, epsilon `1e-6`, weight decay `0.01`, betas `[0.9, 0.999]`, `foreach=false`, gradient-norm cap `1.0`, source-only transfer, primary mapping, layer-0 anchor, rank 256, residual rank 64, sparse alignment, geometry FiLM, FP32 adapter execution, deterministic algorithms, TF32 disabled, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

Weight decay applies through the unchanged optimizer construction to every trainable parameter, including treatment gates. Record per-update loss, KL, gate vector digest and finite range, gate-gradient norm, accepted-adapter gradient norm, clipping, optimizer step, source-only proof, and source/model/checkpoint invariance. Save only each final step-2,048 endpoint. No intermediate checkpoint, early stopping, arm reorder, rerun, or outcome-dependent change is allowed.

The contemporaneous control is mandatory. The historical accepted pure-KL endpoint may be reported as lineage context, but it cannot replace the run-era-matched control or determine the primary paired comparison.

## Shared evaluation and controls

After both training acceptances, capture the shared DEV64 source tensors once and freeze 64 Granite native-full references before scoring either candidate. Evaluate the contemporaneous control then the gated treatment in fixed order on identical cases, renderings, source tensors, native references, scorer, and donors.

Every candidate/case row retains the five accepted arms: `native_cached`, `mapped_correct_source`, physical pre-adapter `physical_source_zero`, deterministic within-bucket `wrong_source`, and the accepted primary-mapping `seeded_untrained` control. Preserve source-zero proof, different-article donor proof, source-only receiver execution, 64 scored tokens, finite values, and unchanged model/checkpoint manifests. Native-full versus native-cached parity requires KL at most `1e-5`, absolute NLL difference at most `1e-4`, and 64/64 argmax matches for both candidates on all cases.

## Frozen gates and interpretation

Report the two 32-case buckets separately. The gated treatment supports this fixed intervention only if every bucket satisfies all of:

- 32/32 native parity passes for both candidates;
- treatment mean mapped-NLL delta at most `0.10`;
- mean NLL-delta gain `control_mean - treatment_mean` at least `0.20 * abs(control_mean)`; if the control mean is zero, treatment must be strictly below zero;
- at least 24/32 strict paired treatment NLL improvements;
- treatment mean mapped-native KL no greater than `1.05` times the contemporaneous control mean;
- at least 31/32 treatment cases beat physical zero, wrong source, and seeded untrained on the frozen joint predicate;
- at most 3/32 treatment cases have mapped-NLL degradation greater than `0.10`.

The inherited absolute references remain mean mapped-native KL at most `0.02` and mean mapped-NLL delta at most `0.02` in both buckets. These thresholds are reused because this study follows the same OLMo-to-Granite cohort geometry, scorer, native-relative metrics, controls, and bounded NLL intervention question as the accepted H cache-supervision comparison; reuse prevents a post-failure threshold change. They are not claimed to be universally optimal. No aggregate overrides a bucket, parity, control, resource, or physical failure.

Passing supports only that this frozen scalar-gate intervention improved the contemporaneous control on this cohort. It does not identify a causal mechanism, show that the secondary layer itself caused the gain, establish optimal sources or gates, certify quality, qualify a route, or authorize promotion.

## Resource, time, disk, and physical closure

Use H100 UUID `GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e`, preserve protected PID `68068`, and preserve lock device `64769`, inode `30718008`. Require 50 GiB free admission, a 44 GiB allocator limit, 43 GiB own-GPU ceiling, 64 GiB process-RSS ceiling, 64 GiB available-host-memory floor, and 30 GiB untouched disk reserve.

Accepted one-arm 2,048-update phases took about 3,077 and 3,086 seconds under 3,600/3,480 bounds. The paired sequential training phase therefore has fixed 7,200/6,960-second outer/inner bounds, exactly twice the accepted per-arm bounds. Its new tensor budget is two final endpoints at at most 1 GiB each plus at most 512 MiB metadata, while the accepted initializer, TRAIN source tensors, and predecessor endpoints remain stat/crosslink only. Fresh DEV capture must derive an exact byte budget from the frozen cases and remains capped at 64 GiB; evaluation permits at most 1 GiB new native tensors and 256 MiB metadata, with 1,800/1,680-second evaluation and 600-second collector bounds.

Historical tensors receive zero content hashes, copies, or transport. Producers bind each genuinely new checkpoint, DEV source capture, and native reference once at finalization; after metadata validation, the independent collector performs exactly one physical content-verification hash per new file. Inventory exact files before hashing, reject symlinks/extras/omissions, preserve failure records, reap owned processes, release the unchanged lock, retain the protected service, and require strict-zero cleanup between arms and at final exit.

## Stop conditions

This plan and its prospective inputs authorize no immediate selection, implementation, build, upload, tensor read, remote operation, or GPU run. After independent plan approval, the next work is limited to the metadata-only shared-DEV preparer. Once that cohort is independently accepted, a separate feasibility execution may be authorized only by independently reviewed exact code, configuration, payload, CPU preflight, fresh resource admission, and feasibility-specific readiness that binds the four probes and 900/780-second bounds above. Plan approval alone does not authorize that GPU execution.

Paired training remains blocked until feasibility completes and is independently accepted, in addition to the DEV cohort, secondary-map replay, exact training code/configuration/payload, CPU preflight, fresh admission, and phase readiness. Evaluation remains blocked until both endpoints and the shared source capture are independently accepted. Any failed probe or phase is preserved and never retried implicitly.
