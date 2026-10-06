# Qwen3 → Granite fixed cache-supervision proposal

Status: **unapproved prospective proposal only**. This file does not select data, read a tensor, authorize implementation, approve a payload, or permit CPU, remote, or GPU execution. Every artifact must keep `quality_certified`, `qualification_allowed`, `route_qualified`, `promotion_allowed`, and `winner_selected` false for every possible result.

## Evidence boundary and question

The fixed question is whether adding one already-defined reconstruction term to the accepted Qwen3 → Granite training objective improves a wholly new held-out cohort relative to an otherwise matched continuation:

`KL(P_native || P_mapped) + 0.02 * normalized_prefix_cache_MSE`.

This proposal preserves the accepted normalized-depth `PositionAwareAdapter`, its layer mapping, rank 256, residual rank 64, FiLM path, source-layer-zero anchor, and every model and runtime control. It is an objective contrast, not a capacity intervention. It does not attribute prior error to omitted reconstruction supervision, claim that cache MSE mediates NLL, or certify route quality.

The accepted starting point is `fresh_coverage_endpoint_02496`. Its endpoint metadata is SHA-256 `0ffda2680101e8287bb5101194a1d0b470191a7c933def13e52766c6c8db6010`; its accepted training result, physical closure, and independent acceptance are respectively SHA-256 `bfcff342f435726f102723e00e4f2094bda5bd42e6e57a1108984885cb6dda6e`, `8729a54aa86f97f3f6aa61c7e823ac0f8e121ab0d0a7350cf11c1df31fb69d3c`, and `abd0128afe7da1fefb4223c5dfeba1679d6fa63045d31a91e83e428457cf162d`. The accepted protocol is SHA-256 `c3a43bfc6810a4d3db35d58ebc003e2470cc29a46026511ad9f9b5f0ae56d2a0`.

The existing GH training spine already constructs the required evidence and graph. `helper-train_core.py` SHA-256 `5ada9e9ed4572b8655744e6e355ad74b2806ebc7129631ea638e4a9c6a264e3a` extracts detached native Granite prefix content, constructs graph-connected mapped content and mapped K/V, computes geometry-normalized prefix-cache MSE with `adapter.y_scale`, retains mapped-cache gradients, and records KL, MSE, CE, clipping, source-only traces, and optimizer evidence. The accepted pure-KL objective helper, SHA-256 `49f536697651785bd1eb0d2576c483acd7f3350ac0f240b344161e13ee2fb58c`, sets the MSE coefficient to zero. The reviewed cache objective used in the prior H study, SHA-256 `edeb25c253e57df4bda4027ee9d5225ba4b782e1fd63646f98380cbc67552023`, changes only that coefficient to `0.02` and declares no weight sweep. No extra teacher forward, mapped forward, cache conversion, reference tensor, or large persistent activation is required.

The coefficient is not chosen from GH DEV outcomes. It is inherited unchanged from the earlier accepted objective-gradient design and Qwen-to-Phi TRAIN diagnostic recorded by the prior H plan. The exact Qwen3 → Granite held-out contrast has not been run.

## Negative prior and confidence limit

The same fixed objective was tested on OLMo → Granite. Its accepted comparison, SHA-256 `bb029cf4a438b52ec9c56942e3605f122adbcc7238f1bcdd462e205e146e3b2c`, classified the intervention `CACHE_SUPERVISION_INTERVENTION_NOT_SUPPORTED`. Mean NLL gains were only `0.010377524420619011` and `0.015443727374076843`; paired NLL wins were `19/32` and `17/32`; both relative bucket gates and both absolute-target conjunctions failed. That is strong negative evidence for a general cache-supervision benefit and makes this Qwen3 → Granite proposal low confidence. It does not logically resolve the route-specific contrast because the source model, source width, layer map, TRAIN schedule, and accepted endpoint differ.

The accepted independent-capacity GH comparison, SHA-256 `7240daaef960951b65445724149a3519219d5c6e0451e64011a15752731af718`, was also negative. This proposal does not reinterpret that result, combine the capacity branch with cache supervision, or claim a capacity mechanism.

## Fixed matched training contrast

Run exactly two sequential arms. Reset the same accepted step-2,496 checkpoint independently before each arm:

1. `pure_kl_control`: unchanged accepted architecture and objective `KL(P_native || P_mapped)`;
2. `kl_cache_0p02_treatment`: the identical architecture with `KL(P_native || P_mapped) + 0.02 * normalized_prefix_cache_MSE`.

Each arm performs exactly 960 updates over the exact accepted matched-fresh TRAIN960 cases and order, whose schedule digest is `c9c899cd0872f565dcf19badf05bf237f10f325ad7550ddb5584741501c77a32`. Each starts with a fresh empty AdamW state and uses seed `2026100222`, LR `1e-5`, epsilon `1e-6`, betas `(0.9, 0.999)`, weight decay `0.01`, `foreach=false`, gradient-norm cap `1.0`, and 64 scored continuation tokens. Preserve FP32 adapter/source execution, the accepted Qwen and Granite precision contracts, deterministic algorithms, disabled TF32, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

Save only the two final cumulative-step-3,456 endpoints. There is no coefficient, loss-family, optimizer, duration, data-order, checkpoint, architecture, seed, or gate sweep; no early stop, intermediate checkpoint, outcome-conditioned retry, optimizer-state resume, or arm interleaving is allowed. TRAIN loss, MSE, KL, or NLL cannot select an endpoint or change evaluation.

The treatment must persist the exact objective specification and prove on every update that total loss equals KL plus `0.02 * MSE` under the recorded finite scalar values. Both arms retain the full native teacher, mapped suffix, mapped-cache gradient, source-only, frozen-model, clipping, optimizer, resource, and cleanup proofs.

## Bounded feasibility before training

Before a training payload can be approved, a separately reviewed disposable feasibility phase must use metadata-only rules to bind the maximum-source-length and maximum-target-length cases in the accepted TRAIN960. On each distinct extreme, run the treatment from the accepted starting checkpoint with a fresh AdamW optimizer: one forward/backward and one real disposable update to materialize moments, followed by a second forward/backward with moments resident and no second update. Require finite positive adapter and mapped-cache gradients, finite nonzero cache-supervision contribution, exact objective arithmetic, unchanged source and recipient manifests, unchanged source-only execution, and strict-zero cleanup. Write metadata only and no endpoint. Failure under any unchanged cap stops the proposal; it does not authorize reduced tokens, altered coefficient, fewer proofs, or another case.

Because the accepted pure-KL spine already allocates and retains the native content, mapped content/KV, MSE graph, CE scratch, and optimizer evidence, the intervention is expected to add only objective arithmetic and a nonzero gradient contribution through an existing graph. That is a feasibility inference, not a resource waiver. The unchanged GH bounds remain mandatory: at least 50 GiB free GPU memory at admission, 44 GiB allocator ceiling, 43 GiB process GPU ceiling, 64 GiB RSS ceiling, 64 GiB available-host-memory floor, and 30 GiB disk reserve.

## Wholly new outcome-blind DEV64

No recorded DEV cohort may be reused. Before implementation or GPU work, one independently reviewed CPU-only availability audit must bind the corpus, all four frozen tokenizer/render paths, bucket and quartile rules, and the complete current campaign exposure union. That union includes every recorded TRAIN, DEV, calibration, diagnostic, feasibility, capture, training, and evaluation identity through audit time, including the matched-fresh and latent-capacity studies. The audit may enumerate eligible metadata but selects no cases and reads no tensor or outcome.

Only an independently accepted sufficient audit permits a separately reviewed deterministic selector to freeze one new globally case- and article-disjoint DEV64: 32 cases in each accepted `approximately-256` and `approximately-512` prefix bucket and exactly eight in each bucket-by-Granite-prefix-length quartile. The selection seed, exposure parser, global matching algorithm, donor construction, and order must be prospectively reviewed before reading the audit result. Every within-bucket wrong-source donor must use a different article and the accepted recipient-geometry resampling rule. Insufficient strata, dependency drift, exposure drift, malformed identity, or inability to produce 64 globally unique cases stops the proposal without fallback, corpus substitution, merged strata, or retry based on model outcomes.

The availability of such a cohort is unresolved. No audit, selector, source manifest, capture acceptance, or data acceptance for this proposal exists yet.

## Capture and fixed evaluation

After cohort acceptance, capture exactly 64 new Qwen source tensors, source-only. After both endpoints are independently accepted, freeze exactly 64 new shared Granite native-full references before either candidate is scored. Historical source tensors, the accepted starting checkpoint, seeded control, and model artifacts remain same-file-descriptor stat/crosslink inputs with zero new historical tensor hashes, copies, or transport.

Evaluate `pure_kl_control_endpoint_03456` first and `kl_cache_0p02_treatment_endpoint_03456` second on identical cases, order, source tensors, target IDs, donor assignments, native references, and scorer. Every row retains the five accepted arms: `native_cached`, `mapped_correct_source`, physical pre-adapter `physical_source_zero`, `within_bucket_wrong_source`, and the normalized-depth `seeded_untrained` control. Require cached-suffix-only mapped execution, exact 64-token scoring, source-zero and donor proofs, immutable model/adapter/checkpoint manifests, strict-zero cleanup, and native parity for all 64 cases and both candidates.

## Frozen gates and stop rule

Apply the unchanged GH comparison rules independently in each 32-case prefix bucket:

1. mean `KL_control - KL_treatment >= 0.10`;
2. at least `20/32` strict paired KL improvements;
3. mean treatment-minus-control native-relative NLL degradation at most `0.05`;
4. at most `8/32` treatment cases with native-relative NLL degradation above `0.10`;
5. treatment strictly beats physical zero, wrong source, and seeded untrained in both KL and NLL on at least `20/32` cases;
6. native parity passes `32/32` for both candidates.

Report mean mapped-native KL and mean native-relative NLL delta at most `0.02` separately as descriptive absolute references. No aggregate or quartile summary overrides a bucket, parity, provenance, physical, resource, or cleanup failure. Passing relative gates while missing either absolute reference remains unqualified evidence.

Stop after this single contrast regardless of result. A failure permits no coefficient change, extra pass, optimizer change, architecture change, reused cohort, gate relaxation, or outcome-dependent follow-up. A pass supports only this fixed objective intervention. It does not establish mediation, identify a capacity mechanism, qualify the route, certify quality, or authorize promotion.

## Physical and authorization boundary

Reuse the accepted GH200 UUID, lock, empty external-owner baseline, process-group reap, unrelated-service preservation, immutable payload review, CPU preflight, fresh admission, bounded monitor, metadata-first validation, one producer hash plus one independent verification hash for each genuinely new tensor, and atomic local publication contracts from the accepted matched-fresh and latent-capacity studies. Historical tensors receive no new content hash. Use conservative paired-training and evaluation time bounds only after feasibility measurements and a prospective runtime amendment independently justify them; this proposal does not invent those numeric bounds.

Authorization is sequential. Independent acceptance of this proposal permits only implementation and review of a CPU-only availability auditor. A sufficient accepted audit permits selector review and one metadata-only cohort freeze. Accepted data and reviewed code permit disposable feasibility preparation. Accepted feasibility permits capture preparation. Independently accepted capture and training readiness permit the two fixed training arms. Independently accepted endpoints and evaluation readiness permit the one fixed evaluation. This proposal itself authorizes none of those actions.

## Unresolved prerequisites

- independent proposal review and an exact binding receipt;
- a reviewed availability auditor proving a new DEV64 remains feasible after the current complete exposure union;
- a prospectively frozen selection seed and selector review before the audit result is used;
- independently accepted cohort, source capture, and physical closure;
- reviewed objective helper and training producer proving the coefficient is the only scientific delta;
- accepted extreme-case feasibility under all unchanged caps;
- exact prospective serialization, disk, and runtime bounds for two new endpoints and one new evaluation;
- independently reviewed immutable payloads, preflights, admissions, readiness receipts, physical collectors, comparator, and acceptance procedures.
