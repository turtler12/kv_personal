# Qwen3 → Granite: direct-map held-out quality contrast

Prospective draft for independent review only. This document does not select data, authorize GPU/SSH work, queue a run, or qualify a route. All outputs must keep `quality_certified`, `qualification_allowed`, `route_qualified`, `winner_selected`, and `promotion_allowed` false. Campaign status remains `0/48` qualified.

## Question and evidence boundary

Test whether replacing only the accepted normalized-depth target-to-source layer map with the fixed direct diagnostic map improves held-out continuation fidelity after the same additional adaptation budget from one common accepted checkpoint.

The independently accepted representation diagnostic binds 128 previously exposed TRAIN cases split 32 fit, 32 selection, and 64 probe-internal outer cases. Its fixed primary monotone map is:

`[0,4,7,7,8,9,9,9,9,9,12,22,22,22,22,22,22,22,22,22,22,22,22,22,22,27,27,27,27,27,27,27,27,27,27,27,27,27,30,35]`.

On the diagnostic outer split, mean key R² changed from `0.16636368810692623` under normalized depth to `0.2191950642045357` under the direct map, and mean value R² changed from `-0.13257720030300982` to `-0.07238440262069004`. The acceptance explicitly limits this to probe-internal representation evidence on exposed TRAIN articles and rejects answer-quality, route-qualification, and globally optimal-map conclusions. This proposal therefore asks only whether this exact frozen map helps one matched recipient-quality experiment; it does not search maps or treat the diagnostic as quality evidence.

The most recent matched Qwen3→Granite intervention, `qwen-granite-cache-supervision-v1`, was negative: adding normalized prefix-cache MSE failed both buckets' relative gates and absolute references. That failure remains evidence and rules out reusing this study for cache-MSE tuning. Both arms here use pure `KL(P_native || P_mapped)` only.

## Fixed design: common warm start and equal additional budget

Use the accepted normalized-depth `fresh_coverage_endpoint_02496` as the common checkpoint for the historical control and new direct-map treatment. Preserve the accepted `PositionAwareAdapter(36,2048,40,2048)`, rank 256, residual rank 64, FiLM path, sparse alignment, precision contracts, source-layer-zero anchor, model revisions, tokenizer/rendering contracts, seed, optimizer settings, scorer, and runtime controls.

The normalized-depth candidate already exists and must be reused rather than retrained. The independently accepted cache-supervision run trained the exact required pure-KL control from the same step-2,496 checkpoint for 960 updates on the same frozen TRAIN960 order, with seed `2026100222`, a fresh empty AdamW state, and the accepted normalized-depth map. Bind these accepted identities before implementation:

- training config SHA-256 `d71406ad1ac8099de5fc335d4852149ef26c3552d85dfbe178f4113a6fae5d61`;
- training result SHA-256 `0e7d47aa1abd24feef48999f3e4f610d50ab08b017d1c9f15bb043fabe7b750e`;
- physical closure SHA-256 `d213cb70e7e1fd443abcbcf1d6677796f32c83fcfb094482f17f067183c8cce8`;
- independent acceptance SHA-256 `a567b8c07d16e6409de5265c5605762393438e36873d478f37c8f4f8d82b4e4c`;
- start checkpoint SHA-256 `b682a83ec6e989abffc7a028f1930fb979fb75b367ce7814894275ff3d04530b` and start metadata SHA-256 `0ffda2680101e8287bb5101194a1d0b470191a7c933def13e52766c6c8db6010`;
- TRAIN data SHA-256 `9860b6072800e92749486fbeffe310ac86405844724991e60cee229eed7ea1db` and schedule digest `c9c899cd0872f565dcf19badf05bf237f10f325ad7550ddb5584741501c77a32`;
- pure-KL endpoint SHA-256 `a7b37d36e04be25c08f7353818652aa02b7d5a5552ae5840e3a055579fc7a866`, endpoint metadata SHA-256 `11d52d48e30217146641272d9d7138812d8e913f654abb57792386f1bae383d5`, and endpoint-freeze receipt SHA-256 `8615d5d799a666f633c2b8ef964bd9038db011718f809bc3e307fb6e24f79068`.

The preflight equivalence gate must prove from accepted metadata and code contracts that this historical control has exactly the proposed start, TRAIN960 identities/order, normalized-depth map, source-layer-zero anchor, pure-KL objective, 64 scored tokens, seed, optimizer settings, precision/runtime controls, helper identities, 960 optimizer steps, and fresh non-resumed optimizer. Any mismatch or incomplete binding stops the proposal. It does not authorize an automatic control retrain, historical checkpoint rehash, tensor read, copy, or transport.

The two candidates are therefore:

1. Historical `pure_kl_control_endpoint_03456`: the accepted normalized-depth endpoint above, produced by exactly 960 additional updates.
2. New `direct_map_endpoint_03456`: start again from the bound step-2,496 checkpoint, replace only the map with the exact 40-entry direct map above, and train for exactly 960 updates.

The matched budget remains 960 updates per candidate, but the normalized-depth half is closed historical evidence and only the direct-map half is new work. The new arm must consume the accepted TRAIN960 cases in the same frozen order, start from the same step-2,496 checkpoint, instantiate a fresh empty AdamW with the accepted settings, and save only its cumulative-step-3,456 endpoint. Record that this is the deliberate map-altered second pass over TRAIN960 from step 2,496, paired against the accepted normalized-depth pass; it is not continuation from the control endpoint.

Immediately before constructing the new arm at the same lifecycle boundary used by the historical control, reset `torch.manual_seed(2026100222)` and `torch.cuda.manual_seed_all(2026100222)`. Record CPU and CUDA RNG-state digests before reset and immediately after reset, plus deterministic-algorithm, TF32, and CUBLAS settings, so independent review can verify matching RNG treatment. No optimizer resume, cache-MSE term, map refinement, coefficient sweep, seed sweep, schedule sweep, early stop, intermediate endpoint selection, or outcome-conditioned retry is allowed.

This warm-start design is deliberately minimal, but its claim is asymmetric. It tests whether a fixed remap plus 960 updates improves the current accepted system relative to the already completed normalized-depth continuation with the same 960 updates. Because the shared checkpoint was trained under normalized depth, the historical baseline begins functionally aligned while the direct-map arm must adapt inherited weights to a new routing pattern. Reusing the accepted control removes redundant GPU work without changing that asymmetry. A negative result cannot establish that the direct map would fail from scratch, and a positive result cannot establish global map optimality.

A cold-start design from one common seeded initializer would more cleanly compare learning under the two maps, but it would answer a different question and require a full matched training budget rather than this bounded continuation. It is out of scope. Any later cold-start study requires its own prospective plan, training budget, and fresh held-out cohort; its claims must not be merged with this warm-start result.

During TRAIN, Granite may provide online native teacher logits required by the pure-KL objective, but target prefix K/V, hidden states, or oracle prefills must never be inserted into the transferred arm. The mapped recipient path must remain source-only through transfer and cached-suffix-only at Granite. Persist no TRAIN native cache or logits.

## Outcome-blind DEV prerequisite

Do not select fresh data under this draft. Before implementation or GPU work, run a separately reviewed CPU-only metadata audit that binds the current complete exposure union and verifies that one new 64-case cohort remains available. It must include every recorded TRAIN, DEV, calibration, diagnostic, feasibility, capture, training, and evaluation identity through audit time, including all layer-correspondence articles and the completed cache-supervision study.

The audit may read identity, article, tokenizer/render, bucket, quartile, and stat metadata only. It must not read historical tensor values, rehash historical tensors, inspect per-case outcomes, or select cases. Only an independently accepted sufficient audit may permit a separately reviewed deterministic selector to freeze exactly 64 globally case- and article-disjoint DEV cases: 32 in each accepted prefix bucket and eight in each bucket-by-Granite-prefix-length quartile. Freeze one deterministic within-bucket wrong-source derangement with a different article and the accepted recipient-geometry resampling rule. Insufficient strata, ambiguous exposure, dependency drift, or malformed identities stops the study without replacement, merged strata, or fallback selection.

## Frozen evaluation and controls

After independent cohort and source-capture acceptance and after the historical control binding and new direct-map endpoint are independently accepted, freeze exactly 64 shared Granite native-full references before scoring either candidate. Evaluate the accepted normalized-depth endpoint first and the new direct-map endpoint second on identical DEV cases, order, Qwen source tensors, target IDs, donors, native references, and scorer. This is a fresh evaluation of both candidates on the new DEV64; no historical DEV outcome is imported into the comparison.

Retain protocol-v2 physical controls for every candidate/case row: `native_cached`, `mapped_correct_source`, physical pre-adapter `physical_source_zero`, `within_bucket_wrong_source`, and a map-matched `seeded_untrained` control. The two seeded controls must use byte-identical parameter initialization and differ only in their frozen map. Preserve physical source-zero proof, donor/article proof, correct-geometry resampling, source-only transfer, cached-suffix-only Granite execution, immutable model/adapter/checkpoint identities, exact 64-token scoring, strict-zero cleanup, and native-full/native-cached parity.

Replay the established relative gates separately in each 32-case bucket, with normalized depth as baseline and direct map as candidate:

1. mean `KL_normalized - KL_direct >= 0.10`;
2. direct-map KL is strictly lower on at least `20/32` paired cases;
3. mean direct-minus-normalized native-relative NLL delta is at most `0.05`;
4. at most `8/32` cases have native-relative NLL degradation greater than `0.10`;
5. direct map strictly beats physical zero, wrong source, and its map-matched seeded control in both KL and NLL on at least `20/32` cases;
6. native parity passes `32/32` for both candidates: KL at most `1e-5`, absolute NLL delta at most `1e-4`, and `64/64` continuation-token argmax matches.

Report mean mapped-native KL and mean native-relative NLL delta at most `0.02` as separate descriptive absolute references. Passing relative gates while missing either absolute reference remains unqualified evidence. Preserve all failed gates and per-case failures; do not exclude outliers, relax gates, retune the map, or rerun a seed.

## Bounds and stop conditions

The completed paired cache-supervision training took `1916.9173958301544` seconds for 1,920 updates. Its accepted pure-KL control summary records `906.2923738602549` seconds for the exact 960-update baseline; the paired run's remaining shared and transition overhead was about 107 seconds. Only one 960-update arm is new here. Bound new training at 1,200 seconds outer and 1,080 seconds inner: the inner bound covers the observed 906-second arm plus the full observed paired overhead and additional fixed margin, while the outer bound retains another 120 seconds for launcher and cleanup. A prelaunch CPU-only review may reject these bounds before payload freeze, but no extension after observing model outcomes is allowed. The completed 128-row evaluation took `275.5294289588928` seconds; bound this matched 128-row evaluation at 600 seconds outer and 480 seconds inner.

Preserve the accepted GH200 UUID and lock contract, empty external-owner baseline, at least 50 GiB free GPU memory at admission, 44 GiB allocator ceiling, 43 GiB process-GPU ceiling, 64 GiB RSS ceiling, 64 GiB available-host-memory floor, 30 GiB disk reserve, deterministic algorithms, disabled TF32, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Before any remote action, compute an exact storage projection from frozen DEV token counts for 64 new source tensors, 64 new native references, and one new final checkpoint, with conservative serialization allowance plus the separate reserve.

Historical TRAIN tensors and checkpoints are same-file-descriptor stat/manifest crosslinks only: zero historical tensor hashes, copies, or transport. Hash each new tensor only at its established finalization and bounded physical-closure points. Preserve failed-N evidence and original artifacts. Stop on any changed accepted binding, map mismatch, source-zero-anchor mismatch, oracle-prefill evidence, historical tensor rehash, nonfinite value, parity failure, resource/storage admission failure, or incomplete strict-zero cleanup. Stop after one independently accepted comparison; further training or a cold-start test requires a new plan and new DEV.

## Required implementation interfaces after approval

No implementation is authorized by this draft. If independent review approves it, the smallest change surface is:

- `prospective-inputs-v1.json` and review receipt: bind the diagnostic acceptance/result, exact direct map, negative cache-supervision comparison, accepted common checkpoint, TRAIN960 order, the accepted normalized-depth control endpoint and its config/result/closure/acceptance chain, and unchanged helper identities. Add a metadata/code-only equivalence validator whose only non-pass action is to stop.
- `audit-v1/` and `cohort-v1/`: metadata-only current-exposure audit followed by the separately reviewed DEV64 selector and acceptance artifacts; no selector runs during the audit.
- `capture-v1/`: reuse the accepted source-only capture/physical-closure contract for 64 new DEV source tensors, with zero historical tensor hashes.
- `training-v1/training_phase.py` plus tests and protocol: run only the direct-map arm from the accepted start; assert the same TRAIN960 schedule, fresh optimizer, seed/RNG reset and recorded state digests, original source-layer-zero anchor, pure-KL objective, and target-free transferred prefills. The likely helper seam is the accepted selected-layer/adapter construction used by `qwen-granite-cache-supervision-v1/feasibility-objective-contract-v2`; it must accept the exact frozen direct map and fail closed on any other mapping. The accepted normalized-depth endpoint is an immutable stat/manifest input, not a training output.
- `evaluation-v1/evaluate_phase.py`, comparator, tests, and protocol: load candidate-specific map metadata, construct map-matched seeded controls, retain protocol-v2 zero/wrong/native controls and native parity, and apply the frozen paired gates without map or cache-MSE tuning.
- Launchers, payload builders, collectors, physical closures, and independent acceptances for capture, training, and evaluation: preserve the existing admission, immutable binding, metadata-only collection, failure-preservation, and no-implicit-rerun contracts.

The next authorized action, if any, is independent review of this proposal followed by CPU-only preflight design. No fresh-data selection, tensor read, SSH action, payload build, upload, or GPU launch is queued by this file.
