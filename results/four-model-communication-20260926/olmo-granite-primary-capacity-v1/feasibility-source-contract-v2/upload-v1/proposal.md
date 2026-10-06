# OLMo-to-Granite independent primary-capacity proposal

Status: **unapproved prospective proposal only**. This document does not authorize an availability audit, cohort selection, implementation, tensor access, payload construction, remote operation, or GPU execution. Every future artifact must keep `quality_certified`, `qualification_allowed`, `route_qualified`, `promotion_allowed`, and `winner_selected` false.

## Evidence and fixed question

The accepted two-source comparison (`olmo-granite-two-source-gate-v1/evaluation-v1/comparison-v1.json`, SHA-256 `909139119e37e3d0d952702234607447c3f12a9b68662a6d38adcc686b87bd12`) classified the scalar-gate intervention as `TWO_SOURCE_GATE_INTERVENTION_NOT_SUPPORTED`. Relative to its contemporaneous primary-only control, the treatment worsened mean mapped-native KL from `0.5930379778` to `0.7689213250` and mean mapped-NLL delta from `0.2046239357` to `0.3718949128` in the approximately-256 bucket. In the approximately-512 bucket it worsened KL from `0.7061234592` to `0.9339266773` and NLL delta from `0.3161799423` to `0.5133175589`. It produced only 2/32 and 3/32 paired NLL wins. Native parity and the three source controls passed, so the aggregate result is evidence against that fixed scalar fusion intervention rather than evidence of an invalid evaluation.

The accepted TRAIN2048 metadata points in the same direction. Over the final 128 updates, the contemporaneous primary arm had mean KL `0.7126434606`, CE `2.0541127259`, and normalized prefix-cache MSE `0.8656464359`; the two-source treatment had `0.9132496300`, `2.2676638402`, and `0.9174750666`. The treatment alpha norm reached `0.0094980933`, so the intervention was active. Prior accepted cache supervision produced only small NLL changes and did not pass its paired gates. These are observations. They do not prove a capacity bottleneck, rank optimality, layer optimality, or model quality.

The single prospective question is: **does one independently encoded rank-64 residual branch from the same accepted primary OLMo features improve a matched primary-only adapter?** No alternate source, fusion rule, objective, rank, layer map, branch width, nonlinear branch, or hyperparameter sweep is in scope.

## Frozen adapter and capacity intervention

Bind the accepted adapter implementation `mesh_adapter.py` SHA-256 `9ecff4481e3e849f7f1992339661f79386681f6d22b87dddf78e727b96182840` and selected-layer helper SHA-256 `e686dd2f531bbdc7cd2e0507de7fa5181d6d8053fc7dd349c4a7bdcc60b8b311`. Its frozen dimensions are:

- source layers 32 and source cache width 8,192;
- target layers 40 and target cache width 2,048;
- main rank 256 and nonlinear residual rank 64;
- normalized primary feature width 16,384, formed from the accepted primary selected layer and unchanged layer-0 anchor.

The accepted adapter has nine trainable tensors and 194,908,160 trainable parameters. Preserve its primary mapping, anchor, normalization buffers, 256-rank encoder/decoder, sparse row-stochastic alignment, geometry FiLM, bias, and nonlinear residual decoder byte-for-byte.

For each target layer, let `x` be the exact accepted normalized 16,384-wide primary feature and let `A` be the accepted frozen sparse row-stochastic alignment. Add exactly two trainable tensors:

- `capacity_encoder`: `[40, 16384, 64]`, initialized by the exact isolated procedure below;
- `capacity_decoder`: `[40, 64, 2048]`, initialized to exact positive zero.

The initializer is frozen as a CPU-only operation with no other random call before it: construct a new CPU `torch.Generator`, call `manual_seed(2026100222)`, then call `torch.randn((40, 16384, 64), generator=generator, device="cpu", dtype=torch.float32)` exactly once and apply `mul_(0.0078125)` exactly once to that tensor. The multiplier is the exactly representable FP32 value `1 / sqrt(16384)`. Copy the completed tensor to the execution device only after initialization. Construct the zero decoder without consuming RNG. Do not read or advance global RNG state, and do not reuse the generator for any other tensor. The control's nine trainable tensors and every accepted buffer remain byte-identical. Future CPU tests and metadata must bind the generator device, seed, call order, shape, dtype, scale, raw initialized encoder digest, exact-zero decoder digest, and unchanged base manifest; two independent executions must reproduce the same branch digests.

The branch is fixed as:

```text
capacity_latent = x @ capacity_encoder
capacity_aligned = A(capacity_latent)
capacity_output = capacity_aligned @ capacity_decoder
normalized_output = exact_zero_residual(accepted_normalized_output, capacity_output)
```

`A` uses the already accepted indices and row-stochastic weights. It adds no learned alignment, FiLM tensor, gate, bias, clamp, schedule, or alternate map. `exact_zero_residual` must return the accepted normalized output with identical raw bits when `capacity_decoder` is all zero; it must not execute an addition at that boundary.

The backward contract is the derivative of the declared sum. Before the first optimizer step, the base path receives its unchanged gradient, `capacity_decoder` receives a finite nonzero gradient, and `capacity_encoder` receives an exact-zero gradient because the decoder is zero. The first real optimizer step must make at least one decoder value nonzero. A second forward/backward on the same case, with full AdamW moments resident and no second step, must give both branch tensors finite nonzero gradients. Source and recipient model parameters remain frozen with no gradients.

The branch adds exactly 47,185,920 parameters: `40 × 16,384 × 64 = 41,943,040` encoder parameters and `40 × 64 × 2,048 = 5,242,880` decoder parameters. The treatment therefore has 242,094,080 trainable parameters, a 24.21% increase. Added FP32 weights occupy exactly 188,743,680 bytes (180 MiB). Weights, gradients, and two AdamW moments add approximately 720 MiB of persistent training storage, excluding step scalars and activations.

The endpoint ceiling is frozen at 1 GiB and may not be raised. The accepted floating manifest contains 196,382,720 FP32 values, or 785,530,880 raw bytes, and the accepted `selected` buffer contributes 40 int64 values, or 320 raw bytes. The treatment's finite manifest adds exactly two named FP32 tensors and raises the total tensor payload to 974,274,880 bytes.

Before implementation, a metadata-only serialization-contract review must freeze the same uncompressed PyTorch ZIP/pickle format and the exact state inventory: nine accepted parameters, five accepted buffers including `selected`, and the two new parameters, for 16 tensor-storage members; plus exactly `data.pkl`, `byteorder`, `version`, `.format_version`, `.storage_alignment`, and `.data/serialization_id`, for 22 archive members. Under the ZIP/ZIP64 format, the variable local and central name/extra/comment fields are each bounded by their 16-bit length fields. Charging every member the full `30 + 65,535 + 65,535` local-header bytes and `46 + 65,535 + 65,535 + 65,535` central-header bytes yields a worst-case 7,210,522 header bytes (6.877 MiB) across 22 members. Cap the six fixed metadata payloads together at 1 MiB, and cap end records, data descriptors, alignment, and all remaining fixed metadata at 1 MiB. The resulting format-derived overhead remains below 8.877 MiB; the contract nevertheless reserves a hard 32 MiB maximum.

The hard endpoint maximum is therefore 1,007,829,312 bytes, leaving 65,912,512 bytes (62.86 MiB) below 1 GiB. The producer must reject compression, shared or additional storages, a different key inventory or ordering, a different serialization format, metadata above the sub-bounds, or an endpoint above that maximum. This proof uses only accepted manifest counts, finite key lengths, checkpoint metadata, and serialization-format limits; it permits no tensor read, allocation, model construction, or trial serialization. If independent review cannot validate these member counts and format bounds, the proposal stops rather than increasing the ceiling.

The added branch costs `40 × (S × 16,384 × 64 + T × 64 × 2,048)` multiply-accumulates per example, plus sparse alignment. This is about 30.51 billion MACs (61.03 GFLOPs under the two-FLOP convention) on the maximum-source case and 29.23 billion MACs (58.47 GFLOPs) on the maximum-target case. It adds 180 MiB of inference weights. A supported quality result would not establish a speed/quality win; that would require a later prospectively matched equivalent-quality latency study.

## Outcome-blind DEV chronology

The Qwen-to-Granite capacity study's new DEV cohort must freeze and receive independent acceptance before this study performs its own availability audit. The H audit must then bind the complete current exposure inventory and globally exclude that Qwen cohort plus every other recorded TRAIN, DEV, initialization, calibration, fit, diagnostic, capture, training, and evaluation article through audit time.

Before adapter implementation or any GPU action, run one independently reviewed CPU-only availability audit. It may use only frozen corpus, tokenizer, rendering, prefix-length, quartile, case identity, article identity, and exposure metadata. It must prove at least eight eligible, globally article-disjoint cases in each of the eight `(prefix bucket, Granite-prefix quartile)` strata.

Use the accepted identity contract. A candidate identity is the pair `(prefix_bucket, id)`. Within each prefix bucket, candidate IDs and `article_sha256` values must each be unique. Across buckets, a repeated textual ID is a coherent alias only when it maps to exactly the same `article_sha256`, `corpus_revision`, `source_file_sha256`, `split`, and `study_split`; any disagreement is an identity failure. Document, continuation, render length, and their own content hashes may differ across coherent bucket aliases and must continue to pass their row-local hash checks rather than being equated. Globally, each textual ID must map to one coherent article/corpus identity, and exposure matching is by article identity across all aliases, not merely by bucket-local candidate identity. The eligibility proof and final matching remain globally article-disjoint. The selected DEV64 must contain 64 globally unique textual IDs and 64 globally unique articles, so no coherent alias can be selected twice.

An unavailable Qwen cohort binding, incomplete exposure source, malformed or incoherent identity, symlink, changed dependency, duplicate bucket-local identity/article, global article collision, or short stratum stops this proposal. There is no fallback corpus, merged stratum, altered seed, smaller cohort, retry justified by model outcomes, or reuse of an exposed DEV case.

Only after independent audit acceptance may a separately reviewed metadata-only selector freeze one new H DEV64 with 32 cases per prefix bucket and eight per bucket-quartile stratum. It must revalidate the complete exposure union immediately before and after selection and freeze case order and different-article within-bucket wrong-source donors. The exact cohort must be accepted before capacity implementation or feasibility. No model, tensor, logit, loss, answer, KL, NLL, or prior outcome may influence availability or selection.

## Four fixed disposable feasibility probes

The TRAIN source is the accepted `olmo-granite-route-v1/data-v1/cases-v1.json`, 18,739,210 bytes, SHA-256 `97720edec35e67686046342f0264d2e29244472987a051b7edceec32c9d10266`. Define source length `S` as `render_checks.olmo2.prefix_tokens` and target length `T` as `render_checks.granite.prefix_tokens`. Select the source extreme by maximum `S`, then maximum `T`, then lowest accepted TRAIN step, then lexicographic case ID. Select the target extreme by maximum `T`, then maximum `S`, then lowest accepted TRAIN step, then lexicographic case ID. These rules use only frozen lengths, order, and identity metadata and consult no loss, model value, or outcome. They fix two distinct cases:

- maximum source: accepted step 1,692, `wikitext-train-c0ab49320a3fd6cb02adf251`, `S=639`, `T=708`;
- maximum target: accepted step 652, `wikitext-train-c1d3603fa6d805b903aea3f2`, `S=607`, `T=720`; eight cases tie at `T=720`, and this case has the greatest `S` among them.

Run exactly four isolated probes in fixed order: control then treatment on the maximum-source case, followed by control then treatment on the maximum-target case. Each probe reloads the identical accepted primary checkpoint, resets seed `2026100222`, creates fresh AdamW, performs one forward/backward and one disposable optimizer step, then performs a second forward/backward on the same case with complete moments resident and no second step. Destroy all probe weights and optimizer state after metadata capture. No probe endpoint may be saved or reused.

The probes must establish strict control checkpoint loading; treatment inventory differs only by the two declared tensors; exact initial forward equality; the staged first- and second-backward gradient contract; finite loss and gradients; no source or recipient gradient; complete optimizer state; unchanged accepted parameters before the first step; exact parameter and buffer inventories; and strict-zero cleanup. Record metadata only, including case IDs, `S/T`, gradient norms, tensor inventories, memory observations, lifecycle, and cleanup. Do not write tensors, logits, loss vectors, checkpoints, or reusable optimizer state.

Retain the accepted H resource ceilings: H100 UUID `GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e`, protected PID 68068, 50 GiB free admission, 42 GiB allocator limit, 43 GiB own-GPU ceiling, 64 GiB RSS ceiling, 64 GiB host-availability floor, and 30 GiB disk reserve. Use 900/780-second outer/inner feasibility bounds. The accepted predecessor's observed allocator margin was only about 178 MiB, whereas this branch adds about 720 MiB of persistent FP32 parameter/gradient/moment storage plus activations. Feasibility is therefore a material unresolved risk. Any cap, timeout, finiteness, identity, gradient, lifecycle, or cleanup failure stops the proposal without reducing rank, precision, cases, tokens, controls, or evidence.

## Matched paired training

Both arms start from the same independently accepted primary-monotone initialized checkpoint, SHA-256 `2d80cb4e4bfb50aea27b79066483ba5bd472d6fd7e6f35430656c833a5a4062c`. Run control first and treatment second, retaining the resulting sequential-order confounding. Before each arm, reload that checkpoint, restore seed `2026100222`, and create a fresh empty AdamW state.

Use the exact accepted TRAIN2048 order with schedule SHA-256 `ce32552aab226eefc733deb8a7cb81f38b7d2f559c9760b54fbe4d7930292b65`, one epoch and 2,048 updates per arm. Preserve pure KL over 64 scored continuation tokens, LR `1e-5`, epsilon `1e-6`, betas `[0.9, 0.999]`, weight decay `0.01`, `foreach=false`, gradient clipping `1.0`, FP32 adapter execution, deterministic algorithms, disabled TF32, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, source-only transfer, primary mapping, layer-0 anchor, normalization, sparse alignment, geometry FiLM, rendering, precision, and source order.

The control uses the unchanged accepted adapter. The treatment adds only the fixed branch. Save only the final step-2,048 endpoint for each arm. No early stopping, intermediate selectable endpoint, arm reorder, optimizer continuation, rank sweep, objective change, alternative initialization, or outcome-dependent rerun is allowed. TRAIN metrics are descriptive and cannot select or tune the treatment. Historical tensors and checkpoints remain same-file-descriptor stat/crosslink inputs with zero new content hashes, copies, or transport; only the two new endpoints receive producer hashes and one post-metadata physical-verification hash each.

## Shared fresh evaluation and frozen gates

After both endpoints and the new H DEV64 are independently accepted, capture the 64 source tensors once and freeze 64 shared native-full references before loading either candidate. Evaluate control first and treatment second on identical cases, renderings, source tensors, native references, target IDs, donors, and scorer.

Retain the five accepted arms exactly: `native_cached`, `mapped_correct_source`, physical pre-adapter `physical_source_zero`, deterministic within-bucket `wrong_source`, and the accepted primary-mapping `seeded_untrained` control. Preserve source-zero proof, different-article donor proof, source-only receiver execution, 64-token scoring, model/checkpoint invariance, native parity, and strict-zero cleanup.

Apply the unchanged accepted H gates independently in both 32-case prefix buckets:

1. native parity passes 32/32 for both candidates;
2. treatment mean mapped-NLL delta is at most `0.10`;
3. `control_mean - treatment_mean >= 0.20 × abs(control_mean)`; if control mean is zero, treatment must be strictly below zero;
4. at least 24/32 strict paired treatment NLL improvements;
5. treatment mean mapped-native KL is no greater than `1.05` times the control mean;
6. at least 31/32 treatment cases beat physical zero, wrong source, and seeded untrained on the frozen joint predicate;
7. at most 3/32 treatment cases have mapped-NLL degradation greater than `0.10`.

Report mean mapped-native KL and mean mapped-NLL delta at most `0.02` separately as unchanged descriptive absolute references. No aggregate overrides a bucket, parity, source-control, provenance, physical, resource, or cleanup failure. Stop after this one contrast regardless of result. A pass supports only this exact capacity intervention on this frozen cohort. It does not establish a capacity mechanism, rank or layer optimality, general model quality, route qualification, promotion, or a latency benefit.

## Sequential authorization and stop conditions

Independent acceptance of this proposal permits only implementation and review of the CPU-only availability auditor. Independent acceptance of a sufficient audit permits the metadata selector. Independent acceptance of the frozen DEV64 permits adapter implementation and CPU tests. Independent code review, immutable payload review, CPU preflight, fresh admission, and readiness then permit only the four disposable probes. Independently accepted feasibility permits paired training packaging; accepted training endpoints and source capture permit the one evaluation. This proposal itself authorizes none of those actions.

Every stage fails closed. Preserve failures and do not retry implicitly. No failure permits an alternate fusion, objective, rank, width, mapping, cohort, seed, optimizer, pass count, threshold, precision, or resource cap.
