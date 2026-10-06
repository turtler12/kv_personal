# Qwen3 → Granite independent latent-capacity proposal

Status: **unapproved prospective proposal only**. This file does not select data, read a tensor, authorize a model forward, approve implementation, or permit GPU execution. It defines one fixed capacity intervention for later independent review. `quality_certified`, `qualification_allowed`, `route_qualified`, `promotion_allowed`, and `winner_selected` remain false for every possible result.

## Evidence and question

The accepted matched-fresh comparison (`qwen-granite-matched-fresh-coverage-v1/evaluation-v1/comparison-v1.json`, SHA-256 `257fbef608c9648cf76f48fa4b0cca6baf469dd9dd2fc2814f1d8e0d38af9623`) classified fresh coverage as `FRESH_COVERAGE_NOT_SUPPORTED`. Relative to the repeat-pass endpoint, the fresh endpoint improved mean mapped-native KL by only `0.0347285559` in the approximately-256 bucket and `0.0310061900` in the approximately-512 bucket, below the fixed `0.10` gate, while absolute mapped-native KL remained `0.6193457777` and `0.6711763116`. This is evidence of substantial remaining error and weak marginal benefit from changing the 960-case training composition. It does not identify an architectural bottleneck.

The frozen adapter implementation is `mesh_adapter.py` SHA-256 `9ecff4481e3e849f7f1992339661f79386681f6d22b87dddf78e727b96182840`; the selected-layer helper is SHA-256 `a93dc942903284e0bd0f36b02ee236f57ecaa68d7e8408d653d55f2edb2d55aa`. The accepted adapter has rank 256 and residual rank 64. Its nonlinear residual decoder consumes the same rank-256 latent as its linear decoder:

`latent = normalized_features @ encoder`

`normalized_output = latent @ decoder + bias + silu(latent @ residual_down) @ residual_up`

The residual decoder therefore adds nonlinear output capacity but no independent source-feature subspace: all of its inputs have already passed through the same rank-256 encoder. The proposed question is narrower: **does adding one independently encoded rank-64 latent branch improve wholly fresh held-out behavior relative to an otherwise matched continuation?**

This experiment is prospective without regard to the H-study outcome. That outcome is neither a prerequisite nor a rule for choosing this intervention.

## Fixed architecture intervention

Use the accepted normalized-depth `PositionAwareAdapter(36, 2048, 40, 2048, rank=256, residual_rank=64)` and accepted layer mapping unchanged. For each target layer, let `x` be the same normalized 4,096-wide source feature used by the accepted encoder. Preserve the accepted main path byte-for-byte. Add exactly two trainable tensors:

- `capacity_encoder`: shape `[40, 4096, 64]`, initialized from an isolated generator with seed `2026100309` and the same `1 / sqrt(4096)` scale convention as the accepted encoder;
- `capacity_decoder`: shape `[40, 64, 2048]`, initialized to exact positive zero.

The new branch is:

`capacity_source = x @ capacity_encoder`

`capacity_aligned = frozen_row_stochastic_alignment(capacity_source)`

`capacity_output = capacity_aligned @ capacity_decoder`

`normalized_output_new = exact_zero_residual(normalized_output_accepted, capacity_output)`

`frozen_row_stochastic_alignment` uses the accepted sparse source/target indices and weights. It adds no learned alignment or geometry parameter. It deliberately does not reuse the accepted rank-256 FiLM coefficients, whose shapes and learned coordinates are specific to the original latent. Consequently, the intervention is an independent rank-64 input branch plus its fixed alignment semantics; it is not a rank-only theorem.

At initialization, `capacity_decoder` is exactly zero, and `exact_zero_residual` must return the accepted normalized output bit-for-bit without executing a floating-point addition. Its backward rule is the derivative of `base + capacity_aligned @ capacity_decoder`. On the first backward pass, before any optimizer step, the base receives its unchanged gradient, `capacity_decoder` receives `capacity_alignedᵀ @ grad_output`, and `capacity_encoder` receives an exactly zero gradient because its output is multiplied by the zero decoder. The first optimizer step must make at least one `capacity_decoder` value nonzero. On a second backward pass after that actual update, `capacity_encoder` and `capacity_decoder` must both receive finite, nonzero gradients. Before training, CPU tests and bounded disposable GPU feasibility probes must prove:

1. exact raw-bit equality with the accepted adapter at branch initialization, including signed-zero cases;
2. finite, positive `capacity_decoder` gradient norm and exactly zero `capacity_encoder` gradient norm on the first fixed TRAIN case before the first optimizer step;
3. no source-model or recipient-model gradient;
4. no change to accepted main-path parameters or buffers before the first optimizer step;
5. a changed, nonzero `capacity_decoder` after the first optimizer step, followed by finite, nonzero gradients for both new branch tensors on the second backward pass.

No scalar gate, width sweep, branch dropout, alternate nonlinearity, extra bias, separate objective, or learned branch alignment is allowed.

## Parameter, memory, and inference cost

The accepted adapter has nine trainable tensors and `69,263,360` parameters. The branch adds:

- `40 × 4096 × 64 = 10,485,760` encoder parameters;
- `40 × 64 × 2048 = 5,242,880` decoder parameters;
- `15,728,640` parameters total.

The treatment therefore has eleven trainable tensors and `84,992,000` parameters, a `22.71%` parameter increase. In FP32, it adds exactly 60 MiB of parameter storage. Parameters, gradients, and the two AdamW moment tensors add approximately 240 MiB of persistent training memory, excluding small step scalars and transient activations. The serialized endpoint bound must increase by at least 60 MiB plus measured serialization overhead; the existing 1 GiB endpoint ceiling may be retained only after an exact prospective size calculation proves it sufficient.

For source length `S` and target length `T`, the branch adds `40 × (S × 4096 × 64 + T × 64 × 2048)` multiply-accumulates, plus sparse alignment. When `S = T`, this is `15,728,640` multiply-accumulates, approximately `31,457,280` FLOPs, per token position. The accepted encoder/decoder/residual core uses approximately `68,812,800` multiply-accumulates per equal-length token position before alignment and FiLM, so the branch adds about `22.85%` to that core arithmetic. It also adds 60 MiB of inference weights.

This proposal prioritizes a capacity test, not latency. Even if quality gates pass, the result is not a speed/quality win. Any such claim would require a later prospectively matched equivalent-quality latency experiment with wall-clock, peak-memory, and throughput measurements. No such experiment is authorized here.

## Matched training contrast

Both arms start from the same independently accepted `fresh_coverage_endpoint_02496`, whose endpoint metadata is SHA-256 `0ffda2680101e8287bb5101194a1d0b470191a7c933def13e52766c6c8db6010`. The accepted training result, physical closure, and independent acceptance must be bound exactly before either arm runs.

Run exactly two arms, each for one pass of 960 updates over the exact accepted matched-fresh TRAIN960 order with digest `c9c899cd0872f565dcf19badf05bf237f10f325ad7550ddb5584741501c77a32`:

1. `fixed_capacity_control`: the accepted nine-parameter architecture, continued from step 2,496;
2. `independent_rank64_treatment`: the same checkpoint upgraded with the function-preserving branch above.

Each arm receives a fresh empty AdamW state and exact accepted runtime seed `2026100222`, pure-KL objective, 64 scored continuation tokens, LR `1e-5`, epsilon `1e-6`, betas `(0.9, 0.999)`, weight decay `0.01`, `foreach=false`, and gradient clipping `1.0`. Reset the starting checkpoint independently before each arm. Use identical cases, order, source tensors, teacher logits, precision, rendering, alignment, and cleanup. Save one endpoint per arm at cumulative step 3,456. Do not resume optimizer state, interleave arms, sweep rank, stop early, save selectable intermediate endpoints, or adapt from either arm's values.

The historical TRAIN960 source tensors and starting checkpoint remain stat-only inputs: current same-file-descriptor identity brackets around each load, zero content rehash, zero copy, and zero transport. Only the two new endpoints receive producer hashes and one post-metadata physical-verification hash.

## New held-out cohort and evaluation

Before costly adapter implementation, data selection, or any GPU phase, run one independently reviewed CPU-only, outcome-blind DEV availability audit. It must bind the pinned corpus, tokenizers, renderers, prefix and quartile rules, and the complete current exposure union; enumerate the eligible DEV inventory without selecting cases; and prove at least eight eligible, globally article-disjoint cases in every `(prefix bucket, Granite-prefix quartile)` stratum after all recorded exclusions. The exposure union must include every recorded TRAIN, DEV, fit, calibration, diagnostic, capture, training, and evaluation identity through audit time, including the complete matched-fresh study. An insufficient stratum, incomplete exposure source, changed dependency, symlink, malformed identity, or duplicate case/article stops the proposal. There is no fallback, resized cohort, replacement corpus, merged stratum, or later audit retry justified by model outcomes.

Only after independent acceptance of that availability audit may a separately reviewed metadata-only executable freeze one new article-disjoint DEV64. Use fixed selection seed `2026100308` and the established Qwen/Granite rules: 32 cases per prefix bucket and eight cases per `(prefix bucket, Granite-prefix quartile)` stratum. Revalidate the accepted audit inventory and full exposure union immediately before and after selection. Stop without fallback if any stratum is short or current exposure changed. Do not reuse, inspect, filter, or tune on any prior DEV outcome.

After independent cohort acceptance, capture exactly 64 new Qwen source tensors. After both endpoints are independently accepted, freeze 64 shared Granite native-full references before loading either candidate. Evaluate control first and treatment second on identical cases, source tensors, target IDs, donor assignments, native references, and scorer. Every row retains the five accepted arms: `native_cached`, `mapped_correct_source`, `physical_source_zero`, `within_bucket_wrong_source`, and normalized-depth `seeded_untrained`. Preserve cached-suffix-only receiver execution, exact 64-token scoring, native parity, model invariance, and strict-zero cleanup.

## Frozen success and stop rules

Apply the accepted relative rules independently in each 32-case prefix bucket, with the matched continuation as control and the independent-rank branch as treatment:

1. mean `KL_control - KL_treatment >= 0.10`;
2. at least 20/32 strict paired KL improvements;
3. mean treatment-minus-control native-relative NLL degradation at most `0.05`;
4. at most 8/32 cases with native-relative NLL degradation above `0.10`;
5. treatment strictly beats physical-zero, wrong-source, and seeded-untrained in both KL and NLL on at least 20/32 cases;
6. native parity passes 32/32 for both candidates.

Report mean mapped-native KL and mean native-relative NLL delta at most `0.02` separately as descriptive absolute references. Report the exact branch contribution norm and changed parameter inventory, but give them no quality threshold beyond finite/nonzero execution evidence. Every bucket gate must pass for the fixed capacity intervention to be called supported. No aggregate overrides a bucket, parity, provenance, physical, resource, or cleanup failure.

Stop after this one contrast regardless of result. A failure permits no wider branch, altered rank, optimizer change, extra pass, reused DEV cohort, or gate relaxation. A pass supports only this fixed architecture-and-training intervention. It does not prove that latent rank is the causal mediator, that rank 64 is optimal, that the layer mapping is optimal, or that the resulting system is useful or faster.

## Runtime and storage bounds

Use the accepted GH200 UUID, lock, empty external-owner baseline, deterministic controls, disabled TF32, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, at least 50 GiB free GPU memory, 44 GiB allocator ceiling, 43 GiB process ceiling, 64 GiB RSS/host-availability bounds, and a 30 GiB disk reserve.

The accepted TRAIN960 metadata source is `qwen-granite-matched-fresh-coverage-v1/data-v1/cases-v1.json`, 9,169,267 bytes, SHA-256 `9860b6072800e92749486fbeffe310ac86405844724991e60cee229eed7ea1db`, independently accepted by `data-independent-acceptance-v1.json` SHA-256 `fd42635ae23611d5799395fd7bfcb2e5e26de6744165537393c2e1c64258b13f`. Define source length `S` as `render_checks.qwen3.prefix_tokens` and target length `T` as `render_checks.granite.prefix_tokens`. For each maximum, tie-break by earliest frozen TRAIN step and then lexicographic case ID. This metadata-only rule fixes two distinct probe cases:

- maximum source: `wikitext-train-176889d861c9352c1cf48e80`, frozen step 740, `S=646`, `T=696`; it is the unique source maximum;
- maximum target: `wikitext-train-b82eebb180a4fa0f2ddfd4b0`, frozen step 645, `S=629`, `T=720`; two cases tie at `T=720`, and the other tie is step 888, so step 645 wins without consulting values.

Before training authorization, run both fixed cases independently for each arm: four bounded disposable TRAIN-only GPU probes total. Each probe starts from the accepted checkpoint with a fresh optimizer, performs one forward/backward and one disposable optimizer step to materialize complete AdamW moments, then performs a second forward/backward on the same case with those moments resident and no second optimizer step. It writes metadata only: bound case ID and `S/T`, parameter and optimizer inventories, gradient finiteness/norm evidence, exact-zero and activation evidence, peak allocator/process observations, lifecycle receipts, and strict-zero cleanup. It writes no checkpoint, tensor, logits, loss vector, or reusable optimizer state. Every probe is destroyed after evidence capture. Each arm must remain within every unchanged ceiling on both extremes; aggregation by an average or by only one case is forbidden. The probes cannot alter rank, cases, training order, or any later setting.

Bound source capture at outer/inner `900/780` seconds, paired sequential training at `3600/3480`, and 128-row evaluation at `1800/1680`. The training phase has exactly 1,920 optimizer steps total, 960 per arm. If feasibility cannot fit both arms sequentially within the unchanged ceilings, stop; do not reduce cases, tokens, rank, evidence, or controls. Preserve failure metadata, process-group reap, unrelated services, and strict-zero cleanup at every boundary.

Authorization is sequential. Independent acceptance of this proposal and its exact evidence bindings permits implementation, review, and one CPU-only execution of the availability auditor only. Independent acceptance of a sufficient audit permits the DEV selector and the capacity adapter's local implementation and CPU tests. Independent adapter code review then permits construction of an immutable feasibility payload. That payload's CPU preflight, fresh admission, and independent readiness permit only the four disposable GPU probes above. Independent acceptance of feasibility and the frozen DEV cohort permits capture code/payload review; accepted data plus capture preflight/admission/readiness permit source capture. Independently accepted source capture plus training code/payload/preflight/admission/readiness permit the two training arms. Independently accepted endpoints plus evaluation code/payload/preflight/admission/readiness permit the single frozen evaluation. This proposal itself authorizes none of those actions.
