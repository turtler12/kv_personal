# Fresh map-compatible initialization before matched training

Prospective, outcome-blind implementation plan. This document authorizes no GPU run, data selection, tensor read, payload build, upload, or launch. Each stage requires independent code, metadata, resource, and physical review before execution.

## Evidence and limited hypothesis

The accepted direct-map evaluation changed both the layer route and the trained adapter state. On fresh DEV64, the direct-map endpoint had mean mapped-native KL `6.000821813941002` and `6.104845508933067` in the two prefix buckets, compared with `0.5854978337883949` and `0.7030932242050767` for the normalized-depth control, and won `0/32` paired cases in both buckets. The accepted all-layer cache diagnostic then found much larger direct-map cache error at most layers. Those results reject the completed warm-start intervention, but they do not isolate whether the route itself is unusable because the direct arm inherited an encoder, decoder, normalization, bias, and residual system trained under normalized depth.

The accepted fixed-weight normalization diagnostic provides a narrower observation. With the inherited adapter state, switching only the route raised mean case cache error from `0.8405156859888442` to `42.807928413027504` in the approximately-256 bucket and from `0.8244977047616999` to `41.98382254091609` in the approximately-512 bucket. Recomputing only direct-route input means and scales reduced those values to `1.1612119344938583` and `1.1456306413839479`, but mapped KL remained `5.338601499795914` and `5.278204634785652`, versus `0.5449265222996473` and `0.6079018749296665` for the normalized-depth arm. Thus stale input normalization explains much of the cache-scale error but not the remaining functional gap.

The next fixed question is whether **independent map-compatible initialization from a common fresh adapter state** makes normalized depth and the direct primary-monotone route comparably viable before matched training. This is a mechanism screen, not a claim that the direct route is better or that initialization is the sole cause. The two completed endpoints differ in both route and learned weights, and even a successful fresh comparison cannot establish a globally optimal correspondence.

## Bound evidence

Implementation must bind, by exact bytes and SHA-256, at least:

- independently accepted normalization diagnostic receipt `qwen-granite-input-normalization-diagnostic-v1/python310-retry-v1/diagnostic-independent-acceptance-v1.json`, SHA-256 `cc64eafa741c44b57577fc8cb32443ba417b1e8a2440cce80f9d4e5413ecbf5f`, including its accepted result, summary, raw replay, cleanup, and physical closure;
- normalization diagnostic summary `qwen-granite-input-normalization-diagnostic-v1/python310-retry-v1/summary-v1.json`, SHA-256 `d9c7681eec39ad0ca02e6b24a9faa99e572beb6494a587b47c47bc244442ae67`;
- direct-map comparison `qwen-granite-direct-map-quality-v1/evaluation-v1/comparison-v1.json`, SHA-256 `84e3097f87afee12425726c0d0d367fb4b81697bcacd0ddb626211cebd5baa4e`;
- cache-error summary `qwen-granite-cache-error-decomposition-v1/summary-v1.json`, SHA-256 `50dce2b44aaf169bd534839eaf5aeb3162fe23f846b748f5e5e791aa9b33f50e`;
- accepted adapter implementation `qwen-granite-generalization-v1/upload-v1/mesh_adapter.py`, SHA-256 `9ecff4481e3e849f7f1992339661f79386681f6d22b87dddf78e727b96182840`;
- accepted ridge-solver implementation `qwen-granite-generalization-v1/upload-v1/selected_layer_training.py`, SHA-256 `a93dc942903284e0bd0f36b02ee236f57ecaa68d7e8408d653d55f2edb2d55aa`, as solver evidence only: its built-in `primary_monotone` route is not the route evaluated by this campaign and must never be selected;
- accepted evaluated-map binding `qwen-granite-direct-map-quality-v1/training-v1/direct_map_initialization.py`, SHA-256 `895a78ff7edee430a6bb16da7736049efec536e5c9d17a6fb5b657532a1295a6`;
- accepted TRAIN data SHA-256 `9860b6072800e92749486fbeffe310ac86405844724991e60cee229eed7ea1db`, source-manifest SHA-256 `08da5e54b4064bfe08dd8ea9b2eec5a47874ec9d077b516759a60cb546bb8d9c`, and TRAIN960 schedule SHA-256 `c9c899cd0872f565dcf19badf05bf237f10f325ad7550ddb5584741501c77a32`;
- the accepted Qwen3-to-Granite model, tokenizer, rendering, scoring, geometry, precision, and runtime identities used by the completed matched studies.

Any drift or incomplete ancestry stops the study.

## Common fresh construction

Construct two adapters independently from the same reset CPU and CUDA seed, deterministic settings, architecture, dtype, and constructor order:

1. `fresh_normalized_depth`: the accepted normalized-depth 40-entry route;
2. `fresh_evaluated_direct_primary_monotone_2ff7d727`: the exact frozen 40-entry route evaluated by the direct-map, cache-error, and normalization studies.

The treatment map is exactly:

```text
[0,4,7,7,8,9,9,9,9,9,12,22,22,22,22,22,22,22,22,22,
 22,22,22,22,22,27,27,27,27,27,27,27,27,27,27,27,27,27,30,35]
```

Its canonical compact-JSON SHA-256 is `2ff7d727acc096f666afd5fcad4b956732b4eced9d6d04860ab9cc95894369b9`. The similarly named historical `primary_monotone` route beginning `[2,4,6,6,7,...]` is a different intervention and is forbidden.

Before implementation, add and independently review a narrow initializer route-binding helper. It must preserve the accepted `0.01` ridge solver, FP64 solve checks, `16,384` token budget, sampling order, and evidence fields from the accepted solver while replacing the unsafe label lookup with exact map arguments. It must accept only the exact normalized-depth tuple or the exact evaluated tuple above, recompute and verify their canonical SHA-256 values before adapter construction and again before every initialization layer, and reject the historical `[2,4,6,6,7,...]` route, the old `primary_monotone` label, an unknown label, or any changed entry. Merely overwriting `adapter.selected` is insufficient because the accepted `initialize_mapped_cuda_fp64` implementation calls its own `mapping_for(label)` internally.

Before applying the route, the two freshly constructed adapters must have byte-identical floating parameters and buffers except for identities that the constructor necessarily records. After applying the routes, `selected` is the only allowed difference. Neither arm may load the step-2,496 adapter state, the completed normalized-depth endpoint, or the completed direct-map endpoint.

Initialize each arm separately with the accepted adapter initializer and the same frozen TRAIN-only initialization captures, order, ridge `0.01`, maximum sampled-token budget `16,384`, subsampling rule, and numerical checks. Initialization may use aligned Granite TRAIN prefix content solely as a teacher for the fixed ridge fit; it must never enter mapped inference, DEV evaluation, or a persisted tensor artifact. Because the initializer fits `x_mean`, `x_scale`, `y_mean`, `y_scale`, and `decoder` while the encoder, bias, and residual branch remain at their common fresh construction, the resulting arms differ only through the predeclared route and its route-conditioned fitted state. Persist exact before/after manifests and a field-level difference proof.

An implementation prerequisite must prove that the accepted TRAIN initialization source and target captures already exist with complete stat identities and geometry. If they do not exist, stop. This proposal does not authorize recapture, replacement data, or a fallback initializer.

## Stage 1: mandatory TRAIN-only initialization screen

Run an initialization-only screen before any 960-update training. Reuse the prospectively frozen 32-case calibration and disjoint 32-case TRAIN measurement selection from the accepted normalization diagnostic, SHA-256 `eaba567368f9e483433f78741a4dedbf922afd04afc607e45620b61612dd4eed`. The selection was fixed by TRAIN order and bucket before its diagnostic execution. Its outcomes are now known, so this screen is mechanism evidence only and can never qualify a route or support a held-out quality claim.

Reconstruct both fresh initialized arms exactly as above. On the 32 measurement cases, stream one case at a time and record all 40 target-layer K/V cache errors, mapped KL and native-relative NLL, physical pre-adapter source zero, native cached/full parity, and immutable before/after adapter manifests. Do not run an optimizer or save an adapter tensor. The mapped recipient remains source-only and Granite runs suffix-only from transferred cache. Native prefix content exists only as the in-memory reference needed for parity and cache-error measurement.

The screen passes only if all of the following were frozen before execution and hold in each 16-case bucket:

1. every source-zero, source-only, cached-suffix, identity, finiteness, frozen-state, resource, and strict-zero cleanup gate passes;
2. native cached/full parity passes every case at KL at most `1e-5`, absolute NLL delta at most `1e-4`, and exact agreement on all 64 scored argmax tokens;
3. direct-route mean mapped KL is at most `2.0` times the normalized-depth mean;
4. direct-route mean native-relative NLL gap is at most `2.0` times the normalized-depth gap, treating a nonpositive denominator as an automatic failure unless both values are exactly zero;
5. direct-route mean case cache error and pooled cache SSE/SST are each at most `2.0` times the normalized-depth value.

The factor-of-two boundary is a feasibility stop, not a quality target. It asks whether fresh map-compatible initialization removes the observed roughly nine-fold functional KL gap and roughly fifty-fold fixed-weight cache-error gap. No threshold may be changed after execution. Failure of either bucket stops the entire study: no long training, retry, alternate seed, map adjustment, extra initialization data, or DEV evaluation.

## Outcome-blind DEV freeze

Before reading the Stage 1 screen result, complete a separately reviewed CPU-only exposure audit and freeze one new DEV64 cohort. The audit must include every TRAIN, DEV, calibration, diagnostic, feasibility, capture, training, and evaluation identity through audit time, including the normalization diagnostic and cache-error decomposition.

The cohort must contain 64 globally case- and article-disjoint cases: 32 in each accepted prefix bucket and eight in each bucket-by-Granite-prefix-length quartile. Freeze the accepted deterministic wrong-source derangement, render checks, order, source records, and recipient geometry. The audit and selector may inspect identity, article, tokenizer/render, bucket, quartile, and stat metadata only. They must not inspect per-case outcomes or tensor values. Insufficient strata, ambiguous identity, dependency drift, or exposure uncertainty stops the study without fallback or reuse of any earlier DEV cohort.

Freezing DEV before the TRAIN screen outcome prevents the screen from influencing held-out selection. DEV tensors and native references remain unread until both trained endpoints are independently accepted.

## Stage 2: one matched paired training run, conditional on Stage 1

Only an independently accepted Stage 1 pass permits preparation of one paired training run. Reconstruct the two initialization states deterministically; do not promote or transport a Stage 1 tensor.

Train both arms for exactly 960 updates on the same accepted TRAIN960 cases in the same frozen order. Use the accepted pure-KL objective, 64 scored tokens, source-layer-zero anchor, seed `2026100222`, and one fresh empty AdamW per arm with learning rate `1e-5`, epsilon `1e-6`, weight decay `0.01`, betas `(0.9, 0.999)`, and `foreach=False`. Reset RNG at the same lifecycle boundary before constructing each arm. Do not resume optimizer state or consume one arm's endpoint in the other arm.

The only intended treatment is the route plus its independently fitted initialization:

- `fresh_normalized_depth_endpoint_00960` starts from fresh normalized-depth initialization;
- `fresh_evaluated_direct_primary_monotone_2ff7d727_endpoint_00960` starts from initialization bound to exact map SHA-256 `2ff7d727acc096f666afd5fcad4b956732b4eced9d6d04860ab9cc95894369b9`.

No cache-MSE term, coefficient change, layer search, seed sweep, schedule sweep, early stopping, intermediate endpoint selection, adaptive budget, or outcome-conditioned retry is allowed. Save only the two final endpoints. Preserve per-update KL arithmetic, gradient, clipping, optimizer, source-only transfer, frozen source and target models, resource, and cleanup proofs.

TRAIN may compute online Granite teacher logits for pure KL, but target prefix K/V, hidden states, or oracle prefills must never enter either mapped arm or be persisted. The direct and normalized arms receive identical TRAIN identities, order, score domains, and update counts.

## Fresh paired evaluation

After both endpoints and the frozen DEV64 source capture are independently accepted, create all 64 native Granite references in memory and freeze them before scoring either candidate. Evaluate normalized depth first and direct route second on identical cases, order, source tensors, target IDs, donors, native references, and scorer.

For every candidate/case retain `native_cached`, `mapped_correct_source`, physical pre-adapter `physical_source_zero`, deterministic within-bucket `wrong_source`, and a route-matched `seeded_untrained` control built from byte-identical fresh constructor state before route application. Preserve source-only transfer, cached-suffix-only Granite execution, exact geometry, frozen identities, 64-token scoring, and strict-zero cleanup.

Use the already established relative gates in each 32-case bucket, with fresh normalized depth as baseline and fresh direct route as candidate:

1. mean `KL_normalized - KL_direct >= 0.10`;
2. direct KL is strictly lower on at least `20/32` paired cases;
3. mean direct-minus-normalized native-relative NLL delta is at most `0.05`;
4. at most `8/32` cases have NLL degradation greater than `0.10`;
5. direct strictly beats physical zero, wrong source, and its route-matched seeded control in both KL and NLL on at least `20/32` cases;
6. native parity passes `32/32` for both candidates with KL at most `1e-5`, absolute NLL delta at most `1e-4`, and `64/64` argmax matches.

Report mean mapped-native KL and mean native-relative NLL gap at most `0.02` as separate descriptive absolute references. Missing either reference prevents qualification even if relative gates pass. Preserve all failures and outliers. Do not rank layers, exclude cases, retune, or rerun.

## Resources, storage, and transport

Before either GPU stage, require a CPU-only shape/resource projection and independent review against observed accepted runtimes. Preserve the accepted GH200 UUID, lock, deterministic settings, disabled TF32, 44-GiB allocator cap, 43-GiB process-GPU cap, 64-GiB RSS ceiling, 64-GiB host-available floor, and 30-GiB disk reserve. Fixed outer and inner deadlines must be justified prospectively from accepted initialization, training, and evaluation durations and may not be extended after an outcome or timeout.

Historical TRAIN captures, manifests, models, and checkpoints are same-file-descriptor, no-follow, pre/post-stat guarded inputs only. Read tensor values only where the reviewed initialization/training/evaluation protocol requires them. Hash no historical tensor, copy no historical tensor, and transport no historical tensor. Persist metadata and scalar evidence only for Stage 1. For Stage 2, hash each of the two new final endpoints exactly once at finalization and bounded physical closure. Persist no native reference, target capture, intermediate endpoint, optimizer checkpoint, or per-case tensor.

Validate all metadata, code, identities, schedules, and stat closures before CUDA. Admit resources immediately before each sole dispatch. Reap every owned process and prove strict-zero cleanup on success and failure. Preserve unrelated GPU owners and all failed evidence.

## Claims and terminal stop

Stage 1 can show only whether fresh map-compatible initialization removes the current catastrophic TRAIN-side mismatch. It cannot establish route quality, generalization, or causality. Stage 2 can compare two fixed fresh initialization-and-training pipelines on one independently frozen DEV cohort. Because route and route-conditioned fitted state differ together, even a positive result does not identify a unique mechanism or globally optimal map.

Stop after Stage 1 if its fixed feasibility boundary fails. If it passes, run at most one matched paired training and one independently reviewed DEV comparison, then stop regardless of result. Any further objective, route, seed, initialization, data, or budget change requires a new proposal and a new unexposed DEV cohort.
