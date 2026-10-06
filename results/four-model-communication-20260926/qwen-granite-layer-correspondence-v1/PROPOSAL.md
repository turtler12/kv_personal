# Direct Qwen-to-Granite layer-correspondence diagnostic

Status: **prospective, diagnostic-only, and not ready for execution until the required independent reviews and readiness checks pass**. This document does not select a new cohort or make a quality, mechanism, routing, or production claim.

## Question and evidence boundary

Test whether a source layer chosen directly for each Granite target layer predicts held-out native Granite cache content better than the current fixed normalized-depth layer. This is a direct Qwen-to-Granite representation diagnostic. It is not an adjacent-layer mixer, an adapter training experiment, or an evaluation of continuation quality.

The trigger is the accepted cache-supervision comparison `qwen-granite-cache-supervision-v1/evaluation-v1/comparison-v1.json`, 26,784 bytes, SHA-256 `6c1cd2e5e5faac61d64ecee5a8cbdd08d661edc45f4f5b513db715501d88332b`, classification `CACHE_SUPERVISION_NOT_SUPPORTED`. Its negative result motivates examining the fixed layer-correspondence assumption; it does not identify layer correspondence as the cause.

The constituent representation audits provide limited prior support:

- Qwen-to-Phi accepted diagnostic: `layer-correspondence-audit-v1/gh200-admission-retry-v1/completion-independent-acceptance-v1.json`, 4,676 bytes, SHA-256 `73de6da638c1712d379b66441353dc440c512991ebb15a9affdbfb4894ebd15c`, verdict `PASS_EXECUTION_VALID_DIAGNOSTIC_RESULT`.
- Phi-to-Granite accepted diagnostic: `layer-correspondence-audit-v2/completion-independent-acceptance-v1.json`, 6,944 bytes, SHA-256 `3963d9bbb374266924cf77ba96d521e66565d70bac78439dc9d784aac41fceb2`, verdict `PASS_EXECUTION_VALID_REPRESENTATION_DIAGNOSTIC`.
- The scientific policy is inherited from `layer-correspondence-audit-v2/PLAN.md`, 10,728 bytes, SHA-256 `e03c3b5a94f1b491bc754fc017f485ba7cb87b7d20e4ceab6135939810296e91`, with its masked-channel numerical repair. Neither constituent edge proves a direct Qwen-to-Granite map or recipient quality.

## Frozen TRAIN-only cohort

Reuse exactly the 128 Qwen-to-Phi audit cases already frozen in `layer-correspondence-audit-v1/cases-v1.json`, 45,630,684 bytes, SHA-256 `25418e12fe9db85542dee547f19d6cdc8f5b75ce8e1797821db2af8d3c68fa6d`, edge `qwen3_to_phi3`.

Preserve every case ID, article SHA-256, order, source binding, and audit role without reselection:

- 32 fit cases;
- 32 selection cases;
- 64 outer-validation cases.

All 128 are previously exposed TRAIN articles. The outer set is held out only from this diagnostic's fit and mapping selection. It is not fresh DEV, cannot support route generalization, and must never be described as an outcomes-blind quality cohort. Do not use the current cache-supervision DEV cohort or any current DEV outcome.

Before implementation or payload review, a separately reviewed CPU-only availability check must prove only that all 128 historical source paths currently exist as regular nonsymlink files, that each current byte size equals its accepted historical binding, and that each current `(st_dev, st_ino, st_size, st_mtime_ns)` identity remains stable during the same-descriptor metadata check. It must not open tensor contents, hash tensor contents, deserialize tensors, enumerate a replacement cohort, or repair a missing source. This check detects a missing path, symlink, nonregular file, size mismatch, or identity change during the check. It does **not** prove that current content still equals the accepted historical SHA-256 and cannot detect a same-size replacement completed before the check. Every availability receipt and review must say `historical_content_reverified: false` and `current_sha256_verified: false`. Any detectable failure, duplicate binding, or cross-article contradiction stops the study with no fallback.

`qwen-phi-pre-keynorm-probe-v1/upload-v1/source-physical-completion-v1.json`, 739,726 bytes, SHA-256 `0036efde2c083b3310bb17485537723613f1829c3e10125cd9a1d369bd635417`, contains older source-stat metadata. Its schema is `qwen-phi-selected-layer-failed-run-physical-closure/v1`; it is corroborating failed-run metadata only and is not a new accepted authority for current content or identity.

## Models, precision, and geometry

- Historical source: `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554`, accepted artifact-manifest SHA-256 `52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553`. The reused source tensors were produced by the accepted original Qwen FP16-load, FP32-execution source-capture path. Verify their bound source manifest, trace, prefix IDs, geometry, shape, dtype, and model artifact identity before use.
- Live target: `ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b`, accepted artifact-manifest SHA-256 `696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a`. Load BF16 checkpoint values and execute eagerly in FP32 through the accepted Granite roster/precision helper. Require exact model manifest equality before and after and preserve implicated nonzero Q/K coefficients.
- Geometry: source 36 layers x 2048 content width; target 40 layers x 2048 content width. Align source positions to Granite target positions using the accepted sparse character-overlap plan. The fixed baseline is exactly `round(target_layer * 35 / 39)`: `[0,1,2,3,4,4,5,6,7,8,9,10,11,12,13,13,14,15,16,17,18,19,20,21,22,22,23,24,25,26,27,28,29,30,31,31,32,33,34,35]`.

## Fixed diagnostic

Port the accepted v2 masked numerical policy without changing thresholds, seeds, sample counts, or mapping rules:

1. Use 128 frozen regular positions per case for descriptive centered linear CKA and eight frozen regular positions per case for conditional kernel-ridge prediction.
2. Candidate source features are the aligned candidate source layer concatenated with the aligned Qwen source layer-zero anchor. The baseline is the normalized-depth source layer with the same anchor. Layer zero alone remains the anchor-only reference.
3. Fit centered kernel ridge on the 32 fit cases. On the 32 selection cases, freeze one independent-argmax map and one primary nondecreasing map using equal fixed key/value weight and deterministic lowest-index ties. Do not force endpoints.
4. Before reading outer-validation tensors, persist the frozen maps, selection IDs, channel mask, and exact numerical policy. Refit each frozen pair on fit plus selection, then evaluate the 64 outer cases exactly once.
5. Report per-layer and mean key/value R2, anchor R2, selected-minus-depth deltas, document-paired bootstrap intervals with 10,000 samples and seed `2026100117`, descriptive CKA, support masks, squared errors, and maximum absolute errors. Undefined FIT-constant target channels remain null and are never opportunistically dropped or reweighted.

There is no effect-size threshold, winner, promotion gate, layer sweep, seed sweep, ridge sweep, endpoint assignment, or automatic follow-on. All five certification flags remain false. A valid result may show positive, zero, or negative selected-minus-depth deltas.

## Storage and lifecycle

Persist metadata only. The prior driver wrote 128 replay sample tensors; this study must not do so. During a separately reviewed execution, each historical source tensor is opened using `O_NOFOLLOW` and one held descriptor. The loader must deserialize from that descriptor, require the bound case ID, article SHA-256, prefix IDs, source geometry, exact expected shape and FP32 dtype, require every loaded value finite, and revalidate the held descriptor's `(st_dev, st_ino, st_size, st_mtime_ns)` identity after use. These execution-time semantic checks make a mismatched payload fail closed, but they still do not retroactively verify the accepted historical file SHA-256. Historical files are never rehashed, copied, transported, or republished. Native Granite target content and aligned diagnostic samples remain ephemeral in memory and are destroyed before strict-zero cleanup.

Expected durable outputs are configuration and launch receipts, admission/runtime/resource rows, model manifests, one metadata row per case, progress, inner and outer probe metadata, frozen mappings, result, cleanup, exit, and physical metadata closure. Durable tensor files, endpoints, adapters, optimizer state, and native-reference files must all be zero.

Use the existing persistent GH200 lock and approved device identity only after a fresh readiness review. Fixed limits are 50 GiB free admission, 44 GiB allocator limit, 43 GiB own-process GPU ceiling, 64 GiB host-available floor, 64 GiB RSS ceiling, and 30 GiB disk reserve. The outer timeout is 900 seconds and the inner timeout is 780 seconds. These bounds are supported only as prospective execution limits: prior accepted Qwen-to-Phi and Phi-to-Granite audits completed in approximately 166 and 327 seconds. Any admission, memory, timeout, numerical, provenance, model-integrity, publication, or cleanup failure stops the run. No spill, retry, reduced sample count, or alternate host is automatic.

## Interpretation

A positive held-out representation delta would show that, under this fixed diagnostic and previously exposed TRAIN population, another single Qwen layer contains more linearly predictable native Granite cache information than normalized depth. It would support considering a separately prospective mapping intervention.

It cannot prove that the selected map improves continuation quality, that an adjacent mixer works, that layer correspondence caused prior quality failures, that the map is globally optimal, or that a route is qualified. A null or negative result argues against prioritizing hard single-layer remapping under this diagnostic; it does not prove all layer-mixing mechanisms ineffective.

Implementation, payload review, GPU execution, and any downstream study each require separate independent acceptance. This proposal alone authorizes none of them.

Before any payload is accepted, a CPU-only functional decoder test must execute the exact result/closure validator over a complete synthetic 36-to-40 metadata response and reject altered split roles, mappings, support masks, model bindings, resource rows, tensor counts, lifecycle identities, or certification flags. That test may not import a model, initialize CUDA, access the network, or inspect historical tensor contents.
