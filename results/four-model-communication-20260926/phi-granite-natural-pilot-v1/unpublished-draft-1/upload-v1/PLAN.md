# Independent Phi-to-Granite natural-transfer pilot

## Justification and scope

This pilot may run independently on idle H100 GPU 1. Its authorization comes from the broader four-model investigation and the already verified frozen Phi and Granite native runtimes. It does not inherit success from the earlier conditional plan: the Qwen-to-Phi natural-distillation pilot failed, and that failure does not validate this edge, its initializer, or its objective.

The useful question is narrower: can a freshly initialized Phi-to-Granite adapter learn source-sensitive 64-token natural-continuation transfer on new articles, relative to its own frozen ridge-initialized step-0 state? This is a development diagnostic. It cannot qualify the edge, certify quality, authorize promotion, or substitute for the full route study.

## Frozen cohort and execution

- Select 128 new WikiText TRAIN articles and 32 new WikiText DEV articles before model execution. Use 64 TRAIN and 16 DEV cases in each approximately-256 and approximately-512 prefix bucket. All 160 articles must be disjoint from every historical TRAIN, DEV, internal-validation, heldout, and diagnostic article in this repository.
- Bind Phi and Granite rendered text, prefix and continuation token IDs, 64 Granite target IDs, geometry, article identity, and a within-bucket shuffled-source derangement before capture. No case may be replaced after any model-derived value exists.
- Capture detached FP32 Phi content for all 160 prefixes under the frozen FP16 Phi source runtime. Require exact source-only traces, input-ID hashes, `[32, S_phi, 6144]` geometry, finite tensors, immutable file hashes, and strict-zero cleanup before Granite loads.
- Predeclare 16 TRAIN initialization cases: eight per length bucket and two from each within-bucket Granite-prefix-token quartile. With frozen Granite FP32/eager, obtain native Granite prefix content for those cases one at a time and retain only detached CPU FP32 tensors. Initialize a fresh `PositionAwareAdapter` with dimensions `32 x 6144 -> 40 x 2048`, rank 256, residual rank 64, ridge `0.01`, maximum 16,384 tokens, and seed `2026100103`, using `fresh_adapter_init.init_from_paired_captures`. Save the immutable ridge-initialized step-0 checkpoint and its parameter manifest.
- Train exactly one outcome-blind pass over the 128 TRAIN cases from step 0. Use the existing objective unchanged: mapped-token CE plus `KL(P_native Granite || P_mapped)` plus `0.02` normalized prefix-cache MSE. Use AdamW at `1e-5`, epsilon `1e-6`, weight decay `0.01`, `foreach=false`, and global clip norm `1.0`. Phi captures stay frozen; Granite stays frozen; only the adapter updates. Save one sole endpoint at step 128.
- After step 128 is reloaded and frozen, evaluate step 0 and step 128 on the same 32 new DEV cases. Each checkpoint uses native Granite full/cached, mapped correct Phi, physical pre-adapter zero Phi, within-bucket shuffled Phi, and a separately seeded frozen default-initialized adapter. The default mapper is a control, not the step-0 comparator.

The pilot uses new TRAIN and DEV data rather than the old conditional plan's exposed 128-case schedule. It therefore does not reinterpret the failed Qwen-to-Phi result or reuse any validation outcome.

## Prospective decision

Execution is valid only with exact cohort and schedule bindings, 128 finite update rows, positive finite mapper and input-cache gradients, exact objective arithmetic, frozen Phi and Granite manifests, immutable captures, endpoint reload equality, native full/cache parity, correct source-only and suffix-only traces, physical zero before the adapter, strict cleanup, exit zero, and terminal lifecycle closure.

In each 16-case DEV bucket, step 128 must satisfy every relative criterion:

1. improve mean mapped-minus-native NLL gap by at least `0.10` relative to ridge-initialized step 0;
2. improve mean teacher KL by at least `0.10` relative to step 0;
3. improve both metrics on at least `10/16` paired cases;
4. have strictly lower mean NLL and KL than each physical-zero, shuffled-source, and default-mapper control; and
5. beat all three controls on both metrics on at least `10/16` cases.

Retain the unchanged absolute diagnostics: endpoint mean mapped-minus-native NLL gap `<=0.02` and mean teacher KL `<=0.02` in each bucket. Report them separately and never replace them with relative gains. A relative pass authorizes only a later fresh-data confirmation; it does not qualify a route or certify quality. Any valid failure retires this DEV cohort without changing the initializer, objective, thresholds, or endpoint.

## Memory and runtime gate

The edge is feasible enough to justify a bounded preflight, but full training is not authorized until that preflight passes. Existing H100 evidence measured Granite FP32/eager at a maximum `34,135,343,104` process bytes (`31.79 GiB`). The fresh FP32 adapter has 152,965,120 parameters (`0.570 GiB`); parameters, gradients, and two Adam moments require about `2.279 GiB`. That leaves about `8.93 GiB` below the `43 GiB` own-process cap for source content, mapped/native caches, logits, autograd activations, and allocator overhead. The allocator cap remains `44 GiB` (`47,244,640,256` bytes).

Before the production run, execute one no-DEV scratch update on the predeclared longest TRAIN geometry. It must exercise the exact native teacher, mapping, cache conversion, mapped Granite forward, backward, clipping, optimizer step, and first Adam-state allocation. Require finite proofs, own-process GPU memory no greater than `43 GiB`, PyTorch allocated and reserved memory no greater than `44 GiB`, and strict zero after destroying the scratch adapter and Granite runtime. Discard the scratch adapter and rebuild the production initializer from its frozen inputs. A failed preflight is an execution blocker, not a reason to lower precision, shorten the selected case, change adapter rank, or raise the caps.

Phi capture and Granite training must remain sequential. The frozen Phi model is about `7.12 GiB` in FP16. Granite is `31.19 GiB` in FP32 weights, and observed runtime process memory is higher as stated above. No phase may keep both models resident. Compute the exact capture-disk budget from the frozen 160-case Phi token counts using `32 * tokens * 6144 * 4`, include serialization overhead and the two adapter checkpoints, and retain the established 30 GiB disk reserve. Bound the run to 128 source captures for TRAIN, 32 for DEV, 16 Granite initialization prefix teachers, 128 native training teachers, 128 mapped training forwards, and 64 cases across the two evaluation checkpoints.

## Reuse and implementation map

- `native-relative-transfer-v1/transfer_runtime.py`: instantiate `SourceRuntime` with alias `phi3`; reuse `capture_source` and its source-only trace checks.
- `native-roster-preflight-v1/roster_runtime.py`: reuse `NativeRuntime` with alias `granite`, FP16 checkpoint loading followed by FP32/eager execution, artifact verification, and parameter manifests.
- `native-relative-transfer-v1/mesh_architectures.py`: reuse Phi cache de-RoPE/content extraction and Granite content-to-cache conversion. Both aliases are already supported.
- `native-relative-transfer-v1/mesh_rendering.py`: reuse natural rendering and sparse cross-token alignment for the two tokenizer geometries.
- `phi-granite-natural-pilot-v1/fresh_adapter_init.py`: reuse the reviewed 16-pair TRAIN-only initializer, exact dimensions, ridge contract, tensor hashes, and initialization report validation.
- `natural-distillation-pilot-v1/train_core.py`: copy the pure optimizer and `train_step` mechanics, then bind edge-specific aliases, checkpoint lineage, and a 128-unique schedule in a new driver. Do not reuse its Qwen/Phi driver constants.
- `native-relative-transfer-v1/continuation_scoring.py` and `transfer_controls.py`: reuse full-vocabulary NLL/KL scoring, physical zero, token-axis-resampled shuffled source, and frozen default mapper controls.
- Reuse the established resource guard, exclusive launcher, append-only journals, checkpoint barriers, and independent comparison pattern. New edge-specific preparation, driver, protocol, lifecycle receipt, and comparator are still required.

The study remains limited to one directed edge, WikiText continuations, and 64 teacher-forced target tokens. It does not establish bidirectionality, semantic task transfer, multi-hop behavior, or any property of the other four-model routes.

## Frozen execution limits

Seed2026100103. One source phase bounded900s; initialization andscratch1200s; productionrecipient1200s; outer3600s. Sample ownprocessGPUmemoryduringthefullscratchupdateandcheckTorchpeakallocated/reserved; failclosedonmissingoroverlimittelemetry.43GiBownprocesscap,44GiBallocatorcap,50GiBadmission,64GiBhostminimum/RSSceiling,30GiBdiskreserve. ProtectH100service68068 anduseexistingpersistentlockinode30718008/dev64769withoutunlinking. Defaultcontrolhascopiednormalizationonly. Trainingordinal128only,64DEVrowsafterendpointfrozen. Modelcheckpoints/cachesaregeneratedonserver; uploadonlytaskcode/config/publictext.
