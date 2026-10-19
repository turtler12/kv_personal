KVLingo core learn path and model-abstraction seams: read-only report

Scope: `kvt/{learn,distill,mapper,modeling,arch,rope,cache,cache_adapter,basecache,capstore,suffstats,ridge,store,runconfig,calibration,registry,device,early_stop,map_fused,cli}.py`. I also read `glm5.py`, `glm5_map.py`, `mistral3.py`, `fp8_grad.py`, `glm.py`, the dispatch spots in `arm.py`, the frozen `snapshot/glm5-1018-20261019:pod_snapshots/glm1018/root/fit_glm5.ready.sh` and `kvenv-glm.sh`, the sweep JSONs and `tools/mistral1018_pod/mk_runconfigs.sh`. Nothing was edited.

---

## 1. Call graph: `kvt learn --run-config X` with method ridge_distill

**CLI**
- `cli.main` (cli.py:333). The learn branch (340–446) refuses any stage flags passed alongside `--run-config` (346–354).
- `RunConfig.from_dict` (runconfig.py:477) rebuilds the config and checks its calib_key and run_hash. `register(rc)` (runconfig.py:688) writes `rc-<hash>.json`.
- `store.check_run_config` (store.py:100) raises `StoreCollisionError` if the slot already holds a different run.
- `store.selection_path(..., calib_key=store.slot_key(...))`. `slot_key` (store.py:77) is the first GLM special case: for GLM it appends the chat family.
- `resume.slot_pending`, then `rc.stage_configs()` (runconfig.py:493), which turns `DistillStage` into `DistillConfig`.

**`learn.learn`** (learn.py:161)
- Optionally seeds every RNG (199–208), then calls `_learn_ridge_distill` (learn.py:432).
- Corpus guard at 462. `is_evalmatched` also admits `domain:` pools (evalmatched.py:235).
- `glm5_map.is_glm5_pair` (learn.py:468–475). If true, everything below is replaced by `glm5_map.learn` (glm5_map.py:914).
- `DistillConfig.resolve`. Reuse check: `store.find` plus the selection JSON's `distilled` flag (481–496).
- `select_calibration_tokens` (calibration.py:102):
  - token-count cache `tokcache.select_primary`, or `domain.eligible_records`;
  - `chat.seq_prefix_ids` adds the GLM `[gMASK]<sop>` start automatically (203–209);
  - `_prepend_bos` runs only if `spec.bos` is set (210, 227).
- `_use_moments(fit_dev)` (env `KVT_STAGE1_MOMENTS`, learn.py:56–70).
- `basecache.base_key`/`load` (basecache.py:51/79). The key covers the token sha, revisions, dtype, fit-device type, capture GPU and torch version.

**Stage 1, on a base-cache miss**
- `_base_resume` creates a `ResumeState`, then `_fit_relative_depth_stage` (learn.py:572) runs.
- Moments path:
  - `resume.load_artifact("base")`;
  - `_stage1_moments` (112) → `_train_captures` (73) → `capstore.cached_capture` ×2 (capstore.py:128). On a miss: `registry.load_model`, then `calibration.capture_content_cache` (376: forward with `logits_to_keep=1`, `to_legacy_cache`, `QwenRotaryAdapter.strip_keys`, `[::stride]`).
  - `_check_capture_pair`, then `suffstats.accumulate_kv_moments` (suffstats.py:243; K and V accumulated separately, full source Gram).
  - `layer_selection.relative_depth_scores` (313) → `distill.fit_relative_depth_base(moments=)` (distill.py:463) → `mapper._ridge_layer_maps_from_moments` (818) → `ridge.ridge_from_moments`/`_solve_spd`. The result is a per-head `TransferMapArtifact`.
  - `resume.save_artifact`, then `_base_heldout_nrmse` (650) via `select_k.load_pair` and `select_k.heldout_nrmse` (per doc, checkpointed).
- Full-tensor path (learn.py:612–648): captures plus a stride-1 capture of the selection docs, `fit_relative_depth_base`, and `_heldout_nrmse` (142, using `mapper.map_source_cache_to_target_cache`).
- `basecache.save`.

**Stage 2: `distill.distill_artifact`** (distill.py:1565)
- If `cfg.data=="traces"`, it hands off to `reason_distill.distill_traces`.
- `prepare_distill_data` (1273):
  - `load_model(prefill)`, then `disjoint_docs` (calibration.py:297) or `reasoning_corpus.distill_docs` (selfstudy);
  - `load_model(decode)` plus an optional teacher;
  - `policy_continuations` (2065; on-disk store `KVT_POLICY_STORE`; generated in-process with `reason.generate`, or through `mixed_thinking_turns`);
  - optional `split_at_context` masks.
- Setup: `init_trainable` (629), optional decoder LoRA (1647), AdamW, `PerLayerCapture` (554), `build_objective` (1466) → `DocObjective` (828), `distill_batches` (env), `prefill_heldout_teachers` (1509, via `teachercache`).
- `distill_resume_state`/`load_distill_resume` (2157/2212), then `_maybe_checkpoint(-1)` → `heldout_kls` (1542) → `DocObjective.loss` (1180) or `loss_many` (1103):
  - `_source_layers` runs a source prefill and strips RoPE;
  - `map_cache` → `map_layer` under checkpoint (994: fp32 `x@W0 + (x@A)@B`, optional `key_renorm`, `tgt_rotary.apply_keys`);
  - `prefix_cache` (776) and `recompute_layers_in_backward` (801), then the student forward;
  - teacher from the memo or a fresh forward; `full_forward_kl`.
- Training loop (1787–1838): `_cosine_lr`, `eff_batch` docs per step, backward, clip, step; every `eval_every` steps a checkpoint, `save_distill_resume` and `crash_point`. Stops early via `PatienceTracker` or when `KVT_DISTILL_STOP_FILE` exists.
- `_layer_maps` → `adapter_maps` → `reslice_layer_affine` folds A@B back into per-head maps. Metadata is assembled (1853–1911).

**Save and record**
- `save_mapper_artifact` (mapper.py:534), `store.record` (store.py:208), selection JSON (learn.py:553), then the resume state is cleared.
- Back in cli: `store.write_run_config` with provenance (GPU, git commit). Whether to write it is decided by a fragile check of mapper-file mtimes (cli.py:392–420).

**GLM path, `glm5_map.learn`** (914–1036)
- `check_config` whitelist (838), then reuse guard (duplicated).
- `select_calibration_tokens`, `basecache.base_key("glm5_base")`, and its own base-file path. It does not use `basecache.load`/`save`.
- Both models stay loaded throughout. `stage1_states` (856) carries legacy-import cruft.
- `capture_moments` (330; `glm5.prefill` chunked plus `cache_features`), then `solve_base` ×2 (with and without an index intercept), `heldout_nrmse` (276) and a pick by index NRMSE.
- Stage 2: `stage2_docs` reads `KVT_GLM5_POLICY`, then `distill` (617) runs inside `fp8_input_grads`, then `_distill` (677).
- `art.save` (its own format), `store.record`, selection JSON (duplicated).

---

## 2. Where model-specific logic lives, and how it is dispatched

**RoPE convention**
- `arch._ROPE_BY_MODEL_TYPE` (arch.py:40–50) is a table keyed on `model_type`: ernie4_5 and glm4 are interleaved; the default is half-split.
- `NATIVE_DTYPE_MATH={"glm4"}` (52). `rotary_dim` (60) uses `partial_rotary_factor`.
- `QwenRotaryAdapter` (modeling.py:93–209) is used for every family despite its name. It handles yarn `attention_scaling` (139) and partial rotary (120). `require_half_split` (177).
- Implicit dependency: GLM-5 model types (`glm_moe_dsa`, `glm4_moe_lite`) are not in the table. They work only because the half-split default happens to invert the de-interleaved write (explained only in glm5_map.py:5–9).
- `map_fused._layer_independent` checks `isinstance(rope, QwenRotaryAdapter)` (map_fused.py:202).
- `device._sibling_rope_compatible` (device.py:29) compares configs to decide whether the target's rope can stand in for the source's.

**k_norm**
- `arch.has_k_norm`/`require_k_norm` (arch.py:147–157).
- The renorm math is duplicated: `arm.renorm_keys` (arm.py:160–183) and `DocObjective.map_layer` (distill.py:1021–1026). The latter reaches into `target_model.model.layers[i].self_attn.k_norm` directly.

**Head counts and head_dim**
- The artifact stores only `source_kv_heads` and one `head_dim`. `check_same_head_dim` (arch.py:87) forbids unequal head dims, which is one reason MLA needs its own format.
- Target heads are inferred from the output width (distill.py:1019–1020).
- `MomentAccumulator` takes separate source and target KV head counts (suffstats.py:53–110).

**MLA vs GQA (GLM)**
- `glm5.GLM5_MODEL_TYPES` (glm5.py:36) and `RowCache` (57).
- `is_glm5_model` is checked at arm.py:70, arm.py:190 and reason.py:399.
- `is_glm5_pair` (registry `CUSTOM_LOADERS` value `"glm5"`) is checked at learn.py:468 and store.py:80.
- `isinstance(artifact, Glm5Map)` at arm.py:213.
- `load_mapper_artifact` sniffs the metadata key `"glm5_map"` (mapper.py:960).
- Naming inversion: `RowCache` pairs are (latent, rope key), but `glm5_map` names the rope key slot `"key"` and the latent `"value"`.

**Sliding window**
- `assert_expected_shape` refuses any non-zero `sliding_window` (modeling.py:367).
- `Ministral3Attention` passes `sliding_window` through to attention (mistral3.py:145). There is no sliding-window support anywhere.

**BOS and sequence prefixes**
- Two unrelated mechanisms:
  - GLM `[gMASK]<sop>` is added automatically from the tokenizer (calibration.py:203–209, `chat.seq_prefix_ids`).
  - Mistral `<s>` in stage 1 is a run-config knob (`BaseFit.bos`, runconfig.py:64; `CalibrationSpec.bos` calibration.py:62; `_prepend_bos` 227).
- Mistral `<s>` in stage 2 is automatic again, from the chat family's `requires_bos` (reasoning_corpus.py:167).
- The Mistral nu8 run used no BOS (archived). The nu16+BOS config exists only on the pod (`mk_runconfigs.sh` writes `/root/m18/runconfigs`).
- `arm.with_native_sink` (233) is a diagnostic.

**Multi-GPU placement**
- Four separate device-map builders:
  - `registry._offload_device_map` (CPU offload driven by `KVT_MAX_GPU_GB`, registry.py:254);
  - `mistral3.receiver_device_map` (splits by layer count, mistral3.py:215);
  - `glm5.balanced_device_map`/`device_map_for` (splits by bytes, glm5.py:307–339);
  - `glm.glm_device_map` (dead).
- Shared env: `KVT_RECEIVER_GPUS` and `KVT_RECEIVER_GPU0_SHARE` (mistral3.py:198–222).
- Which model is spread across GPUs is decided by the `model_id` prefix `"mistralai/Mistral-Medium"` (mistral3.py:411) or by `model_type=="glm_moe_dsa"` (glm5.py:431).
- `reason.MODEL_GPUS={"mistral-128B":3,"glm5.3":7}` is hardcoded (reason.py:560).
- Consumers: `DocObjective.cache_devs` (distill.py:874–879), `arm.bridge_cache` (138–141), `glm5_map.map_cache` (402–404).

**dtype and FP8**
- Mistral 128B: FP8 is dequantized to bf16 at load (`mistral3.dequantize_fp8`, 262).
- GLM-5.3: kept in FP8, with `install_fp8_row_chunking` and `check_bf16_modules` (glm5.py:342–389). Stage 2 runs inside `fp8_grad.fp8_input_grads` (glm5_map.py:620; env `KVT_FP8_BWD_DTYPE`).
- `mistral3.dequantize_fp8` duplicates `fp8_grad.dequant_fp8_block`.
- `decode.runtime_dtype` only knows bf16 and fp32.

**transformers version and tokenizers**
- GLM needs transformers ≥5.15 (`require_tf5`, separate venv `/opt/kv-venv5`).
- `mistral3.py` rebuilds `ministral3` on 4.57 because 4.57 lacks it. transformers 5.x has it natively.
- Tokenizers: both models share one pin in each pair (`mistral3.load_tokenizer`, `glm5.load_tokenizer`). `registry.load_tokenizer` special-cases only mistral3 (197), so GLM names get the Flash pin's AutoTokenizer while `load_model` attaches the GLM-5.3 pin's tokenizer.

**Prefill chunking and chat family**
- `glm5.prefill` uses `KVT_PREFILL_CHUNK`; it is GLM-only.
- `chat.py` family tables `_MODEL_TYPES` and `_MODEL_ID_PREFIXES` (226–230). `KVT_GLM5_EFFORT` feeds into the GLM store key (`glm5_map.calib_key`, 820).

**Stage-2 policy data**
- Qwen and Mistral generate turns in-process (`policy_continuations`, cached in `KVT_POLICY_STORE`).
- GLM reads an external file from `KVT_GLM5_POLICY` (glm5_map.py:1001). That file path is not in the RunConfig or run_hash; only its sha256 is recorded in metadata and the resume key.

**Summary of dispatch mechanisms in use**
- `CUSTOM_LOADERS` strings (registry.py:94);
- `model_type` tables (arch, chat, glm5);
- `model_id` prefix checks (mistral3.py:411, chat.py:230);
- `isinstance` checks (Glm5Map, RowCache, QwenRotaryAdapter);
- metadata sniffing (mapper.py:960);
- about 25 env vars.

---

## 3. What a clean ModelAdapter / CacheSpec / PairConfig needs to expose

**ModelSpec** (registry entry, data only)
- name, hf_id, revision, tokenizer pin (a shared-tokenizer reference), chat family, adapter key (`gqa` or `mla_dsa`), loader (`hf_auto`, or `hf_meta_stream` only if we stay on 4.57);
- weights policy: `bf16`, `fp8_native` or `fp8_dequant`;
- placement: `single`, or `multi(n_gpus, balance="bytes")`;
- doc prefix: `none`, `bos` or `glm_start`;
- min transformers version, expected geometry, recommended prefill chunk.
- This replaces `CUSTOM_LOADERS`, `MODEL_GPUS`, the model_id prefix checks, and `BaseFit.bos`.

**CacheSpec** (derived from the HF config by the adapter)
- Per layer, a list of slots: `name`, `width`, `rope ∈ {none, full, partial(rotary_dim)}`, `convention ∈ {half_split, interleaved}` plus `native_dtype_math` and `attention_scaling`, and `present` (GLM's index slot exists only on "full" indexer layers).
- Qwen and Mistral: `key` (n_kv·128, full half-split rope; Qwen also has k_norm metadata) and `value` (n_kv·128).
- GLM: `key` (64, rope), `latent` (512, no rope), `index` (128, partial 64-dim rope, on 21 layers only).

**ModelAdapter** (code, one per architecture; about 2–3 classes total)
- `load(spec, devices)`
- `prefill(model, ids, cache=None) -> (logits, NativeCache)` (chunked where the spec asks for it)
- `to_slots(native_cache, positions) -> {slot: [L × (B,T,w)]}`: content space, RoPE stripped
- `from_slots(slots, positions, layer_devices, dtype) -> NativeCache`: RoPE applied, placed per layer
- `frozen_prefix_cache(native_cache)`: replaces both `distill.prefix_cache` and `glm5_map.frozen_cache`
- `forward(model, ids, cache, position_ids, attention_mask)`: so left-padded batching works on every adapter
- `decoder_layers(model)`: for recompute
- `grad_context(model)`: `fp8_input_grads` or a no-op
- `generate(...)`: currently `glm5.generate` vs `reason.generate`
- optional `renorm_key(layer, k)`: k_norm
- `layer_devices`

**Universal map artifact**
- Per target layer and per target slot: `band` (source layers), `inputs` (which source slots feed it), dense `W[in,out]`, optional `bias`, optional low-rank or MLP residual, and `trainable`.
- This would replace both the per-head `LinearHeadMap` format (where x_mean is duplicated per head and distill has to reconstruct and reslice) and `Glm5Map`, under one digest and one save/load.

**PairConfig** (typed, hashed)
- source, receiver, base corpus and docs, stride, nu, λ, slot routing rules;
- default routing is "same-named slot from the band", with GLM overriding it as `index ← key+latent` with `trainable=False` and `intercept ∈ {auto-by-NRMSE, on, off}`;
- stage-2 data source (`policy: local | openrouter-file(path, sha)`);
- chat effort; receiver GPU list; stats/train device.

**Moments accumulator**
- Generalize `suffstats.MomentAccumulator` and `glm5_map.Moments` into Gram matrices per feature group. Qwen uses two groups, {key} and {value}; GLM uses one joint group {key, latent}, because the index slot reads both.
- A joint K|V Gram for Qwen 1.7B→32B would cost about 4× the fp64 memory (roughly 26 GB vs 2×6.6 GB), so per-group Grams matter.

---

## 4. Duplication between `distill.py` and `glm5_map.py` (and `mistral3.py`)

1. **Stage-2 training loop**: distill.py:1565–1917 vs glm5_map.py:677–816. Both have adapter init, AdamW, `_cosine_lr`, the same `eff_batch` doc order, `PatienceTracker`, the stop file (distill 1831 vs glm5 798), and folding A@B into W (distill 688–694 vs glm5 805–807).
2. **Teacher memo**: `DocObjective.memo_put` (974) vs a closure (glm5_map 700–714). Both default to `KVT_TEACHER_MEMO_GB`.
3. **Resume formats**: `save_/load_distill_resume` (2192/2212) vs `_save_/_load_stage2` (626/646).
4. **Frozen prefix cache**: `prefix_cache` (776) vs `frozen_cache` (445).
5. **Student/teacher KL**: `DocObjective.loss`/`loss_many` vs `doc_kl`/`doc_kl_many`/`teacher_logits`.
   - Speed issue: Qwen's `loss_many` falls back to one doc per forward whenever doc lengths or continuation lengths differ (1109–1112). That is always the case for the natural-length selfstudy recipe used by the 1017 Qwen sweeps and Mistral, so `KVT_DISTILL_BATCH` has no effect there. GLM's `doc_kl_many` left-pads and does batch.
6. **Batch env knobs**: `KVT_DISTILL_BATCH`/`KVT_DISTILL_EVAL_BATCH` vs `KVT_GLM5_TRAIN_BATCH`/`KVT_GLM5_HELDOUT_BATCH`.
7. **Stage-1 moments, solve and NRMSE**:
   - moments: `suffstats.MomentAccumulator` vs `glm5_map.Moments`;
   - uncentered solve: `distill._fit_kind_uncentered` and `mapper._ridge_layer_maps_from_moments` vs `glm5_map.solve_base`;
   - NRMSE: `learn._heldout_nrmse` and `select_k.heldout_nrmse` vs `glm5_map.heldout_nrmse`;
   - capture: `calibration.capture_content_cache` and `capstore` vs `glm5_map.capture_moments`/`cache_features`. The GLM path bypasses capstore entirely.
8. **Learn orchestration**: `learn._learn_ridge_distill` vs `glm5_map.learn` (reuse guard, basecache vs a hand-rolled path, `store.record`, selection JSON).
9. **Map apply, five implementations**: `mapper.map_source_cache_to_target_cache` (per-head, the eval default), `mapper` packed runtime (essentially dead), `map_fused` (`KVT_MAP_FUSED=1`), `DocObjective.map_layer` (training, fp32), `glm5_map.map_cache`.
10. **Policy data**: `distill.policy_continuations`/`mixed_thinking_*` vs `glm5_map.read_policy`/`stage2_docs`.
11. **mistral3.py** does not duplicate distill; it is purely a loader. Its overlap is with glm5.py and glm.py: `receiver_devices`/device maps and the FP8 dequant. It also carries a full custom model class only because of transformers 4.57.

---

## Registry inventory (registry.py:30–95)

| name | HF id @ revision | expected fields | loader |
|---|---|---|---|
| 0.6B | Qwen/Qwen3-0.6B @c1899de2… | L28 kv8 hd128 | auto |
| 1.7B | Qwen/Qwen3-1.7B @70d244cc… | L28 kv8 hd128 | auto |
| 4B | Qwen/Qwen3-4B @1cfa9a72… | L36 kv8 hd128 | auto |
| 8B | Qwen/Qwen3-8B @b968826d… | L36 kv8 hd128 | auto |
| 14B | Qwen/Qwen3-14B @40c06982… | L40 kv8 hd128 | auto |
| 32B | Qwen/Qwen3-32B @9216db57… | L64 kv8 hd128 | auto |
| ernie-0.3B | baidu/ERNIE-4.5-0.3B-PT @b565cf6c… | L18 kv2 hd128 θ5e5 | auto |
| ernie-21B | baidu/ERNIE-4.5-21B-A3B-PT @87db9548… | L28 kv4 hd128 θ5e5 | auto |
| ministral-3B | mistralai/Ministral-3-3B-Instruct-2512-BF16 @b6d637be… | L26 kv8 hd128 θ1e6 | mistral3 |
| mistral-128B | mistralai/Mistral-Medium-3.5-128B @22b2b868… | L88 kv8 hd128 θ1e6 | mistral3 (FP8 dequantized, multi-GPU) |
| glm4.7-flash | zai-org/GLM-4.7-Flash @7dd20894… | L47 kv20 (nominal) | glm5 (tf5) |
| glm5.3 | zai-org/GLM-5.3 @ba32f8c1… | L78 kv64 (nominal) | glm5 (tf5, FP8, multi-GPU) |

Also in registry.py:
- `DUAL={"8B&1.7B":("8B","1.7B")}` (fusion); the `"+lora:"` name syntax; `FINEWEB` and `WIKITEXT` dataset pins; `NEEDLE_PROTECTED_ROWS=(200k,250k)`.
- `PinnedCheckpoint` (modeling.py:31) has `expected_rope_theta`, but the Qwen entries do not set it.
- `modeling.QWEN3_0P6B`/`QWEN3_1P7B`/`qwen3_poc_pair` duplicate registry entries and are dead.

---

## Other odd things found

- **Run-defining settings outside the config hash**:
  - `KVT_GLM5_POLICY`, `KVT_SELFSTUDY_DIR`, `KVT_DOMAIN_DIR`;
  - `KVT_GLM5_EFFORT` (enters the key only through a suffix);
  - `KVT_STAGE1_MOMENTS`, `KVT_FP8_BWD_DTYPE`, `KVT_PREFILL_CHUNK` (numerics);
  - `KVT_MAP_FP32`, `KVT_MAP_FUSED` (eval numerics).
- **Train/eval numeric mismatch**: the map is applied in fp32 during training but in bf16 at eval (arm.py:114, glm5_map.py:439). This holds for every pair.
- **DistillConfig has about 60 fields**, many from experiments (cw_eps, anchor_alpha, decoder_lora_rank, split_at_context, freeze_map, adapter_skip, teacher, heldout_source/divergence, prefix_mix, pair_shuffle, per-layer losses, teacher_topk, mlp/full adapters, key_renorm, trace_*).
  - About 10 of them are not in `DistillStage`, so only `tools/*.py` can set them.
  - `distill_resume_state` has a hand-maintained list of fields to drop when at their default (2170–2173).
- **Backwards-compat cruft**: `_HASH_IF_SET` (runconfig.py:310), `_base_dict` token_cap/bos stripping, legacy ids/presets, the empty method suffix for "ridge" in store filenames, `KVT_GLM5_MOMENTS_IMPORT` plus the legacy state name (glm5_map.py:881–909), and the `QwenRotaryAdapter` name.
- **Source prefill repeated on every visit**: stage 2 re-prefills the source for every doc visit, about 4 passes per doc. `KVT_HELDOUT_SRC_CACHE_GB` defaults to 0 and only covers held-out docs. Both paths do this.
- **Storage locations**: capstore defaults to `/dev/shm`, which is not durable. Basecache, policy store and resume state sit under the mapper root, or `KVT_RESUME_ROOT` on local disk. The GLM pod put the entire `KVT_ROOT` on `/root`.
- **Dead or near-dead**: `kvt/glm.py` (nothing imports it), the glm4/ERNIE rope and chat entries, `learn_stream.py`, rwridge/heterofold/ridge k-selection (archived methods), the `rope.py` aliases, `cache_adapter.save_/load_cache_safetensors`, `PackedLinearMapperRuntime`, the `cli` legacy-preset path.
- **Unused parameters**: `standardize` is always False but threaded everywhere; `ridge_lambda` is fixed at 0.01 but threaded everywhere; `learn._tokenizer` ignores its device and dtype arguments.
- **Misleading names**: `kvt/cache.py` is the eval result cache, not a KV cache. `selected_k` means nu for ridge_distill.

---

## Open questions and ambiguities for the user

1. **Transformers version**: move everything to transformers 5.x? Ministral3 is native there, so `mistral3.py`'s custom model, weight streamer and tokenizer workaround could go, and the separate venv5 would disappear. Or keep two venvs?
2. **Methods to keep**: is ridge_distill (KVLingo) the only one? Can ridge with canonical k selection, HeteroFold/attn_calib, rwridge, the task-trace stage 2, fusion/dual-prefill, decoder LoRA, and the mlp/full adapters all be deleted?
3. **Extra pairs**: delete the ERNIE pair and the GLM-4-9B→GLM-4.7 pair (`kvt/glm.py`, interleaved and native-dtype rope)? Keep 0.6B?
4. **BOS for Mistral**: always on as a model property, or still a per-run knob? Which Mistral run is canonical, nu8 without BOS or nu16 with BOS?
5. **GLM index slot**: keep "fit both with and without intercept, pick by held-out NRMSE", or fix one? Should the index map ever be trained in stage 2?
6. **Stage-2 policy data**: unify on one stored "policy answers" artifact with an explicit (model, revision, sampling, effort) key, used by every pair, local or OpenRouter? Should the file path and sha go into the run_hash?
7. **Map format**: switch to one dense per-layer-slot format for all pairs and drop the per-head format, accepting that existing mapper files are no longer loadable? Or provide a one-off converter?
8. **Eval map precision**: fp32 (matching training) or bf16 (current)?
9. **Durable vs local storage**: which stores go on `/workspace` (mappers, base cache, moments, policy answers, capstore, eval results), and which stay local-only for speed (resume state, capstore at 50–100 GB per model)?
10. **Run hashes**: is it acceptable that old run_hash/calib_key values stop matching (registered `rc-*` configs, slot names), or must existing eval-cache rows and mappers stay addressable?
11. **Configs vs env vars**: should speed knobs (batch sizes, teacher memo, prefill chunk) move from env vars into a config, and if so should they be outside the hash?
12. **Mistral run configs**: they exist only on the pod (`/root/m18/runconfigs`). Should they be checked into `sweeps/` as canonical?