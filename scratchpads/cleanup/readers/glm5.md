# GLM-4.7-Flash → GLM-5.3 (1018) pair: how the code is built, where it differs from the generic path, and what can be unified

On branch `lily`, the GLM-5 files are byte-identical to the frozen snapshot `snapshot/glm5-1018-20261019` (`git diff --stat` is empty). The fit ran from 2026-10-18 21:44 to 10-19 11:56 UTC on lily `5fa37748`, and the evals ran on `dd434e7e`. Results recorded in SNAPSHOT.md:
- Stage-1 held-out NRMSE: key .173, latent .718, index .153.
- Stage-2 held-out KL: 1.642 at step 0, best .2132 at step 270, early stop at step 290.
- Map digest `50ee6faa7536`, 714 MB.

## 1. Cache structure (`kvt/glm5.py`)
- Both models cache the compressed MLA state for every layer:
  - `keys` = `kv_a_layernorm(latent)`, shape [B,1,T,512], no RoPE.
  - `values` = the shared rope key, shape [B,1,T,64], with interleaved RoPE applied (`glm5.py:5-11`).
  - The slot names are swapped relative to the meaning: HF stores the latent under `keys` and the rope key under `values`. The map therefore calls the latent "value" and the rope key "key" (`glm5_map.py:5-11`, `map_cache` builds `pairs.append((lat, k_rot))` at `:420`). This is confusing and worth renaming in a cleanup.
- GLM-5.3 also keeps a DSA indexer key [B,T,128] on its 21 "full" indexer layers (`DynamicIndexedLayer.indexer_keys`). "Shared" layers reuse the previous full layer's top-k and keep none.
- `RowCache(tuple)` (`glm5.py:57-75`) is a tuple of per-layer (k,v) plus `.indexer`, so legacy code reading `cache[0][0].shape[2]` still works.
- Conversion helpers: `to_dynamic` / `from_dynamic` (`:78-99`), using `lazy_initialization_indexer`.
- `sync_all()` (`:102-111`) works around an illegal-memory-access crash: `empty_cache` with expandable segments unmaps memory that peer copies may still be reading. This is generic to any multi-GPU receiver and should live in a universal helper.
- Per-token KV bytes are hard-coded in `reason.py:564-565`: `47*576*2` for Flash and `78*576*2 + 21*128*2` for GLM-5.3.

## 2. Chunked prefill (`glm5.py:118-141`)
- `prefill(model, ids, cache=None, chunk=KVT_PREFILL_CHUNK default 1024)` feeds query chunks onto a growing DynamicCache with explicit `position_ids` and `logits_to_keep=1`.
- Why it exists: the eager/SDPA DSA indexer materialises a [B,S,32,T] fp32 score tensor, 137 GB at 32k.
- Every GLM prefill goes through it: stage-1 capture, held-out NRMSE, teacher prefix, student source, eval bridge, native prefix and the question tail (`forward_on_cache`, `:151-155`).
- Pod scripts override the chunk to 2048 (bench: 55.8 vs 58.6 s/doc; 4096 runs out of memory).
- `tools/glm5_capture_bench.py` also benchmarked 2 docs per forward. `capture_moments` never uses batched docs; it does one doc at a time.
- The idea itself is universal: any model whose prefill memory is superlinear (or any 32k prefill) could use a generic `prefill_chunked(model, ids, cache)`. Only the RowCache/indexer bookkeeping is model-specific.

## 3. Loading and pipelining over GPUs 1-7
- `load_glm5` (`glm5.py:402-451`):
  - Calls `require_tf5()`. The GLM models need transformers ≥ 5.15, in the separate venv `/opt/kv-venv5`; everything else runs on 4.57.
  - Calls `assert_expected_shape`.
  - FP8 config fix-up: `indexer.weights_proj` is stored in BF16 but the config names it `indexers_proj`, so the code appends it to `modules_to_not_convert` and then checks it with `check_bf16_modules`.
  - SDPA attention.
  - Calls `install_fp8_row_chunking()` (`:342-375`). This works around a 32-bit offset overflow in the fine-grained FP8 Triton kernel at rows×N ≥ 2^31, which hits `kv_b_proj` in `expand_kv`.
- Device map:
  - `device_map_for` → `balanced_device_map(layer_bytes(cfg))` (`:285-339`) places contiguous layer blocks by byte share. GPU0 gets `KVT_RECEIVER_GPU0_SHARE`, but only when the source shares GPU0. With the source on cuda:0 and receivers on 1-7 the shares are equal (`:433-436`).
  - `receiver_devices` is imported from `kvt/mistral3.py` (`KVT_RECEIVER_GPUS`), so a generic helper lives in a model module.
- Duplication: `balanced_device_map` is copy-pasted almost verbatim in the dead `kvt/glm.py:65-92`. `mistral3.receiver_device_map` (`mistral3.py:215`) is a third variant that splits by layer count rather than bytes.
- `layer_bytes` is the MLA+DSA-specific part; the balanced placement is universal.
- The pipeline is naive: plain accelerate-style `device_map`, so at any moment only one of GPUs 1-7 is busy. There is no micro-batch pipelining, and GPU0 (source + moments + map) sits idle while the receiver runs. This is an obvious target for speeding up stage 1 and stage 2.
- `reason.py:560` `MODEL_GPUS = {"mistral-128B": 3, "glm5.3": 7}` is per-model config hard-coded in reason.py, and it goes into the result key.

## 4. Decode
**`glm5.generate` (`glm5.py:159-281`)**
- Replaces kvt.reason's StaticCache + CUDA-graph ring with continuous batching on a left-padded DynamicCache:
  - 2-D mask, per-row `position_ids`.
  - `rebuild()` (`:204-231`) re-right-aligns every live row and refills ended rows whenever any row ends.
  - Eager decode, no CUDA graph.
- It reuses `kvt.reason._pick`, `_Row` and `_uniforms` (private imports).
- Performance concerns:
  - `to_dynamic` / `from_dynamic` run every step, and DynamicCache `update` concatenates, so every decode step copies the whole cache in every layer.
  - `rebuild` copies everything again on each row end.
  - `place()` prefills jobs serially, one at a time.
- `stats["cache_len"]=0` is a dummy value.

**Absorbed MLA (`kvt/glm5_absorb.py`)**
- `install_absorbed_decode` monkeypatches `GlmMoeDsaAttention.forward` with `absorbed_forward` (`:62-109`). It is installed inside `generate` for `glm_moe_dsa` only (`glm5.py:170-173`).
- How it works:
  - Queries are projected into the latent space with W_uk.
  - Attention runs over [T,512+64].
  - The output goes through W_uv.
  - `fake_quant` reproduces FP8 dynamic activation quantisation of the latents.
  - Weights are dequantised with `fp8_grad.dequant_fp8_block` and cached on the module as `_kvt_absorb`.
- It falls back to the original forward for prefill (S>1), when there is no cache, or when the mask is not bool. `KVT_GLM5_ABSORB=0` disables it.
- It is MLA-specific, but generic to DeepSeek-style MLA.
- `tools/glm5_decode_bench.py` measures equality and throughput. No result is recorded in the repo.

## 5. Every place in `kvt/` that branches on GLM / GLM-5
| file:line | branch |
|---|---|
| `registry.py:78-90` | pins `glm4.7-flash` and `glm5.3` (only expected_layers / kv_heads, which are nominal) |
| `registry.py:94-95` | `CUSTOM_LOADERS` → "glm5" |
| `registry.py:234-237` | `load_model` → `glm5.load_glm5` |
| `registry.py:197-201` | `load_tokenizer` has a mistral3 special case but no glm5 one; GLM uses the plain AutoTokenizer of each pin (`glm5.load_tokenizer` is only used inside `load_glm5`) |
| `learn.py:468-475` | `_learn_ridge_distill` → `glm5_map.learn` if `is_glm5_pair` (the entire learn path forks) |
| `arm.py:58-63` | `_detached_legacy`: RowCache → `.detach()` |
| `arm.py:70-75` | `run_native`: `is_glm5_model` → chunked `prefill` |
| `arm.py:190-195` | `native_prefix_cache`: same |
| `arm.py:216-221` | `bridged_prefix_cache`: `isinstance(artifact, Glm5Map)` → `glm5_map.bridged_prefix_cache` |
| `decode.py:64-68` | `decode_boundary`: RowCache → `glm5.forward_on_cache` |
| `decode.py:118-122` | multi-token continuation on a RowCache → `NotImplementedError` |
| `reason.py:399-405` | `generate`: `is_glm5_model` → `glm5.generate` |
| `reason.py:560-565` | `MODEL_GPUS`, `MODEL_BYTES`, `KV_BYTES_PER_TOKEN` |
| `reason.py:847-852` | refuses `key_renorm` / `map_fused` / `native_sink` for glm5 prefill |
| `reason.py:811`, `1062` | `--native-chat` (`glm4_flash` override) |
| `evaluate_benchmark.py:255` | `_detached_legacy` keeps the indexer |
| `evaluate_benchmark.py:338-341` | generative chat rows refused on GLM-5 |
| `mapper.py:960-963` | `load_mapper_artifact`: `"glm5_map"` metadata → `Glm5Map.from_tensors` |
| `store.py:78-82` | `slot_key` = calib_key + `-glm5_high` for the GLM-5 pair |
| `basecache.py:31-32` | SCHEMES `glm5_base` / `glm5_moments` |
| `chat.py:175-228` | GLM5 formats per effort (`KVT_GLM5_EFFORT`), `GLM4_FLASH` (derived from the dead `GLM4`), `NATIVE_OVERRIDES`, model_type → family map (`glm_moe_dsa`, `glm4_moe_lite` → glm5) |
| `chat.py:346` | `[gMASK]` id 151331 → GLM4, else `glm5_format()` |
| `calibration.py:205`, `233` | `seq_prefix_ids` (`[gMASK]<sop>`); `chat_wrap` refused |
| `modeling.py:100-153` | partial-rotary path in `QwenRotaryAdapter` (used for the indexer key's partial RoPE) |
| `device.py:36` | `partial_rotary_factor` in the shape check |
| `reason_benches.py:876`, `955` | `qmsum_think` / `math500_think` variants (GLM-5.3 has no thinking-off mode) |
| `gen_qmsum_think.py`, `gen_math500_think.py` | GLM-motivated scorer plug-ins |

Environment variables specific to this pair:
- `KVT_GLM5_{POLICY, EFFORT, ABSORB, HELDOUT_BATCH, TRAIN_BATCH, MOMENTS_EVERY, MOMENTS_IMPORT}`
- `KVT_PREFILL_CHUNK`
- `KVT_FP8_BWD_DTYPE`
- `KVT_RECEIVER_GPUS` / `KVT_RECEIVER_GPU0_SHARE` (shared with Mistral)

Dead code: `kvt/glm.py` (the GLM-4-9B → GLM-4.7-355B pair) has no registry pins and is not in `CUSTOM_LOADERS`, so `TOKENIZER_NAME="glm4.7-355B"` cannot resolve. It is imported by nothing in `kvt/` (only docstrings mention it). Also dead or orphaned:
- `chat.py` `GLM4` / `GLM4_0414` and the `NATIVE_OVERRIDES["glm4"]` entry. `GLM4_FLASH` is built from `GLM4.__dict__` (`chat.py:208`), so keep that layout when deleting.
- `tests/kvt/test_arch_glm.py` (tests glm4 / glm4_moe RoPE)
- `scratchpads/1018_glm_plan.md`
- `scratchpads/glm_pod/dl_weights.sh`
- `chat.py:138` cites a nonexistent `tests/kvt/test_chat_glm.py`

## 6. `glm5_map.py` compared with the generic `learn.py` / `distill.py` path, function by function
| step | generic (Qwen / Mistral) | GLM-5 (`glm5_map.py`) | divergence |
|---|---|---|---|
| artifact | `TransferMapArtifact` of per-head `LinearHeadMap`s (x_mean / y_mean; `save_mapper_artifact`) | `Glm5Map` dataclass: `weights{"t.key","t.value","t.index"[,"t.index_bias"]}`, `source_layers`, own digest / save / load, format `glm5-mla-v1` (`:53-120`) | a second artifact type with its own serialisation and digest; `mapper.py:960` dispatches on metadata |
| stage-1 capture | `_train_captures` → capture store on disk (models loaded **sequentially**) → `accumulate_kv_moments` (`learn.py:73-141`), `kvt.suffstats.MomentAccumulator` keeps K and V moments separately per head | `capture_moments` (`:330-379`): **both models resident**, one doc at a time, chunked prefill, `cache_features` (RoPE strip with `QwenRotaryAdapter`, bf16 rounding) → its own `Moments` class (`:163-221`): ONE joint G over all 47×576 source features, C against all target slots, plus `xs` / `ys` / `yy` | own moments class; no capture store, so a new stride means recapturing; joint [key\|value] G (needed for the index slot reading both) |
| moment resume | `_base_resume` + `resume.save_artifact("base")` (resumes only the finished base) | per-doc moments checkpoint every 20 docs (`save_tensors("moments")`) + crash points; `stage1_states` (`:856-911`) keys the moments **nu-free** (`base_key("glm5_moments")`), plus a legacy key and `KVT_GLM5_MOMENTS_IMPORT` hard-link / copy import | finer-grained and better than generic; carries old-format fallback code that can be deleted |
| solve | `fit_relative_depth_base(moments=…)` → `_ridge_layer_maps_from_moments` (`distill.py:463-535`) | `solve_base` (`:237-273`): same `relative_depth_scores` / `select_top_k_source_layers` / `ridge._solve_spd`, per (t, slot) index sets `x_index` / `y_index`; optional intercept via `_augmented` (`:224-234`) | same math; the slot layout and the intercept are new |
| index intercept | n/a | fits both variants and keeps the one with lower held-out index NRMSE (`learn`, `:978-989`) | model-specific selection rule |
| held-out NRMSE | `_base_heldout_nrmse` → `select_k.heldout_nrmse` (per-doc resume) | own `heldout_nrmse` (`:276-324`): re-prefills both models at stride 1 per held-out doc, hex-float per-doc resume | duplicate; the pattern is the same as the generic one |
| base cache | `basecache.load` / `save("ridge_distill_base")` | `basecache.base_key("glm5_base")`, but its own path `<pair>/_base_cache/glm5_base-<bkey>.safetensors` and `Glm5Map.save` (`:954-997`); not `basecache.save` | half-integrated |
| stage-2 data | `prepare_distill_data`; policy turns from `policy_continuations` (B samples locally or uses `KVT_POLICY_STORE` with per-row thinking flags) | `stage2_docs` (`:590-614`) reuses `reasoning_corpus.distill_docs`, then appends `<\|assistant\|><think>` + turn from `read_policy(KVT_GLM5_POLICY)` (`:560-587`), a separate JSON contract built by `tools/or_native.py policy-package` | **a second policy-answer format and path**; the user wants local or OpenRouter behind one interface |
| map apply (differentiable) | `DocObjective` / `adapter_maps` / `prefix_cache` | `map_cache` (`:383-428`): fp32 features × W (+A@B) on `train_dev`, re-RoPE with the receiver adapter, cast and place on each layer's device; index slot uses frozen W (+bias) | same idea; generalisable as "slots" |
| frozen prefix cache | `distill.prefix_cache` (`:776-800`, `_PrefixLayer`) | `frozen_cache` (`:445-458`) monkeypatches `layer.update` / `update_indexer` on a DynamicCache | duplicate, made necessary by the indexer |
| teacher | `DocObjective` memo with GPU + host budgets, `memo_ids`, top-k option | `teacher_logits` (`:473-482`) + inline memo in `_distill` (`:702-714`), host only, `KVT_TEACHER_MEMO_GB` | duplicate, simpler |
| loss / backward | `full_forward_kl`, `recompute_layers_in_backward` | reuses both (`:485-500`) | shared |
| batching | `KVT_DISTILL_BATCH` / `KVT_DISTILL_EVAL_BATCH` (`distill.py:1532-1539`) | `KVT_GLM5_TRAIN_BATCH` / `KVT_GLM5_HELDOUT_BATCH`, `doc_kl_many` + `_pad_left_cat` (`:503-557`) | duplicate env vars and code |
| optimiser loop | `distill_artifact` (`distill.py:1565-1918`) | `_distill` (`:677-816`): same `_cosine_lr`, `PatienceTracker`, Qwen doc order `((step-1)*eff_batch+j)%n`, grad clip, `KVT_DISTILL_STOP_FILE` | a ~140-line duplicate of the core loop; only the index slot is "not trained" |
| stage-2 resume | `distill_resume_state` / `save_distill_resume` / `load_distill_resume` (`distill.py:2157-2251`) | `_save_stage2` / `_load_stage2` (`:626-674`), ResumeState `glm5_stage2-<calib_key>` keyed by base digest, `repr(cfg)`, docs, conts, policy sha, GPU | duplicate format |
| config guard | n/a (reads every field) | `check_config` with `_READ` / `_REQUIRED` (`:828-853`) | needed only because the loop is a fork |
| store / record | `learn.py:536-563` | `learn` (`:1015-1036`) copies the same logic (reuse guard, `MapperRecord`, selection JSON) | duplicate |
| store key | `spec.key()` | `calib_key` = key + `-glm5_high` (`:820-825`, via `store.slot_key`) | model-specific; the chat family arguably belongs in the key for every pair |

FP8 stage 2 (`kvt/fp8_grad.py`):
- `fp8_input_grads(model)` swaps `finegrained_fp8.fp8_linear` for an autograd Function. The forward is the kernel unchanged; the backward is `grad_out @ dequant(W)` in `KVT_FP8_BWD_DTYPE` (bf16 default since `5fa37748`).
- Experts keep their grouped FP8 forward, wrapped in `_ExpertsGrad`, whose backward recomputes SwiGLU per active expert.
- A forward hook asserts that a `grad_fn` exists.
- It is generic to any transformers fine-grained-FP8 receiver. Mistral instead dequantises to bf16 at load time (`mistral3.dequantize_fp8`), a different FP8 strategy for the same problem.
- `fp8_kernel_check` is a diagnostic only.

## 7. What is truly model-specific vs what could be universal
**Model-specific (keep in a GLM5/MLA adapter):**
- the RowCache slot layout (latent, rope key, optional indexer)
- `to_dynamic` / `from_dynamic` / `frozen_cache` with `update_indexer`
- `layer_bytes` for MLA+DSA
- the FP8 config fix-up (`BF16_IN_CHECKPOINT`)
- absorbed MLA decode
- the index slot (partial RoPE, intercept, stage-1-only)
- the tf5 requirement
- the GLM5 chat formats, effort and `[gMASK]<sop>` start

**Universal (should be shared helpers):**
- chunked prefill, `sync_all`
- `balanced_device_map` and `receiver_devices` (move out of `mistral3`)
- FP8 row chunking and FP8 input grads, if a future receiver is also FP8 in HF
- left-padded continuous batching (`glm5.generate` works for any DynamicCache model)
- the moments / ridge solve over named slot index sets: `Moments.x_index` / `y_index` generalise the generic per-head layout
- the `_distill` loop, teacher memo, batching, resume, store/record

A clean design would be a `CacheSpec` per model type: per-layer slots, each with dim, RoPE convention (full / partial / none), a "trained in stage 2" flag and an input-slot set. One map artifact over slots, plus a per-model adapter providing `prefill`, `cache_to_slots`, `slots_to_cache`, `frozen_prefix_cache` and `generate`. Qwen and Mistral become slots `key` (n_heads×hd, full RoPE) and `value`.

## 8. Pod scripts (`scratchpads/glm_pod/`, 52 files; snapshot `root/` 53 + `root_dbg/` 22)
- Ad hoc, single-use, hard-coded paths and pod IP, and polling chains: `until grep FIT_DONE …`.
- Actual run path:
  1. `kvenv-glm.sh` sets local roots under `/root/kvt`.
  2. `restore.sh` is the single serial reader from `/workspace`.
  3. `fit_glm5.ready.sh` sets env: `KVT_PREFILL_CHUNK=2048`, `KVT_TEACHER_MEMO_GB=420`, `KVT_RESUME_ROOT=/root/kvt/resume`, the stop file, and the policy path.
  4. `fit_glm5_autorestart.sh` makes 6 attempts, resuming each time.
  5. `evals_after_fit.sh` runs `kvt.reason --arms --cfg rc-0d2800dd76de --examples 200 --batch 16` with retry loops.
  6. `score_after_evals.sh` scores DevEval.
  7. `overnight.sh.paused` runs `decide.py` (a pre-registered WORKS/SUCKS rule) and then the 7 extra benches or a nu16 refit.
- `plot_full.sh` calls `tools/plot_1013_p1.py --receiver-pair … --bench-sub … --drop-bench …`.
- `sync_ws.sh` is the one serialized rsync to `/workspace/lambda_OT/kvt/glm1018` every 10 minutes. It is the only durability mechanism; resume state lives on local disk.
- Venv build: `venv{,2,3,4}.sh` are four attempts at the same thing; `venv4` clones `/opt/kv-venv` to `/opt/kv-venv5` and edits shebangs.
- OpenRouter: `or_*.sh` plus `or_summary{,2}.py` and `or_limit_probe.py`.
- Inconsistencies:
  - `eval_chain.sh` (disabled) uses QuALITY `--max-new 8192`; `evals_after_fit.sh` uses 4096.
  - `fit_glm5.sh` is just `echo FIT_HELD_BY_USER_REQUEST`.
- `or_glm53_par.sh` splits the policy answers across the `z-ai/fp8` and `sail-research/fp8` endpoints (recorded per row in `row_provider`). The natives also mix endpoints: Z.AI for ZebraLogic, Sail for everything else.

## 9. `tools/or_native.py` (607 lines)
- GLM-only model table `MODELS` (`:70-74`), with a provider pinned and no fallbacks.
- Rate limiter for new accounts (fcntl lock under `/tmp`).
- `native` writes kvt.reason-format rows to `native_results_path` with an extra `api` key in settings.
- `policy` / `policy-package` write the `KVT_GLM5_POLICY` contract.
- No checkpoint pin: it records only the response `model` slug per row (e.g. `z-ai/glm-5.3-20260816` appears in the 429 notes). Nothing verifies it against the HF revision `ba32f8c1`.
- The planned HF-vs-API parity check on about 20 rows was never done. `control_then_fit.sh` ran a 50-row hosted HF control on QuALITY into `reason_hosted`; no comparison is recorded.

## 10. Stale documentation
METHODS §10.2-10.3 contradict the code and contradict §10.5(b):
- solve "fp64 `torch.linalg.solve`" vs fp32 `_solve_spd` in the code
- NRMSE "on held-out moments at stride 16, centered SST" vs a stride-1 re-prefill with uncentered Σref²
- "`random.Random(0)` shuffle" vs the Qwen doc order
- "experts eager" vs grouped kernels + `_ExpertsGrad`
- memo default "64" vs 24
- base cache filename
- the "Status: nothing has run on a GPU" note

§10.5(b)8 says there is no crash-resume or stop file, but both exist. `glm5.py` / `glm5_map.py` docstrings are accurate.

## OPEN QUESTIONS / AMBIGUITIES FOR THE USER
1. **Unified map artifact**: should Qwen / Mistral maps migrate to a slot-based format like `Glm5Map` (dict of `"t.slot"` weights, no per-head x_mean / y_mean)? Old `TransferMapArtifact` files would then be unreadable unless converted. Existing eval caches are keyed by mapper digest, so a format change changes digests unless the digest is defined on the weights only.
2. **Stage-1 capture strategy**: the generic path goes through a disk capture store (models loaded sequentially; stride reusable). GLM streams per doc with both models resident (needed for 753B; no store). Which should be universal? Streaming nu-free moments is simpler and fits all pairs, but drops the capture store that the Qwen select_k / heterofold paths may rely on.
3. **Chat family in the store key**: GLM appends `-glm5_high`; Qwen doesn't. Make it universal, which changes all existing keys?
4. **Policy answers**: unify `KVT_GLM5_POLICY` (an OpenRouter JSON contract, all thinking-on) with the Qwen `KVT_POLICY_STORE` (local, per-row thinking flags)? Which format wins, and are per-row thinking flags kept as a config field? For OpenRouter "exact same checkpoint": the API exposes only a dated slug, not the HF revision. Is recording the slug plus pinning the provider enough, or do you want a mandatory HF-vs-API parity gate?
5. **Mixed providers**: the GLM-5.3 policy rows and natives mixed Z.AI fp8 and Sail fp8 endpoints. Allowed going forward, or one endpoint per run?
6. **The index slot / intercept rule** (fit both, pick by held-out NRMSE): keep it as a GLM-specific special case, or make "optional intercept per slot" a general config knob?
7. **Two transformers versions**: the GLM-5 pair needs tf ≥ 5.15 (`/opt/kv-venv5`) and the rest is pinned to 4.57 (Mistral even re-implements ministral3 on 4.57). Should the cleanup move everything to tf5, which would remove `mistral3.py`'s re-implementation and `require_tf5` gating, or keep two venvs?
8. **FP8 handling**: Mistral dequantises FP8 to bf16 at load; GLM keeps FP8 and uses `fp8_grad`. Standardise on one (needs memory: GLM-5.3 in bf16 does not fit on 7×H200)?
9. **Dead GLM-4 pair** (`kvt/glm.py`, `chat.GLM4` / `GLM4_0414`, `test_arch_glm.py`, `1018_glm_plan.md`): delete? `GLM4_FLASH` depends on the `GLM4` layout.
10. **Legacy resume fallbacks** in `stage1_states` (the `glm5_stage1-<bkey>` legacy state and `KVT_GLM5_MOMENTS_IMPORT`): delete per "no backwards compat"? The kept ~16 GB moments on `/workspace/.../glm1018/resume` would then be unusable for a nu16 refit unless re-keyed.
11. **Decode engine**: `glm5.generate` (left-padded DynamicCache, eager, a full cache copy every step) vs the generic StaticCache + CUDA-graph ring. Should one generic continuous-batching engine serve all models (MLA would need a static MLA + indexer cache), or keep a per-model `generate`?
12. **GPU layout as config**: `MODEL_GPUS` (`reason.py:560`) is part of the result key, and the source on cuda:0 with the receiver on 1-7 is hard-wired through env vars. Should the GPU layout become an explicit per-pair config field? If so, should it stay in the result key, since it affects only numerics?
13. **`decide.py`** pre-registered thresholds (gap recovered ≥ 0.25, map beats Flash on ≥ 2/3): keep this as a generic chain step, or treat it as one-off?
14. **Eval budgets for QuALITY-think**: 4096 (`evals_after_fit`) or 8192 (`eval_chain`)? The natives were run with `--retry-oob-from 4096 --max-new 8192`, so the mapped run with 4096 may not match the native budget.