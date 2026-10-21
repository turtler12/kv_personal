# P2-patch
# P2-patch: changelog for phase-2 agents

I applied DECISIONS items 1–9 and every request in the three `ifc_*.md` files. The full suite passes: `345 passed, 80 skipped` in about 27 s. `ruff check kvt tests` is clean. The bare `pytest` entry point now works too. The three ifc files are renamed to `ifc_P1-config.done.md`, `ifc_P1-configs.done.md` and `ifc_P1-fixtures.done.md`. `SCHEMAS.md` is updated to match everything below.

## Interface changes, by file

### `kvt/config/schema.py`
- **`OpenRouterEndpoint`**
  - `reasoning` is now `Mapping[str, str | int | bool]` and is sent as typed.
  - `model` is now `str | None`. None means a scorer-only endpoint (the QMSum judge).
  - New `legacy: bool = False`, not part of the identity. No pair backend may name a legacy endpoint.
- **`BackendsConfig`** gets `legacy: Mapping[str, tuple[str, ...]] = {}`.
  - Key: `"answers"` or `"native:<model>"`. Value: at least 2 distinct endpoint names, in the order the migration's identity lists them.
  - It is recorded, never hashed. `kvt migrate` builds the `legacy-multi-provider` backend from it.
- **`SelfStudyData`** gets two required, hashed fields:
  - `answers_cap: int`
  - `answers_sampling: Mapping[str, Sampling]`, keys exactly `think` and `nothink`
  - `KLDistillConfig` enforces `cont.length <= answers_cap`.
- **`SftControl`** is reworked:
  - `traces_eval` is renamed `target_eval`.
  - `target` is now `gold | traces | eval_rows`. `eval_rows` = the receiver's generate-eval rows on the task splits, first pass and retry merged.
  - New fields: `n_train` (first n task-train items), `finished_only`, and `checkpoint_epoch` (1..epochs: the checkpoint kept after that many epochs of an `epochs`-long schedule).
  - Rules: `target_eval` is set iff target is not gold; `finished_only` is not allowed with gold.
- **`EvalSpec.scorer`** is now `str | None`. None is required for `mode` traces (never scored) and for choice (scored in run).
  - The docstring now says that a traces step's size comes from its consumer's `TraceData`, not from `n`.
  - It also says that `--plan` checks `trace_tokens` (+64 when thinking) ≤ `budget_first`.
- **`MapEntry`** gets `legacy_run_key: str | None`, which must look like `"rc-<12 hex>"`. A map with one is read-only, lives at `maps/<pair>/<legacy_run_key>/`, and is never fitted or re-keyed.
- **Pipelines:**
  - `JobConfig.evals: tuple[str, ...]` is required; empty means the pair's whole selection.
  - `PipelineConfig.allow_paid: bool` is required.
  - `PipelineConfig.screen_n: int | None` is required (not hashed).
- `RecolorConfig` docstring: it runs on MLA.

### `kvt/config/load.py`
- New `check_name()`. It refuses `"none"` and bad names for models, pairs, presets, pipelines, endpoints, evals, suites, maps, controls and plots. It replaces `_stem`.
- New `check_scorer()`. Every eval's scorer must be in `kvt.scoring.base.SCORERS` or be none.
- Map entries accept an optional `legacy_run_key` (default none).
- New `_check_backends`:
  - an OpenRouter backend must name a non-legacy endpoint whose `model` is that model (the receiver, for answers);
  - each legacy set must name known endpoints of its model, for a model that has a native backend.

### `kvt/config/keys.py`
Docstring only: `control_key`'s `data_key` is the control's `Stage2Data.inputs_key`.

### `kvt/paths.py`
- `run_writer_rel(pipeline)` is **removed**.
- New `writer_rel()` returns `"WRITER"`, and new `writer_path()` returns `<durable>/WRITER`.
- `pushable("WRITER")` is False.

### `kvt/store/writer.py` (still a stub)
- The claim file is now `<durable>/WRITER`, holding `{pipeline, pod, host, pid, heartbeat, takeover_of}`.
- `claim(pipeline, pod_id, *, takeover)` is unchanged.
- `heartbeat(pod_id)` drops the `pipeline` argument.

### `kvt/models/base.py` (docstrings only)
- `AttnProbe.q` includes every query scale applied after RoPE (Ministral3's beta factor).
- `to_slots` needs an unpadded cache.
- `load` must accept a local directory as the model id.
- `attention_mass`: head count; zero mass for the last `min_gap` keys; result does not depend on `query_block`.
- `ATTENTION_OUTPUT` is now listed only for attn_calib.

### Methods
- `kvt/methods/recolor.py`: `requires = Capability.NONE`, with a docstring saying why.
- `kvt/methods/base.py`: new field `Stage2Context.rollout: Callable[[SlotMap, Sequence[Example]], tuple[Example, ...]]`, which returns student continuations.

### `kvt/evals/base.py`
- `ArmId` gets `map_run_key` (required for mapped arms) and `control_key` (required for control arms). Both are used only to find the artifact and never enter the result key.

### Generation and training
- **`kvt/gen/answers.py`:**
  - `plan_header(..., sampling=, index_rule=)`
  - `ensure_answers(header, prompts: Sequence[PromptRow], seed_index, *, generator: Generator, tok)` (no more `speed`)
- **`kvt/gen/local.py`:** new `LocalGenerator.from_adapter(adapter, *, speed)`. It does not own the adapter.
- **`kvt/gen/base.py`:** `AnswerSetHeader` docstring only.
- **`kvt/train/loop.py`:** `train_loop(..., ckpt: Checkpoint, ckpt_name: str, ...)`.
- **`kvt/train/base.py`:** `Stage2Data.kind` adds `"targets"` (SFT gold / eval-row targets).
- **`kvt/controls/finetune.py`:** `ControlContext` adds `pair`, `layout: PhaseLayout`, `data: Stage2Data` and `teacher: TeacherMemo`.
- **`kvt/data/base.py`:** `tokens_sha` = `h16(...)` (canonical JSON).

### New file: `kvt/scoring/base.py`
- `ScorerInfo(name, module, version, legacy_version, harness, endpoint)` and `SCORERS`:
  - `letter@v1`
  - `deveval@v2-clean`
  - `bcb@v1`
  - `math500@v1`
  - `qmsum_judge@v1`, endpoint `qmsum-judge-gemini-2.5-flash`
- Helpers: `scorer_info`, `scorer_module`, `score_file_name`.
- **Agent I:** module `NAME` must equal the registry key (rename `qmsum-judge` to `qmsum_judge`), and `VERSION` should be `SCORERS[NAME].version`.

### `pyproject.toml`
`pythonpath = ["."]`. Dependencies are unchanged.

## Config changes
- **`openrouter.toml`:** judge `model = "none"` with typed reasoning; the sail endpoint has `legacy = true`.
- **`methods/kvlingo.toml`:** `answers_cap = 1024`; `answers_sampling` think 0.6/0.95/20 and nothink 0.7/0.8/20.
- **Evals:** choice evals use `scorer = "none"`. New suite `ernie3`.
- **Eval selections (DECISIONS #8):**
  - 1.7B→8B: full18 + deveval_think + bcb_think;
  - 1.7B→4B/14B/32B and the 4B-source pairs: the ladder suite;
  - Mistral: mistral13;
  - GLM: think_only;
  - ERNIE: ernie3.
- **1.7B→8B pair:**
  - 30 controls: `lora_r{3,32}_task_<8 benches>`, `ft_distill_<10 benches>`, `ft_gold_{deveval,qmsum,math500,bcb}`;
  - arm `control:*`;
  - `sup1k` override `answers_cap = 4096` (the 4B→8B pair gets the same);
  - new maps `task_math500_t1024` and `task_bcb_t1024`.
- **Mistral pair:** `legacy_sup1k` (rc-f6d4a0544319) and `legacy_sup1k_nu16` (rc-534afba18e33).
- **GLM pair:** `backends.legacy` for `answers` and `native:glm5.3`.
- **New pair `qwen3-0.6b__qwen3-1.7b`:** the smoke map plus `ridge_smoke`, `heterofold_smoke` and `rwridge_smoke`, and the controls `lora_smoke` and `sft_smoke`.
- **Pipelines:**
  - smoke: `allow_paid = false`, `screen_n = 10`, 2 evals per job, plus a 0.6B method-smoke job;
  - example: `allow_paid = true`.

## Tests
- `tests/ifc/test_base_types.py`: Recolor is allowed on MLA; attn_calib is still refused.
- `tests/config/test_config_load.py`: tests for names, the scorer registry, legacy map entries, backend rules and pipeline fields.
- `tests/config/test_config_keys.py`: `ArmId` key tests. The pinned `run_key` moves to `707f838f60e72840` because `SelfStudyData` has new fields.
- `tests/config/test_presets.py`: checks for every DECISIONS item, including that the LoRA settings copy the task presets and that trace consumers fit their budgets.

## Judgment calls to review
1. **SFT needed new fields** (`checkpoint_epoch`, `n_train`, `finished_only`, target `eval_rows`) to reproduce the old checkpoints. Several kept checkpoints are epoch 1 or 2 of a 3-epoch cosine schedule, which a 2-epoch run would not reproduce.
2. **MATH-500 / BCB distill targets use `eval_rows`** (eval `math500` / `bcb`), not traces. The old code merged their seed-0 retry. The cost is that the first pass is generated twice under different result keys.
3. **Distill details on MATH-500 / BCB:**
   - `finished_only = true` on all distill controls. The old MATH/BCB checkpoint names say "fkd", but after the retry there were 0 out-of-budget rows, so the training set is the same.
   - Eff batch is written out per control by the old "8 below 500 targets, else 16" rule. The target counts come from the 1015 report.
4. **Both LoRA ranks (r3 and r32) are configured**, although the 1013 plot stopped drawing LoRA bars on 10-16.
5. **8B answer cap:** 1.7B→8B and 4B→8B override `answers_cap = 4096` so the migrated 8B map's key names its cap-4096 answer set. A new 8B fit would therefore sample at 4096.
6. **Task maps fixed beyond the brief:** I added `task_math500_t1024` / `task_bcb_t1024`, because the plotted MATH/BCB task maps are the trace-tokens-1024 refits, not the 4096 presets.
7. **GLM is not in the smoke pipeline.** Its answer set and natives are paid OpenRouter generations, which `allow_paid = false` refuses. The GLM smokes go through `kvt smoke`.
8. **Gold targets:**
   - `sft_smoke` trains on QMSum gold with KD on, so it exercises the teacher memo.
9. **`allow_paid` also gates the QMSum judge**, not only OpenRouter generation.
10. **`ensure_answers` now takes `PromptRow`s plus a tokenizer.** An OpenRouter generator needs the message text, which token-id examples don't carry.
11. **`legacy_run_key` holds the legacy run hash** (`rc-…`), not a 16-hex key. The real key cannot be computed on this node, because it needs the Mistral tokenizer's doc set.
12. **Unresolved (for the phase 3 DAG):** there is no rule yet for which evals a task-specific arm runs on (task maps and controls).
    - Today `arms` applies to every eval in the selection, so e.g. `control:*` on the 8B pair would also screen off-task evals.
    - Old plots drew task arms only on the matching thinking group.
    - One rule that would work: same bench and same thinking flag as the arm's training data.

=========

# A-gqa
I implemented `GqaAdapter` and the FP8 streaming loader. The contract suite passes for tiny Qwen3, Ministral3 (yarn plus query scaling beta) and both ERNIE models. My tests and the whole suite pass: `471 passed, 21 skipped in 38 s`, and `ruff check kvt tests` is clean. I caused no failures. All 21 skips are expected: either the adapter lacks a capability, or a skip I don't own (the sparse GLM fixture's discrete routing; `GqaAdapter has every capability`). The optional golden was cheap: the old custom tf-4.57 class loads the tiny tf5 checkpoint, and the new native load gives fp32 logits **bitwise equal** to it. Nothing multi-GPU or CUDA-graph was run.

**Files written**
- `/home/xiaoqingsun004/kv_cache/kvt/models/gqa.py`: every adapter method, plus the decode state, the tokenizer setup and `load_text_model`.
- `/home/xiaoqingsun004/kv_cache/kvt/models/fp8_dequant.py`: dequant, key remap with skipped modules, sharded checkpoint index, tensor-by-tensor streaming that dequantizes on the destination device.
- `/home/xiaoqingsun004/kv_cache/tests/models_gqa/`: `conftest.py`, `test_fp8_dequant.py`, `test_gqa_adapter.py`.
- `/home/xiaoqingsun004/kv_cache/tests/golden/A-gqa/`:
  - `make_ministral3.py` (new venv) and `capture_old.py` (old venv, separate process);
  - two tiny checkpoints, `ministral3/` and `qwen3_tf4/` (about 300 KB each);
  - three golden files: `ministral3_old`, `qwen3_old` and `fp8_old` `.safetensors`.

**What the tests show**
- **Against the old code:** results are identical (0.0 relative error) for:
  - the Ministral3 logits;
  - `rwridge.retrieval_attention_mass`;
  - the `attn_calib` probe (q, k, v, o);
  - the o_proj inputs used by select_k;
  - `dequantize_fp8`, per-tensor and block.
  
  Test tolerances are set slightly above zero (1e-5 / 1e-3) so they don't fail on float noise.
- **fp32 exactness (≤ 1e-5) on all four tiny families:**
  - prefill, chunked prefill, slot round trip through an identity map, frozen and plain prefixes, left padding;
  - decode-state logits at every step against full forwards, including a refill mid-flight, an idle slot, and an inactive slot whose storage must stay unchanged;
  - the probe identity, including Ministral3's beta factor.
- **FP8:** a sharded checkpoint with FP8 weights (some scales in the other shard, an `activation_scale` present) loads into bf16 parameters identical to its pre-dequantized twin.
- **Refusals:** unknown `model_type`, geometry mismatch, wrong rope spec, sliding window, and `fp8_native` all raise.

**Interface change requests filed:** none.

**Judgment calls you may disagree with**
1. **The decode state is not a tf5 `StaticCache`.** tf5.20's `StaticLayer` ignores `cache_position` and always writes at a running length, so the old shared-ring-pointer trick can't be done through it. Instead each slot has its own fixed-shape buffer per layer, plus one scratch column that inactive slots write into. Tokens are written per row with `index_put`, and attention uses the old `_gqa_attention` verbatim.
   - There is no host sync in `step`, so a step can't detect a slot that overflows its capacity. The write lands in the scratch column and the result is garbage; the caller must size capacity correctly.
   - `graphable` requires a single CUDA device and tf5's `_can_compile_fullgraph`, which tf5 sets to True for ERNIE MoE. The old code decoded MoE without graphs.
   - For graph capture, agent F must pass `ids` and `active` as tensors already on the state's device.
2. **`per_layer_capture(attn_probs=True)` switches the whole model to eager attention**, not only the captured layers. This is exactly what the old `PerLayerCapture` did; the base docstring says "those layers".
3. **Probe and mass queries are recomputed** from the attention input: `q_proj`, then `q_norm` if the model has one, then RoPE, then Ministral3's query scale. This works the same for every family. The probe computes RoPE in the model dtype (old attn_calib) and the mass in fp32 (old rwridge).
4. **Two loading paths.** Checkpoints with a key remap, FP8 dequant weights or a multimodal config are streamed (the old mistral3 loader). Plain checkpoints use `from_pretrained` with the placement device map, which keeps tf5's conversion of ERNIE-MoE expert weights.
5. **Strict remap:** a checkpoint key that matches no `weight_key_remap` prefix and isn't skipped or a scale raises an error. It is never silently dropped.
6. **I changed the `fp8_dequant` stub's signature** (nobody else imports it). `stream_state_dict` now takes a `CheckpointIndex`, a `device_of` function and a `dtype`, and the dequant block is inferred from the scale's shape.
7. **Mistral tokenizer:** I load it with tf5 `AutoTokenizer` and install the old `<s> $A` post-processor, checking that the BOS id matches the config. The old code built it from `tokenizer.json` with special ids 0/1/2/11 hard-coded.
8. **Smaller choices:**
   - `ForwardOut.logits` is returned in the model dtype (bf16), not fp32.
   - An eval-mode adapter's `forward` runs under `no_grad`.
   - `from_slots` casts to the target dtype first, then applies RoPE. That matches the old training and bf16 eval paths, but not the old `KVT_MAP_FP32` diagnostic.
   - `AttnProbe` returns q, k, v and o in the model dtype and `w_o` in fp32, as before.
   - Sliding-window configs are refused.
9. **Untested on CPU:** multi-GPU loading (accelerate dispatch), the per-device index buffers in the decode state, and real-checkpoint FP8 key names. These need the pod smoke.

=========

# B-mla
B-mla is finished. The MLA adapter passes the shared contract suite for tiny GLM-4.7-Flash and GLM-5.3 in bf16, and the whole suite passes: 471 passed, 21 skipped, no failures, about 38 s. `ruff check kvt tests` is clean. I caused no failures and found none already there. Everything ran on CPU only; the real FP8 kernel paths are untested until the pod smoke.

**Files written**
- `/home/xiaoqingsun004/kv_cache/kvt/models/mla_dsa.py`: `MlaDsaAdapter` with the static decode state `MlaDecodeState`. It also has two check functions for `smoke.py` to call:
  - `fp8_selfcheck(adapter)`, which is pod-only.
  - `decode_selfcheck(adapter, ids)`, which runs on CPU or GPU.
- `/home/xiaoqingsun004/kv_cache/kvt/models/mla_absorb.py`: absorbed-MLA attention, FP8 activation fake-quant, `install_absorbed_decode`.
- `/home/xiaoqingsun004/kv_cache/kvt/models/fp8_grad.py`: `fp8_input_grads(model, bwd_dtype)`, the experts backward, `install_fp8_row_chunking`, `dequant_fp8_block`, and the pod checks `fp8_kernel_check` / `fp8_grad_check`.
- `/home/xiaoqingsun004/kv_cache/tests/models_mla/`: `mla_helpers.py`, `test_mla_adapter.py`, `test_mla_golden.py`, `test_mla_fp8.py`.
- `/home/xiaoqingsun004/kv_cache/tests/golden/B-mla/`: `capture_old.py`, plus `old_glm5.json` (440 KB) and `old_glm5.safetensors` (64 KB). These are the outputs of the old GLM code, run in a separate process under the tf 5.20 venv, because the 4.57 venv has no GLM classes.

**Tests (43 in `tests/models_mla`, plus the contract suite)**
- **Contract suite:** every applicable check passes for `glm4_moe_lite`, `glm_moe_dsa` and `glm_moe_dsa_sparse`. The skips are the ones the fixtures intend: logit comparisons on the sparse model, and the two capabilities MLA does not have.
- **Against the old code:**
  - The native cache and `to_slots` match the old `glm5.prefill` / `cache_features` **bitwise**, for the latent, rope key and indexer key on all three families.
  - The `from_slots` re-rotation matches the old `apply_keys` / `map_cache` **bitwise**.
  - Greedy decoding through the static decode state (2 slots, rows refilled as they end) matches the old `glm5.generate`:
    - Flash bf16: 4/5 jobs exact.
    - Flash fp32: 5/5.
    - DSA dense: 5/5 in both dtypes.
    - DSA sparse: 4/5 in both dtypes.
    - Each mismatch is at a near-tie of the old reference logits, which the test checks.
- **fp32 exactness, including the sparse DSA model:**
  - Chunked prefill equals one pass, including the indexer keys.
  - The decode state, with refills and `extend` tails, equals HF `generate`.
  - Absorbed decode steps equal the expanded path to within 1e-5.
- **attention_mass:** within 1e-4 of a brute-force sum of the eager attention probabilities, chunked or not.
- **FP8 on CPU,** with a stand-in for the GPU kernel:
  - the input-grad wrapper and the patch/restore of transformers' `fp8_linear`;
  - the experts backward, checked on a real tiny GLM-5.3 experts module and through the whole model;
  - row chunking;
  - absorbed decode with an FP8-like `kv_b_proj`, which exercises the fake-quant;
  - the config fix-up and the bf16-module check.
- **Mutation checks:** shifting decode positions by one, or scaling the absorbed scores by 1.05, makes the tests fail.

**Interface change request:** `scratchpads/cleanup/ifc_B-mla.md`, docstring only. The `DecodeState` docstring in `base.py` says the MLA buffers live in `engine/padded.py`; they live in `mla_dsa.py`.

**Judgment calls you may disagree with**
1. **Row layout in the decode state.** Each slot stores its tokens at column = position, with a per-row bool mask, rather than the "left-padded rows" the task text names. Left padding in a static buffer would force a rebuild whenever a row ends, which is the copying the static state exists to remove. Inactive rows write to an extra scratch column, so their slots are untouched.
2. **Absorbed decode on both models.** The old code absorbed only on GLM-5.3. I use it for GLM-4.7-Flash too, since it is the same math. It runs only for one-query steps on the decode state's own cache. Prefill, `extend` tails, stage-2 forwards and plain cache decode keep the transformers path.
3. **Prefill.** There is no extra indexer bookkeeping. The tf 5.20 indexed cache layer keeps the indexer keys itself, so the base chunked prefill is enough. The old `RowCache` existed only to carry those keys through tf4-era conversions.
4. **RoPE precision.** `to_slots` strips in fp32 and rounds to the cache dtype, and `from_slots` re-applies in fp32 and casts. This is the old GLM numerics, not the run-in-key-dtype rule in `rope.py`'s docstring.
5. **attention_mass is new code with no reference** (documented as such):
   - It uses a dense causal softmax, so it ignores the DSA top-k selection.
   - It sums all heads into one row per layer.
   - It fake-quantises latents when `kv_b_proj` is FP8.
6. **Load behaviour:**
   - Loads use SDPA attention.
   - `fp8_dequant` is refused for MLA models.
   - A mismatch between `spec.weights` and whether the checkpoint is FP8 raises.
   - `train=True` changes nothing, since weights are always frozen and forwards are always autograd-capable.
7. **Return values:**
   - `forward` returns logits in the model's dtype (bf16), not fp32; the decode state returns fp32.
   - Inactive rows of `step` get zero logits.
8. **Helper signatures.** The FP8 helpers take the backward dtype explicitly instead of reading the old `KVT_FP8_BWD_DTYPE` env var. Row chunking takes an optional `max_out` (used by tests).

=========

# C-stage1
I've written all the files I own and the tests pass: 37 of my own in about 3.5 s, and the whole suite gives 650 passed, 21 skipped, 6 xfailed in 39 s. None of the skips or xfails are in `tests/stage1`. Ruff has no complaints in my files; the two errors it still reports are in files I don't own (`kvt/train/batching.py` B009, `tests/golden/D-stage2/capture_old.py` B905).

**Files written**
- `/home/xiaoqingsun004/kv_cache/kvt/stats/moments.py`
- `/home/xiaoqingsun004/kv_cache/kvt/stats/capture.py`
- `/home/xiaoqingsun004/kv_cache/kvt/methods/ridge.py`
- `/home/xiaoqingsun004/kv_cache/kvt/methods/select_k.py`
- `/home/xiaoqingsun004/kv_cache/kvt/methods/nrmse.py`
- `/home/xiaoqingsun004/kv_cache/kvt/methods/reldepth_ridge.py`
- `/home/xiaoqingsun004/kv_cache/kvt/methods/topk_ridge.py`
- `/home/xiaoqingsun004/kv_cache/kvt/methods/recolor.py`
- `/home/xiaoqingsun004/kv_cache/kvt/methods/rwridge.py`
- `/home/xiaoqingsun004/kv_cache/tests/stage1/{stage1_helpers.py, test_stage1_golden.py, test_stage1_moments.py, test_stage1_capture.py, test_stage1_select_k.py, test_stage1_methods.py}`
- `/home/xiaoqingsun004/kv_cache/tests/golden/C-stage1/capture_old.py` and its outputs `old_stage1.safetensors` (236 KB) and `old_stage1.json`. They came from running `~/kvt_ref` in a separate process.

**What the tests show**
- **Against the old fitters** (rtol 1e-4, atol 1e-5; layer choices exact):
  - top-k ridge for k = 1 and 2, the single-source R² scores and the layer order;
  - the reldepth base, uncentered and centered;
  - Recolor;
  - rwridge's weighted per-head fit; `temper_weights` matches bit for bit;
  - the GLM uncentered solve with the index intercept switched on and off;
  - the relative-depth bands and the HeteroFold neighbourhoods.
- **Moment solves:** fp64 solves equal fp64 full-tensor fits to 1e-8. The accumulated sums equal full-tensor sums, and the chunked and unchunked passes agree.
- **Resume:** a capture crashed mid-pass and resumed is bitwise equal to an uninterrupted run. select_k resumes per (k, doc), recomputes only the unfinished pairs and makes the same decision. NRMSE resumes per doc.
- **select_k:** the tie-break order is tested directly, and an invalid (non-finite) candidate is skipped. With the same model on both sides and an identity map, select_k gives the native next-token NLL and a cosine of 1, which checks the boundary protocol end to end.
- **End to end on the fake models:** each method runs through its plug-in.
  - Recolor runs on both GQA and MLA and matches the target covariance.
  - rwridge with uniform weights equals centered top-k ridge.
  - reldepth's intercept "auto" works on the MLA index slot.

**Changes to the signatures in my own phase-1 stubs** (the frozen base types are untouched, so no ifc file was needed):
- `MomentAccumulator.add` no longer takes `weights`. Per-head weights would need a separate Gram per (target layer, head), which doesn't fit the shared group layout, so rwridge keeps its own `WeightedHeadMoments`.
- `save_moments(path, m, *, stats_key, source, receiver, docs, tgt)` replaces the `identities` argument, because the file metadata needs the doc-set config and the target-slot geometry.
- `ridge_from_moments` gains a `width=` argument, and `single_source_r2` gains `source_slot=` and `heads=`. `GroupMoments` doesn't carry the target layer count.

**Decisions you may want to reverse**
1. **Band order:** `relative_depth_band` returns layers nearest-first, ties to the lower index, rather than ascending as the stub said. This is the old order, and it is also how the old fits ordered the band's features, so the numbers line up exactly.
2. **Raw sums:** moments are stored as raw (uncentered) sums like the old GLM code, without the per-run offset the old Qwen code subtracted. Both are fp64, so the difference is within float noise, and the golden tests pass.
3. **NRMSE precision:** NRMSE rounds features to bf16 and applies the map in fp32, as the GLM code did. That is the one place NRMSE drives a decision (the index intercept). The old Qwen NRMSE applied the map in bf16, but it was only ever a diagnostic.
4. **Intercept auto:** a slot keeps its intercept only if its NRMSE is strictly lower, so a tie means no intercept. The choice is made per slot from one shared pass over the held-out docs. `center=true` combined with intercept fit or auto is refused.
5. **NRMSE always runs:** it is computed whenever there are held-out docs: for the reldepth base and for every top-k / rwridge candidate (diagnostic only). The old code did the same.
6. **Mapping time:** select_k applies maps in the cache dtype, and its timing now includes building the cache (`from_slots`) as well as the map. Timing is only the third tie-break.
7. **Layer scoring outside GQA:** only slots routed from a single source slot of equal width and head count are scored. The MLA index slot is excluded. Unequal KV head counts (e.g. ERNIE 2→4) raise an error, as before.
8. **rwridge memory:** rwridge builds its layer scores from a full unweighted accumulator over the captures. That costs about as much memory as topk_ridge's moments. Its weighted solves run in batches of target layers sized to half the free memory on the moments device.
9. **Speed knob default:** `capture_docs_per_forward = "auto"` means 1 for now.
10. **Shared checkpoint:** select_k and NRMSE save under names inside the single `ctx.ckpt` ("select_k", "nrmse-<tag>"). Their saved state checks the candidate digests and the doc-set hash, so sharing one job key is safe. Phase 3 should give `ctx.ckpt` a job key owned by the run key.
11. **Migration helper:** I added `from_layer_interleaved` to `moments.py`. It converts the legacy GLM moment layout (critic #18) into the new one and is tested against my accumulator on the same data. Agent K can call it from the migration.

=========

# D-stage2
The stage-2 port is done and the whole suite passes: `674 passed, 21 skipped, 6 xfailed` in about 44 s, with no failures from my work or before it. My 58 tests in `tests/stage2` run in about 9 s, and `ruff check kvt tests` is clean.

**Matches the old code.** I dumped golden values from `~/kvt_ref` in a separate process (old venv, transformers 4.57.3) on a tiny fp32 Qwen3 pair. The new code, running through the real `GqaAdapter`, matches them:
- per-example training losses and held-out KLs to about 1e-7 relative; step-0 gradients to about 1e-6;
- the adapter after two AdamW steps, including schedule and grad clip;
- the reverse-KL, top-K, mlp-adapter and per-layer (attn_out + hidden + attn_map) objectives, and the per-layer layer choice.

**Other tests:**
- **Batched vs one at a time:** loss and gradients agree to 1e-5. This holds on the toy GQA and MLA adapters (with the GLM-style non-trainable `index` slot), for reverse, top-K, per-layer terms and partial loss rows, and on the real tiny Qwen3 adapter. Held-out KL batched equals unbatched, and the training-path and eval-path held-out KLs agree.
- **Resume:** a paused-then-resumed run equals the uninterrupted one to 1e-6, at batch sizes 1 and 4.
- **Losses:** each term is finite and zero when student equals teacher, and matches the old formulas.
- **`fold()`:** round-trips for lowrank, mlp and full, including per-head means and trained `y_mean`, and through save/load.
- **Early stop:** picks the best check, and step 0 (the stage-1 map) can win.
- **Teacher memo:** GPU → host → disk tiers work, and held-out teachers are read back from disk after a restart.
- **Speed knobs:** explicit values are used as given, and auto sizing shrinks batches as free memory drops.

**Interface requests** are in `scratchpads/cleanup/ifc_D-stage2.md`:
1. **`Example.loss_rows`:** which continuation rows carry the loss. The old trace recipe supervises only the rows predicting the trace tokens, not the question.
2. **`Example.source_prefix`:** needed for the corpus `pair_shuffle = cross_doc` null-map control. Items 1 and 2 are worked around with one `getattr` each in `batching.py`; delete those once the fields exist.
3. **Off-by-one in the `Batch` / `Example` / `StudentOut` docstrings.** They say the loss covers "last prefix token .. cont[-2]". The old code supervises the distribution at every continuation token (the last one predicts the token after the continuation). I implemented the old positions.
4. **`Batch` layout docstring:** it should describe the layout actually needed (padded prefix as a frozen cache, padded continuation, 2-D mask).
5. **`ModelAdapter.dtype`:** add it to the ABC; all three adapters already have it.
6. **`TeacherOut` docstring:** it says logits are fp32; the memo keeps the receiver's dtype.
7. **DECISIONS #15 contradicts the old code:** it says the legacy trace recipe supervises the question too. In `~/kvt_ref`, `TraceObjective` and `TraceKL` supervise only the trace rows. Please re-check before agent G encodes it.

**Judgment calls you may disagree with:**
- **Held-out metric differs by data kind, as in the old code.** Trace data is scored through the eval path (folded map in the receiver dtype, as old `TraceKL` did). Self-study and corpus data use the fp32 training path.
- **Top-K teacher:** the held-out selection also uses the biased top-K KL, as before. Reverse KL with a top-K teacher now raises an error; the old code silently ignored the reverse setting there. The `kl` weight now applies to the top-K path too (no difference at `kl = 1`).
- **Per-layer runs:** training teachers are computed fresh (not memoised), as before. The held-out check reuses memoised logits and no longer logs a held-out per-layer term.
- **Stop signal is checked after every step, not only at held-out checks.** `pause` saves and raises `TrainingPaused`. `finalize` returns the best so far. Steps are counted as "steps done", so the stage-1 map is step 0; the old fixed-best metadata used −1.
- **Student rollouts** are sampled once and saved in the checkpoint under `rollouts`, so a resumed run trains on identical spans.
- **Trace guard:** a trace example with more supervised rows than `cont.length` raises. Until `loss_rows` exists, trace data fails loudly instead of silently supervising the question.
- **Auto speed sizing uses rough per-token byte estimates** (documented in `resolve_speed`). It never changes results, only memory use.
- **Seeding:** `MethodConfig.seed` seeds the global RNG right before the adapter init. Draws follow the old order (by target layer, then k/v or rope_k/latent).
- **Memo details:**
  - The memo stores every continuation row, keyed by tokens, in the receiver's dtype.
  - Training teachers are memoised only if the run revisits examples.
- **For phase 3:** `fit.py` must build the memo with `kvt.train.teacher.memo_for(...)`, since `Stage2Context.teacher` is supplied by the caller.

**Files written:**
- `/home/xiaoqingsun004/kv_cache/kvt/maps/trainable.py`
- `/home/xiaoqingsun004/kv_cache/kvt/train/loop.py`
- `/home/xiaoqingsun004/kv_cache/kvt/train/batching.py`
- `/home/xiaoqingsun004/kv_cache/kvt/train/teacher.py`
- `/home/xiaoqingsun004/kv_cache/kvt/train/losses.py`
- `/home/xiaoqingsun004/kv_cache/kvt/methods/kl_distill.py`
- `/home/xiaoqingsun004/kv_cache/tests/stage2/` — `conftest.py`, `test_trainable.py`, `test_losses.py`, `test_batching.py`, `test_teacher.py`, `test_loop.py`, `test_kl_distill.py`, `test_golden_parity.py`
- `/home/xiaoqingsun004/kv_cache/tests/golden/D-stage2/capture_old.py` and `old_distill.safetensors` (514 KB)
- `/home/xiaoqingsun004/kv_cache/scratchpads/cleanup/ifc_D-stage2.md`

=========

# F-gen
F-gen is done. All the generation pieces are in place: both engines, the local and OpenRouter generators, the rate limiter, answer sets and the parity report. Their 37 tests pass in about 15 s. The whole suite gives 711 passed, 21 skipped and 6 xfailed in 52 s, and none of it fails. The local engine draws exactly the same tokens as the old `kvt.reason.generate` on the tiny Qwen3 in fp32, for sampled, greedy and stop-id runs. Nothing GPU-side was run here, so the CUDA-graph path is untested.

## Files written
- `/home/xiaoqingsun004/kv_cache/kvt/engine/padded.py`: the shared continuous-batching loop, driven through `ModelAdapter.new_decode_state`.
  - Requests are split into length buckets (power-of-two classes, everything up to 1024 tokens in one). Each bucket's cache size comes from the requests in this pass. Its slot count is either `SpeedConfig.ring_slots` or "auto": as many as free memory holds, capped at 64 and at the number of requests.
  - A document prefix is built once and reused across consecutive requests with the same key. Each row samples from its own seeded stream, picked per sampling group.
  - Stop ids are kept in the output; running out of budget ends a row as `length`; the old loop rule is included.
- `/home/xiaoqingsun004/kv_cache/kvt/engine/ring.py`: subclasses the loop and adds CUDA graphs on `step` only, as the old `_step_fn` did.
- `/home/xiaoqingsun004/kv_cache/kvt/gen/local.py`: `LocalGenerator`, plus `from_adapter`, which never frees the caller's adapter.
- `/home/xiaoqingsun004/kv_cache/kvt/gen/openrouter.py`: a port of `or_native`.
  - `OpenRouterClient` holds the HTTP side (probe, retries, rate limiting), so agent I can use it for the QMSum judge. `OpenRouterGenerator` builds on it.
  - Requests pin the provider tag and quantization with `allow_fallbacks: false`. A pin the live endpoint list doesn't offer is refused before anything is paid. Legacy endpoints are refused.
  - The served dated slug is pinned and drift raises `ServedDrift`. Returned text is re-tokenised with the receiver tokenizer, and both prompt-token counts are recorded. Paid raw replies are kept per row and reused on a rerun.
- `/home/xiaoqingsun004/kv_cache/kvt/gen/ratelimit.py`: `fcntl` request spacing per endpoint, shared across processes.
- `/home/xiaoqingsun004/kv_cache/kvt/gen/answers.py`: `plan_header`, `ensure_answers` (resumes row by row), `extend_seed_index` (new rows get max + 1, never renumbered), `read_answers`, and the per-row thinking rule.
- `/home/xiaoqingsun004/kv_cache/kvt/gen/parity.py`: report only.
- Tests: `tests/gen/test_gen_engine.py`, `test_gen_openrouter.py`, `test_gen_parity.py`.
- Golden: `tests/golden/F-gen/capture_old_generate.py` and `old_generate.json` (from the old code, run in a separate process).

The tests cover greedy decoding against HF `generate` on qwen3, mistral3, ernie4_5, glm4_moe_lite and glm_moe_dsa. They also check that sampled tokens don't change with slot count or request order. Against a mocked OpenRouter (no network) they cover: no fallback, drift within a run and across a resume, per-row resume, extension, and the rate limiter across two processes.

The 4 remaining `ruff` errors are in agent H's files (`kvt/evals/benches/templates.py`, `tests/golden/H-evals/capture_old.py`), not mine.

## Interface requests (`scratchpads/cleanup/ifc_F-gen.md`)
1. **`GenRequest.stop_loops`.** Old evals stopped a row early when it looped, but answer sets kept loops, and requests can't currently say which. My engine reads the field with `getattr(..., False)` until it exists, so for now evals run looping rows to the full budget. The tokens are the same, it is just slower.
2. **A CUDA-graph hook on `GqaDecodeState` (agent A).** Today the ring engine swaps `state.model` for a stand-in that calls the compiled forward. The cache buffers also need to be marked static, or graph capture may quietly fall back to plain compiled code. Results stay exact either way.
3. **`ChatFormat.join_turn`.** I join reasoning and answer locally; this is exact for GLM, the only OpenRouter family today.
4. **The DECISIONS #23 endpoint fields** (`thinking_modes`, `reasoning_returned`, `effort`, `resolve_thinking`). Until they exist, a thinking-off request sends `{"enabled": false}` and a reply that still carries reasoning raises `ServedDrift`.
5. **Separate reasoning and answer text on `AnswerRow`.** For now both live in the raw reply under `_raw/`.
6. **Signatures I changed in my own stubs.**
   - The engine constructors no longer take `capacity`, since it is sized per pass.
   - `plan_header` gained an optional `tok=`.
   - `OpenRouterGenerator` takes optional `client`, `api_key`, `tok`, `lock_dir`, `raw_path`, `served_pin` and `sleep`.
   - `parity_report` is now `(adapter, *, local, remote, prompts, out)`.

## Judgment calls you may disagree with
1. **No prefill of the next request in parallel with decoding.** The decode states switch the shared model's attention kernel during their own forwards, so a concurrent prefill could run with the wrong kernel. Prefill and decode alternate, as in the old engine.
2. **Auto sizing constants:** at most 64 slots per bucket (the old eval cap was 32), 90% of free GPU memory minus 4 GiB plus three prefix copies, and half of available RAM on CPU. Buckets are power-of-two classes of at least 1024 tokens.
3. **A prompt and its prefix:** the prefix must be strictly shorter than the prompt, because the first token's logits come from the tokens after it. Requests without a prefix prefill the whole prompt, as before.
4. **OpenRouter request details:**
   - `provider.order` uses the probed tag (e.g. `z-ai/fp8`, as the old code did) plus a `quantizations` filter.
   - Greedy is sent as temperature 0.
   - Provider names are compared loosely (`Z.AI` matches `z-ai`).
   - Status codes 400, 401, 402, 403 and 404 fail at once; other errors retry 8 times with backoff.
5. **OpenRouter token counts:** `gen_tokens` is the provider's completion count (reasoning included, as old natives recorded it). In answer rows it is the length of the stored ids. The end token appended to a finished turn is the format's first stop token (GLM `<|user|>`).
6. **Budget-cut re-ask is now automatic for OpenRouter answer sets.** A turn the provider cut at its budget that re-tokenises shorter than the cap is asked again with 64 more tokens, up to 3 times, then cut. The old code made you re-ask by hand with `--max-tokens cap+64`. Evals keep the old behaviour of accepting length stops as returned.
7. **Answer-set text rules:** the prompt is `context + "\n\n" + instruction`, with the context alone when there is no instruction; it should move to `data/prompts.py` when agent G lands. `AnswerRow.text` is the decoded stored ids.
8. **Failed rows:** `ensure_answers` raises after the pass if any row failed, so the step fails and a rerun resumes those rows.
9. **API key:** read from `$OPENROUTER_API_KEY` or `~/.openrouter_key`. It's a secret, not a `KVT_*` setting, but it is an environment read.

=========

# H-evals
The eval port is done and every test passes. On this node the item ids, item order, document clusters, gold letters and prompt token ids match the old loaders for every bench whose data is cached here. Six benches couldn't be checked against the old code because their data isn't on this node, so their goldens still need a pod run.

**Tests**
- `tests/evals`: 65 passed in about 37 s. Most of the time is the golden checks against real data, which skip if the HF caches are missing.
- Whole suite: 836 passed, 21 skipped, 6 xfailed, 0 failed, about 2 min.
- `ruff check kvt tests` reports one error, in `tests/golden/I-score/make_scoring_golden.py:19` (agent I's file, an unsorted import block). Nothing in my files.

**What the goldens cover.** The old loaders ran in a separate process from `~/kvt_ref` and dumped 32 files (936 KB). These match:
- long QA as letter choice and as the old thinking (chat) prompts, Qwen tokenizer: quality_d50q10, contractnli_d50q10, bamboo_paperqa_16k, longhealth_test, longbench2_28k (with the Qwen3-1.7B 28k length filter);
- QuALITY letters with the Mistral tokenizer plus `<s>` prefix, with ERNIE, and the question-only variants;
- zebralogic (Qwen) and zebralogic_cot (Mistral chat), math500 with and without thinking;
- task train/val splits for zebralogic, quality, contractnli, longhealth, bamboo, longbench2 and math500.

**Not checked against old code (data not cached here):** hellaswag, piqa, arc_challenge, qmsum, deveval, bcb, and the qmsum/deveval/bcb task splits. They are listed in `tests/golden/H-evals/MISSING.json`; to cover them, rerun `capture_old.py` on the pod. On HPC their loader code is exercised only on synthetic files.

**Interface requests:** filed in `scratchpads/cleanup/ifc_H-evals.md`:
1. Where the prompt templates live (see decision 1 below).
2. A `ModelAdapter.dtype` attribute; I use `getattr` with a fallback to the embedding weights' dtype.
3. `GenRequest.stop_loops` (same as F's request); I subclass `GenRequest` locally to add it.
4. `ChatFormat.split_turn`; until it exists, thinking tokens are counted by searching for the think-close marker, as the old code did.
5. One shared `resolve_thinking`; mine is in `protocol.py`.
6. Two new data pins (`data/eval-raw` and `data/eval-hf-datasets`) that migration has to fill and restore has to fetch.
7. SCHEMAS says `gen_ids` only appear on traces rows; please amend it (see decision 3).
8. Changed signatures that phase 3 calls (decision 5).
9. The own-task rule (decision 4).

**Decisions you may want to reverse:**
1. **Prompt templates live in `configs/evals/prompts/templates.toml`, not in the eval entries** (DECISIONS #16). `EvalSpec` is frozen, so the entries can't take new fields. Each bench's resolved templates are hashed into its version (`"v1+<8 hex>"`), which is part of `result_key`, so editing a template re-keys that bench's results.
2. **Loaders only read pinned files and never download.** DevEval and BCB eval sets come from the frozen old eval files; their builders depend on the scorer harness and were not ported. All task splits come from the frozen `taskdata/<bench>-v1.json` files.
3. **Generate rows on task splits keep the generated token ids.** SFT `eval_rows` targets train on them as generated, which goes beyond what SCHEMAS says.
4. **Own-task rule:** a task map or control runs only on evals with the same bench and the same thinking flag as its training data. It is always applied, with no per-pair override. Question-only arms are skipped on short QA (no context to drop).
5. **Changed signatures:** `resolve_arms` now takes artifact references (directory key plus digest), endpoints and the eval registry. `run_eval` gains `code_commit` and `devices`. The choice and generate entry points changed shape.
6. **Choice scoring:** goes through the decode state, so short-QA natives now prefill all but the last token, then run that token. The old code did one full-prompt pass, so expect float-noise differences only.
7. **Question-only arms:** in choice format the context is replaced by the old placeholder; in chat format it is dropped, as before. Their rows keep the real document's cluster, whereas the old question-only rows clustered on the placeholder.
8. **Thinking mismatches are refused:** a thinking-on eval on a model that can't think, or thinking-off on one that always thinks, raises an error instead of quietly running the plain turn as the old ERNIE runs did.
9. **Traces readers assume local HF generation for the receiver.**
10. **QMSum length rule:** keeps the literal Qwen3 user-turn head when counting tokens, because that is how the old item set was defined.
11. **Raw OpenRouter replies for natives are not kept.** SCHEMAS has no path for them.

Files are in /home/xiaoqingsun004/kv_cache:
- kvt/evals/protocol.py
- kvt/evals/arms.py
- kvt/evals/choice.py
- kvt/evals/generate.py
- kvt/evals/traces.py
- kvt/evals/run.py
- kvt/evals/benches/ (`__init__`, core, templates, select, sources, extract, options, reasoning, generation)
- configs/evals/prompts/templates.toml
- tests/evals/ (conftest, h_evals_util, test_golden_prompts, test_protocol, test_generate, test_choice, test_arms, test_traces, test_local_engine, test_loaders_synthetic)
- tests/golden/H-evals/ (capture_old.py, 32 golden files, MISSING.json)
- scratchpads/cleanup/ifc_H-evals.md

=========

# I-score
All my tests pass, and so does the whole suite: **836 passed, 21 skipped, 6 xfailed in 83 s**. Before this round P2-patch reported 345 passed / 80 skipped; I caused no failures, and none were pre-existing. `ruff check kvt tests` is clean. ClusterBoot matches the old `reason_ci` bit for bit on fixture rows, but the phase-4 gate on real migrated rows has not run yet. Harness execution for DevEval and BCB exists only as pod smoke functions and has not been run.

**Files written**
- `kvt/scoring/`:
  - `common.py`: the scored-text rule, the text sha used as the join key, generation outcomes.
  - `score.py`: the score step, `score_result(spec, base, items=, harness=, ids=, **options)`. It only scores rows with no score yet, appends as it goes so a kill keeps finished rows, and the score-file header pins `(format, result_key, scorer, harness_lock)`.
  - The five scorers: `letter.py`, `deveval.py`, `bcb.py`, `math500.py`, `qmsum_judge.py`. QMSum is renamed to `qmsum_judge`, and every `VERSION` comes from `SCORERS`.
  - `harness/__init__.py` (env layout, lock hash, `ensure`), `harness/scripts.py` (bash builders ported from `deveval_harness.sh`, `bcb_harness.sh` and `bcb_pin_fix.sh`), `harness/smoke.py` (pod smokes).
  - `workers/bcb_worker.py` and `workers/math_verify_worker.py`, byte-identical to the old ones.
  - `scoring/base.py` is unchanged.
- `kvt/analysis/`:
  - `results.py`: exact paths with no globbing, exact shard paths, retry merge, score join on (id, pass, text_sha), pending and retry-pending counts, provenance per arm, item lists and clusters, pairing.
  - `stats.py`: ClusterBoot, paired differences, gap recovered, balanced accuracy.
  - `plot.py`: `build_table`, `render`, `plot` for `pair` and `ladder`; it writes the PNG plus a JSON of the plotted numbers.
- Tests: `tests/scoring/{test_scorers,test_score_driver}.py`, `tests/analysis/{test_analysis_stats,test_results,test_plot}.py`, and the shared helper `tests/analysis/i_score_tree.py`.
- Goldens in `tests/golden/I-score/`, made by the old code in a separate process:
  - `clusterboot.json`: matched bit for bit.
  - `scoring.json`: the old answer-extraction, letter, boxed-answer, code-body and judge-reply parsers, plus the old BCB and MATH environment hashes; all reproduced exactly.
- MATH-500 is tested through the real math_verify worker. DevEval's orchestration (including the TimeOut re-run) is tested against a fake `pass_k.py`. The QMSum judge is tested against a fake client.

**Interface requests:** filed in `scratchpads/cleanup/ifc_I-score.md`.
1. The `Scorer.score` protocol needs a `reply=` argument (the decoding model's chat format plus `score_after_think`) and a module-level `harness_lock()`. My modules already have that shape; phase 3 should call `score_result`, not the modules.
2. The harness lock is 12 hex characters, not the "sha16" SCHEMAS.md describes.
3. The scorers need data pins that should be declared: `eval-raw/deveval/…`, the BCB parquet path, `bcb-env/`, `qmsum-keyfacts/`.
4. `ChatFormat.strip_think` (DECISIONS #17) doesn't exist yet, so I use agent H's `final_part`.
5. `kvt plot` needs the fitted artifacts passed in. Without them only legacy maps resolve and everything else shows "not fitted".

**Judgment calls you may disagree with**
1. **Lock hash format.** I kept the old 12-hex env-hash formula and byte-identical workers, so a rebuilt BCB or MATH environment reproduces `31ee2bc7f098` / `9899c2d7a885`. The workers' docstrings still name the old modules because changing a byte would change the hash.
2. **Migrated DevEval scores.** Legacy DevEval scores have no lock. Because the header pins the lock, migrated DevEval score files need one computed by agent K, or new rows cannot be appended to them. A changed environment fails at score time rather than mixing rows in one file.
3. **Scored text per scorer.** DevEval and BCB treat an unclosed think block as no answer. MATH-500, QMSum and the letter parse score the whole text instead. This reproduces each old scorer exactly, but it is inconsistent across scorers.
4. **Short-QA pairing.** For `choice` evals with `split = "full"`, items are paired in sorted-id order and each item is its own cluster. This copies the old analyzer and is needed for the bitwise gate.
5. **Full-phase item set.** It is the eval's first n items; an incomplete arm shows "pending k/N". The old full plot used the intersection of the two natives' rows and let bars carry a smaller n.
6. **Screen N.** It is the smallest coverage among arms that reach `screen_n`, as in the old rule. The qonly arm counts toward it.
7. **Plot scope.** Evals, maps and controls are limited to what the pipeline's jobs list for that pair, so task maps not in any job don't appear. Pairs with no job show everything configured.
8. **qonly line.** It is drawn in every group that has a qonly arm, not only the generation groups as before.
9. **Colours and labels.** Map colour comes from the method (KVLingo green, HeteroFold orange, ridge blue), with a darker shade for a second generic map of the same method. Control colours: FT distill pink, FT gold purple, LoRA brown. Control ticks say "A + … (task)".
10. **Mixed harness locks.** These raise an error and fail the whole plot rather than marking one group.
11. **QMSum judge.**
    - The served-endpoint pin comes from the file's first judged row; any drift raises.
    - The judge request no longer sends a seed, as before, but now carries the new provider pin.
    - The key-fact file's eval hash is not re-checked, because the new items don't keep the unstripped query. I only check that every item has facts.
    - I did not port the one-time `facts` extraction command.
12. **Other ports.** DevEval always uses a per-repo temp dir under the env (the old code made this an env-var opt-in). BCB runs in chunks of 240 so a kill keeps finished chunks. `/nonexistent_path` is created at score time and in the env build, and scoring errors clearly if it can't be created.

=========

# J-pipeline
The runner, scheduler, ledger, DAG, push/restore, the WRITER claim and the three scripts are all written, and their tests pass. Nothing can actually run end to end yet, because phase 3 has not registered any step bodies in `kvt/pipeline/steps.py`. Until it does, `kvt run` refuses before claiming the WRITER.

**Tests.** `tests/pipeline` and `tests/sync`: 64 passed in about 17 s, using fake steps. The whole suite: 900 passed, 21 skipped, 6 xfailed in 102 s. `ruff check kvt tests` is clean. I caused no failures and none were pre-existing.

**Plan check on every pair** (every map and control as one pipeline):
- 1,872 steps, no errors. Only two warnings, both for the read-only Mistral legacy maps, which must already exist on durable.
- The tokenizer-sharing check is real on this node. Qwen, ERNIE and Mistral fingerprints match from the cached `tokenizer.json`; GLM shares one pinned tokenizer id.

**Things you should know before relying on it:**
- **Step keys don't hash the real output keys.** The answers key, run key and mapped result key need data or a finished fit, so they can't be known at plan time. Each step's key is instead a hash of the config fields its output depends on, and the step body works out the real paths when it runs. This keeps the plan stable when a fit finishes, and `kvt step <key>` can always find its node. It differs from SCHEMAS §2; I filed the doc change.
- **The smoke pipeline also runs every full phase.** DECISIONS #22 calls `JobConfig.stop_after_screen` optional, but the field doesn't exist in the schema. So `configs/pipelines/smoke.toml` runs the full phase too, for example 200 ZebraLogic and 500 QuALITY items per arm, not just the screen of 10. I filed a proposed schema change.
- **Pipeline arms decide what gets evaluated.** `sup1k_nu16` on GLM and the Mistral legacy maps are fitted or listed, but get no eval steps unless the pair's arms name them.
- **Nodes that write the same file are merged at the largest n.** For example, a native shared by a pair that wants 200 items and one that wants 500 becomes one 500-item step, so two processes never write the same result file.
- **I ran one read-only `git remote -v`** by mistake. The brief says never run git; nothing was changed.

**Other judgment calls you may disagree with:**
1. **Pod id** is the host name (on RunPod that is the pod id), so there is no new env var. A stale WRITER is never taken over automatically; only `--takeover` does it.
2. **The ledger records which pipeline is running**, which is how `kvt step <key>` finds it. `kvt run` refuses while another live runner owns this pod's ledger.
3. **Retries count launches.** A requeue after a runner crash uses up one attempt. A new `kvt run` gives failed, blocked and paused steps a fresh set of retries.
4. **On OOM**, only knobs set to "auto" change: recorded integer and GB values are halved, `recompute` becomes on and `moments_device` becomes `cpu`. An auto knob the step never recorded can't be halved, so step bodies must record what they resolved.
5. **`kvt stop --finalize` only affects fit and control steps.** `--pause` on any other step sends SIGTERM. A stop on `*` also stops new launches.
6. **Scheduler limits:**
   - One concurrent step per OpenRouter endpoint.
   - `io_heavy` capacity 2, taken by stats, fit and control.
   - Starvation guard: a big step waiting 15 min blocks smaller GPU steps until it fits.
   - The per-kind cost weights used for critical-path ordering are guesses.
7. **Push and restore:**
   - Push refuses to overwrite a durable file unless the durable copy is either its own last push or a prefix of the new hot file. This covers a new pod that didn't restore first.
   - Restore moves a differing hot file aside to `_hot/restore_displaced/` instead of overwriting it, and skips durable files with no sidecar.
   - Resume slots are pushed newest-only, with `SLOT.json` uploaded last.
8. **A missing `tokenizer.json`** is a plan warning, not an error. A fingerprint mismatch is an error.
9. **Scripts:**
   - `pod_setup.sh` runs `uv sync` first, then `kvt weights` and `kvt restore` in parallel. That isn't fully parallel, because `kvt weights` needs the venv.
   - It builds the scorer envs through the runner using `python -c`, since `kvt run` has no flag for it yet.
   - `env.sh` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which is what the old pods ran. It never prints or exports the OpenRouter key.

**What phase 3 needs to do** (spelled out in `scratchpads/cleanup/ifc_J-pipeline.md`):
- **Step bodies.** Register one body per step kind with `register_body`.
- **`run_step(key)`.** Use `planned_node`, `step_context` and `StepHeartbeat`, and return exit code 75 on OOM.
- **CLI.** Wire `kvt restore --pipeline` to `restore_scope`, and add a `kvt run --only <kinds>` flag.
- **SCHEMAS.md doc changes.** The step-key meaning above, plus the ledger meta keys and new hot-only paths.

**Files** (all under `/home/xiaoqingsun004/kv_cache/`):
- `kvt/pipeline/dag.py`
- `kvt/pipeline/scheduler.py`
- `kvt/pipeline/ledger.py`
- `kvt/pipeline/runner.py`
- `kvt/store/sync.py`
- `kvt/store/writer.py`
- `scripts/pod_setup.sh`
- `scripts/env.sh`
- `scripts/watch.sh`
- `tests/pipeline/` (`fake_step.py` plus five test files)
- `tests/sync/` (three test files)
- `scratchpads/cleanup/ifc_J-pipeline.md`

=========

# E-hf-controls
Both files are ported (HeteroFold `attn_calib` and the A+LoRA / A+FT controls) and match the old code to about 1e-6 on tiny CPU models. Nothing was run on GPU. My 36 tests pass in about 9 s, and the whole suite gives **947 passed, 21 skipped, 6 xfailed, 0 failed** in 110 s. None of the skips or xfails are in my test folders, and I caused no failures. `ruff check kvt tests` is clean. Note that `addopts = "-q"` in pyproject hides the pytest summary line; I ran with `-o addopts=""` to see it.

**Files written** (all under `/home/xiaoqingsun004/kv_cache/`)
- `kvt/methods/attn_calib.py`
- `kvt/controls/finetune.py`
- `tests/attn_calib/`: `conftest.py`, `ac_helpers.py`, `test_ac_golden.py`, `test_attn_calib.py`
- `tests/controls/`: `conftest.py`, `ctl_helpers.py`, `test_ctl_golden.py`, `test_finetune.py`
- `tests/golden/E-hf-controls/`: `capture_old.py`, `capture_old_controls.py`, `old_attn_calib.safetensors` (1.2 MB), `old_controls.safetensors` (0.7 MB). Both goldens came from `~/kvt_ref` run in a separate process under the old venv.
- `scratchpads/cleanup/ifc_E-hf-controls.md`

**Comparison with the old code** (tiny fp32 Qwen3 pair through the real `GqaAdapter`)
- **attn_calib:** I ran the old `calibrate_artifact` (corpus, fixed_best and early_stop) and `calibrate_traces`, with model loading mocked as the old tests did.
  - The calibrated maps match to 6e-7 relative.
  - The end-to-end held-out KL curves match to 1e-5, and the selected steps are the same (6 for corpus, 4 for traces).
  - The loss formula matches to 1e-6.
- **lora_kl:** the curve matches to 1e-5 and the selected step is the same. The LoRA tensors differ by up to 2e-4 relative, so that test's tolerance is 1e-3. AdamW turns float noise on the near-zero A gradients into this; the curve check is the stronger one.
- **sft:** I ran the old `sft_small.train` itself, with I/O mocked, in full+KD mode and in LoRA mode with dropout. The weights after epoch 1 and epoch 2 match to under 1e-4.

**Other tests**
- Folding the correction into the map equals the corrected forward, including with an MLP residual.
- The capability gate refuses attn_calib on MLA, both in `check_capabilities` (heterofold preset with `MlaDsaAdapter`) and at train time.
- Pause then resume gives the uninterrupted result, for attn_calib training and selection, lora_kl, and sft in both modes.
- Splitting attn_calib into layer groups gives an identical result.
- Patience stops scoring as expected, and finalize behaves as described below.
- Merging a LoRA gives the same output as running the adapter with it attached; full weights round-trip exactly; a tampered file fails the digest check.
- The recompute path gives the same gradients as the plain one.

**Interface requests** (filed in `ifc_E-hf-controls.md`; each is worked around locally)
1. Support for D's `Example.loss_rows` request. Without it, trace data supervises the question rows too.
2. `ModelAdapter.dtype` (same as D's request). I use `tgt.dtype` today.
3. The corpus data contract for attn_calib, for phase 3 and G: each example is one whole document, and `cont` is its last `es_continuation` tokens.
4. A `SpeedConfig` knob for the attn_calib host-memory budget.
5. I added an optional `ControlContext.loader` field (default `registry.load` on the fit layout), because the context carries specs but no loaded models.
6. `Stage2Data` cannot carry dropped target ids, so the SFT record lists trained ids only, not the dropped ones SCHEMAS asks for.
7. No `code_commit` is available for the control record's provenance.
8. SCHEMAS §8 wording fixes.
9. The hidden constants from `hidden_constants.md` that I kept as documented code constants rather than config fields.

**Judgment calls you may want to reverse**
1. **attn_calib resume** saves after every trained layer, plus every scored check. That is finer than the old per-group saves, but not per optimizer step. A resumed run re-captures only the layers still to train.
2. **Finalize in attn_calib:** during training it returns the stage-1 map unchanged; during selection it returns the best map so far.
3. **Tail clamp:** `tail_window >= len(doc)` now raises instead of being silently clamped, as `hidden_constants.md` K2 proposed.
4. **Folding:** the correction also folds into an MLP residual. A per-head-centered base map (rwridge, more than one `x_mean` group) is refused because it cannot fold. Training runs on `tgt.input_device`.
5. **Layer groups** are sized from min(256 GiB, half of free host memory). This replaces the old environment variables and has no knob yet.
6. **Controls run one example per forward**, as the old code did; padded batching is not done. lora_kl teachers are keyed by the example, so they share held-out teachers with the task map on the same traces.
7. **LoRA merge:** one rule, the fp32 sum rounded once to W's dtype. The old lora_kl merge added in bf16, so expect rounding-level differences on migrated LoRAs.
8. **SFT KD** keeps the old rounding of teacher logits to bf16 as a named constant. It does nothing on bf16 receivers.
9. **Full SFT weights** are saved in the model's own dtype (bf16 for every real model), not unconditionally bf16.
10. **SFT finalize** keeps the current weights and records `stop_reason="finalize"`. The weights then differ from what the config says, but the control key does not change.
11. **SFT resume** saves at each epoch end and on pause, so a crash mid-epoch loses up to one epoch.
12. **SFT long answers:** there is no chunked lm_head, so long answers cost more memory than the old code (memory only, results unchanged).
13. **Controls are never overwritten:** if `weights.safetensors` already exists, the fit raises.
14. **SFT on `traces` data** trains on the tokens the supervised rows predict. The old 8b_s0 targets appended `<|im_end|>` to finished responses; whether that token is a target now depends on G's example builder.

=========

# G-data
I've written all five `kvt/data` modules plus their tests. On fixture slices their token ids match the old builders exactly; the old code ran in a separate process and the goldens are reproducible. Tests: 24 new in `tests/data`, about 15 s. Whole suite: 960 passed, 21 skipped, 6 xfailed, 0 failed, 113 s; `ruff check kvt tests` is clean. I caused no failures and saw none already there. The generic pool and the self-study prompt set aren't on this node, so those goldens use small synthetic fixtures written in the old formats; the real data is checked only on the pod.

**Files written** (all under `/home/xiaoqingsun004/kv_cache/`)
- `kvt/data/sources.py`: the three doc sources:
  - `pool`: pinned JSONL with family quotas.
  - `hf`: `<org>/<ds>[/<config>]@<rev>:<split>:<text>[:<id>]`, scanning the first `scan_limit` rows.
  - `task:<bench>`: natural length, stops at the first doc that would pass the token cap, never truncates.
  - Shared rules: selection-key order, eligibility counted with the model's own tokenizer, docs built as `[prefix] + content[:L-len(prefix)]` with the single-start check.
- `kvt/data/corpora.py`: `stage1_docs` and `corpus_docs` for a pair; the two models' `seq_prefix` must be equal.
- `kvt/data/prompts.py`: `load_prompt_set` (checks the pin manifest, hashes the row content) and `split_rows` (held-out first).
- `kvt/data/examples.py`: the selfstudy, student-prompt, traces and corpus builders, `stage2_data`, and the `TraceExample` / `CrossDocExample` stand-ins (see interface requests).
- `kvt/data/tokcache.py`: the token-count cache under `_hot/tokcache`, keyed by row and text sha.
- Tests in `tests/data/`: `conftest.py`, `g_data_util.py` and four test files.
- Goldens in `tests/golden/G-data/`: `capture_old.py` and five JSON files, 208 KB total.

**What matches the old code by token id**
- **Pool stage-1 and corpus selection** (old `select_calibration_tokens` / `disjoint_docs` with "allow"): Qwen3, and Mistral with the `<s>` prefix.
- **Task docs:** zebralogic, longhealth and bamboo on the real task files, including the token-cap stop.
- **Selfstudy prompts and tails:** Qwen3, plus the old re-wrap path for Mistral 3 and ERNIE.
- **Trace examples** (old `build_trace_items`) on real ZebraLogic items, thinking on and off: split, supervised rows, and the dropped / empty / out-of-budget lists.
- **Token cache:** a second selection encodes only the docs it selects.

**Interface requests:** filed in `scratchpads/cleanup/ifc_G-data.md`.
1. `Example.loss_rows` and `Example.source_prefix` (re-filing D's request). Until they exist, I use two local subclasses that D's batching code reads.
2. Pool manifests must carry `selection: {namespace, dataset_name, split}` and keep the old row order. This is for agent K.
3. The prompt-set row layout and the content-hash `prompt_sha` (for K's migration).
4. DECISIONS #16 (prompt sets as TOML) is not implemented.
5. The DECISIONS #15 fields (`supervise`, `window`, `supervise_question`) are missing.
6. `CorpusData` has no `scan_limit`, so an hf corpus is refused.
7. Proposed `TraceData` flags for the hidden trace rules.
8. `heterofold.toml` cannot run as written.
9. The signatures I changed.
10. My token cache duplicates H's.

**Judgment calls you may disagree with**
1. **Trace loss covers only the trace rows, not question + trace.** This follows the old `TraceObjective` / `TraceKL` (and D's finding). Your task text and DECISIONS #15 say "question + trace".
2. **Task docs open with the receiver's chat head,** not the hard-coded Qwen header. They are chat sequences, so `seq_prefix` isn't applied. This is identical for Qwen.
3. **Trace tokens come from the stored generated ids,** not re-encoded text. On thinking-off benches the trailing stop ids are removed. Migrated legacy traces therefore need generated ids equal to the encoded text (a note for K).
4. **Eligibility is counted on content alone:** a doc qualifies if its content reaches `context_len` tokens before the prefix is added. This is the old rule, so a prefix never changes which docs are picked.
5. **With family quotas, held-out docs come after the last train doc** in key order, not from docs skipped earlier. Corpus mode puts held-out first.
6. **`doc_overlap = "exclude"` matches stage-1 docs by doc id,** as the frozen interface says. The old code matched on the first 256 tokens.
7. **Prompts over the cap are skipped and counted, for every receiver** (DECISIONS #35). The old code raised for Qwen and kept the rows for the others.
8. **Fixed-length mode on a stored answer set skips turns shorter than the trained length** and counts them.
9. **Selfstudy refuses prompt text that encodes to the receiver's special tokens,** so forged chat markup in the data fails loudly.
10. **Answer rows are checked against their prompt:** every stored turn's prompt sha and thinking flag must match the prompt rebuilt here, or the build raises.
11. **The hf source** uses a fixed, documented selection namespace, and the row index as the id unless the spec names an id field.
12. **Every builder returns the examples plus a report** of counts and dropped ids for the record, instead of the bare examples the stub returned.

=========

# K-migrate
I've built `kvt/migrate/` and its tests. The whole suite passes (990 passed, 21 skipped, 6 xfailed, about 2 min); my 30 tests take about 15 s and `ruff check kvt tests` is clean. I caused no failures and found none already there. Nothing has run against real legacy data yet: the conversions are proven only on small fixtures written by the old code, and the manifest's paths are reconstructions that `kvt migrate plan` must confirm on the pod.

**What the tests show**
- **Maps:** converted maps give the same outputs as the old apply on fixed inputs. That is within float tolerance in fp32; in bf16 the GLM map matches exactly and the GQA maps within bf16 noise. Three formats are covered: per-head means (rwridge-like), uncentered maps with an MLP residual, and GLM with the index bias. My re-implementations of the old digest formulas reproduce the old digests exactly.
- **GLM moments:** re-solving from the converted moments with agent C's solver reproduces the old `solve_base` maps, with and without the index intercept.
- **Answer sets:** the old store file names hash the exact prompt ids, seeds, sampling, stop ids and caps. The new prompt builder reproduces those hashes on the real Qwen3-8B tokenizer, and an edited prompt is refused. The GLM contract converts to a legacy multi-provider set. These two tests skip if the Qwen3-8B / GLM-5.3 tokenizer files are not in the local HF cache.
- **Results:** my port of the old result-file discovery picks the same first-pass and retry files the old code picks. The evaluate-benchmark cache selection matches the old reader. Converted rows read back through the new reader with the old retry merge.
- **Scores:** score-file conversion covers BCB, DevEval and QMSum rows. Letter evals had no old score files, so they are re-scored with agent I's letter scorer.
- **Controls:** an old A+LoRA fit converts, including one that selected step 0 (stored without weights). An old `sft_small` checkpoint converts to full bf16 weights.
- **End to end:** plan, apply and verify run over the fixture tree. The new plot reader then finds the migrated rows under the arms `resolve_arms` derives from the migrated digests.
- **Gate:** the old-side collector runs in its own process (tested against a stand-in old module) and the bar-by-bar comparison works.

**Not proven here**
- The old collector has not run against the real old plot scripts.
- `PodResolver` (data pins, tokenizers, bench loaders) is untested.
- The 8B and GLM plots of record are not in the gate yet: their exact old commands aren't in the repo.

**Files** (all in `/home/xiaoqingsun004/kv_cache`)
- `kvt/migrate/__init__.py`, `legacy.py` (old-format readers, no old-code imports), `maps.py`, `answers.py`, `stats.py`, `results.py`, `controls.py`
- `kvt/migrate/spec.py` and `legacy.toml`: the manifest of what to migrate and where it lives
- `kvt/migrate/driver.py` (plan / apply / verify, reports under `migration/`, `map_digests.json`) and `cli.py`
- `kvt/migrate/gate.py` and `legacy_collect.py` (the old-side script, run by the old venv)
- `tests/migrate/`: 7 test files plus `k_fixtures.py`
- `tests/golden/K-migrate/`: `make_legacy.py`, `legacy/` (264 KB), `expect.json`, `expect.safetensors`
- `scratchpads/cleanup/ifc_K-migrate.md`

**Interface requests** (in `ifc_K-migrate.md`)
1. Wire `kvt migrate` in `kvt/cli.py` to `kvt.migrate.cli.handle`, adding a `gate` action and its options. Until then, `python -m kvt.migrate.cli` works.
2. **GLM-5.3 natives:** migrated rows are filed under the legacy multi-provider backend the pair declares, but `ArmId` / `resolve_arms` compute the Z.AI key. Without a change, plots show those natives as pending and the runner would plan paid regeneration. I propose a `BackendId` kind for legacy sets.
3. Add an optional `notes` field on `ResultHeader`. Today migrated files say `code_commit = "legacy"` and `env = "legacy"`.
4. DECISIONS #35 says legacy maps live at `maps/legacy/<pair>/...`; SCHEMAS and `paths.py` say `maps/<pair>/rc-<hash>/`. I followed SCHEMAS.
5. Two keys need data or code I don't have:
   - **Stage-1 doc-set sha:** I select the docs with the source model's tokenizer and start tokens. Phase 3's `fit.py` must use the same rule, or migrated maps won't be cache hits.
   - **The four `ft_gold_*` controls:** no gold-target builder exists yet, so these error until their key is pinned in the manifest.
6. **Data pins are not migrated:** the old `kvt-raw` and HF datasets caches, the `generic-selfstudy-v1` prompt set in the new format, the pools, task splits, QMSum keyfacts and BCB refs. They weren't in my task and the prompt-set format is the data agent's. Someone needs to own them.
7. Traces rows and task-split generate rows always carry `gen_ids`, so SCHEMAS §3 needs the same amendment ifc_H-evals #7 asks for.

**Decisions you might reverse**
- **8B answers:** the 8B answer set is filed under cap 4096 with the note "answers truncated from cap 4096", following SCHEMAS. Its turns are the cut 1024-cap ones, so a later extension would mix in true 4096-cap turns under the same key.
- **GLM answers and natives:** both are filed under the declared legacy multi-provider set, including ZebraLogic, which was served by Z.AI alone; each row keeps its own provider.
- **Letter evals:** `pred` / `correct` are re-parsed from the stored text with agent H's parser, as the old readers did at read time. The report counts rows where this differs from the stored value.
- **Choice rows:** token counts are 0 (the old caches never recorded them). A legacy gold label that differs from the new item's gold stops that file with an error.
- **Shared native files:** when two studies disagree on the same row, the first one written wins and the conflict is listed in the report.
- **Score locks:** BCB and MATH-500 take their locks from the plotted keys (`31ee2bc7f098`, `9899c2d7a885`). Migrated DevEval scores get no lock, so mixing them with newly scored DevEval rows is refused until you decide on a lock.
- **Old `sft_small` LoRA checkpoints** were saved merged, so they come back as full weights. All configured FT controls are full fine-tunes anyway.
- **Ridge and HeteroFold task maps** are migrated as maps, but get no result rows, because the pair's arms don't name them.
- **Gate inputs:** the old collector runs over the hot mirror, overlaying several old roots into one (first listed wins). The mirror copies with `copy2`, so mtimes are kept and the old discovery's newest-file tiebreak still works; ties are reported.

Before `apply` on the pod: check the manifest's guessed paths (marked VERIFY: v2 reason root, `reason_mappers/`, `sft1015/`, ERNIE answers), add the 8B and GLM plot commands, and pin the gold data keys.

=========

# C2
C2 review of wave 1. The suite passes and nothing below fails a test, but item 1 changes the numbers of every GQA fit (Qwen, Mistral) relative to the old code.

**Suite:** one run of `pytest tests -q -x` finished with 900 passed, 21 skipped, 6 xfailed and rc=0 (log: /tmp/c2_suite.log). `ruff check kvt tests` is clean. All 6 xfails are strict ones in `tests/rope_audit/test_rope_audit.py`; they mark the codec limits from DECISIONS #24 R1/R2, which are not implemented yet.

Findings, most severe first:

1. **Numerics: GQA strips RoPE in bf16, the old code stripped in fp32 and rounded once.** At `kvt/models/gqa.py:468` the strip runs on bf16 keys with bf16 angles. The old capture and stage-2 paths did `strip_keys(key.float(), pos).to(bf16)` (`calibration.py:422`, `distill.py:1079/1100`; `rt_dtype` is bf16 at `decode.py:25`).
   - It reaches every Qwen and Mistral key feature: stage-1 moments, stage-2 source slots (`train/batching.py source_slots`), select_k and NRMSE. The rope audit measured 34% (Qwen) and 45% (Mistral) of elements differing on a 16k cache. ERNIE's interleaved path already runs in fp32.
   - Migrated moments would be extended with differently stripped features under an unchanged `MOMENTS_SCHEME`.
   - The goldens miss it because D's and C's goldens run in fp32.
   - Fix (DECISIONS #24 B1): `ks = self.codec.strip(ks.float(), pos).to(k.dtype)`, then regenerate the bit-exact rope goldens. Owner: A.

2. **DECISIONS #24 is otherwise unimplemented too, in the frozen files and the adapters.**
   - B2: `to_slots(..., positions=None)` is missing from `kvt/models/base.py:282` and from both adapters. Today's callers are safe only because `batching.source_slots` prefills right-padded and engines and evals prefill batch-1. Nothing enforces it.
   - R1: no rope-type allowlist in `kvt/models/rope.py:48-61`.
   - R2: `inv_freq` is not taken from the model's own rotary class.
   - R3: no `_rope_selfcheck` in either adapter.
   - R4/R5: no mrope / nested-params refusals; `rope_interleave` is not in GLM's RopeSpec.
   - The lead owns rope.py and base.py; A and B own the adapter parts. Must land before phase 3.

3. **DECISIONS #15 contradicts the old code (I confirm D's finding).**
   - Old `task_stage2` (`TraceKL`, docstring lines 1-40) puts loss only on the rows that predict the first `trace_tokens` trace tokens. The question rows run natively with no loss.
   - That set includes the LAST header token's row (it predicts trace[0]). So `loss_rows` must be `[q_len-1, q_len-1+T)`, not `[q_len, ...)`.
   - Fix: drop `supervise_question` as the "legacy" setting for traces, and have G build `loss_rows` with this off-by-one pinned by a test.
   - Until the `Example.loss_rows` field exists, `batching.py:50-58` works around it with `getattr`. This needs a user decision.

4. **Choice evals: the "batched options" speedup is a slowdown and an OOM risk.** At `kvt/evals/choice.py:52,59` every option re-inserts the whole prefix and re-runs `extend(tail)` in its own slot.
   - Long-QA letters have 4 single-token options, so this costs 4× the tail compute and 4× the full-prompt KV.
   - Estimated KV: about 34 GB for a 32k context on Qwen3-32B, about 47 GB for Mistral-128B, plus the prefix.
   - The old code took one boundary forward and read all letters from it.
   - Fix: when every option is one token, use `width=1`, insert and extend once, and score from the boundary logits. Otherwise compute the boundary once, then branch slots for the multi-token options. Owner: H.

5. **ERNIE-21B decode would CUDA-graph an MoE model.**
   - At `kvt/models/gqa.py:716`, `graphable` relies on tf5's `_can_compile_fullgraph`, which is True for `ernie4_5_moe`.
   - ERNIE-21B has `gpus = 1`, so `RingEngine` would compile it. The old code decoded MoE eagerly, and the ring docstring says "MoE expert loops do not".
   - Fix: add a `graphs: bool` field to `GqaFamily`, False for `ernie4_5_moe` until the pod smoke passes. Owner: A.
   - Separately, F's `_GraphedModel` swaps `state.model` without marking the KV buffers static, so capture may quietly fall back to plain compiled code (F's ifc #2). This needs a hook on `GqaDecodeState`.

6. **Speedups PLAN promised that are missing:**
   - **Item sharding across free GPUs:** `evals/run.py` and `generate.shard_items` support shards, but `kvt/pipeline/dag.py` never creates shard steps. The shard index needs to go into the step extent. Owners: J and phase 3.
   - **GLM 2 docs per forward:** `"auto"` resolves to 1 at `kvt/stats/capture.py:74`. Fix: auto should be 2 when docs have equal length and memory allows.
   - **Async next prefill:** not done; F's reason (attention-impl switch on a shared config) is sound. Flag to the user.
   - **Choice batched options:** see item 4.

7. **Duplicated logic across modules:**
   - **Free-memory probes, four times, in two styles:**
     - `stats/moments.py:271-299` (`/proc/meminfo` plus `mem_get_info`);
     - `train/teacher.py:116-135`;
     - `engine/padded.py kv_budget_bytes` (psutil);
     - `batching.resolve_speed`, which uses teacher's.
     - Fix: one `free_bytes(device)` helper in `kvt/models/placement.py`.
   - **Building a mapped cache** (`to_slots` → `SlotMap.apply` → `from_slots`) is re-done in `evals/arms.py MappedPrefix.build`, `methods/select_k.py:139-152` and `train/batching.student`, and will be again in the phase-3 rollout. Fix: one helper in `kvt/maps`.
   - **Think-marker string handling, four times, with inconsistent rules:**
     - `evals/generate.py:90` uses the FIRST `find`;
     - `evals/benches/extract.py:16` uses the last (`rfind`);
     - `scoring/common.py Reply.answer`;
     - `gen/openrouter.py:251 join_turn`.
     - DECISIONS #17 requires `ChatFormat.split_turn`, `strip_think` and `join_turn` on token ids. These must move into `chat.py` once the lead adds them.
   - **Thinking resolution in two places:** `gen/answers.py:57 thinking_of` and `evals/protocol.py:55 resolve_thinking`. DECISIONS #23 asks for ONE `resolve_thinking(requested, model, backend)`. Backend modes are checked nowhere, because the endpoint fields don't exist yet.
   - **`stop_loops` worked around twice:** F reads it with `getattr` (`engine/padded.py`), H subclasses as `EvalGenRequest` (`evals/generate.py:43`). Add `GenRequest.stop_loops` and delete both.
   - **Prompt assembly conflict:** `gen/answers.py:77 user_content` hard-codes "context\n\ninstruction". DECISIONS #16 gives this to `data/prompts.py` plus the prompt-set TOML (G). It will conflict, and it is a hidden constant.
   - **Same hash helper twice:** `_order(key, salt)` appears in `evals/benches/generation.py:50` and `reasoning.py:33`.
   - **Repeated prefill and mapping work:**
     - topk_ridge and rwridge pre-fill the held-out docs twice, once for NRMSE (diagnostic, `topk_ridge.py:45`, `rwridge.py:190`) and once in select_k.
     - select_k builds the mapped cache twice per (k, doc) (`select_k.py:139,150`); the old code did one decode with capture.

8. **Interface drift to settle before phase 3:**
   - `ModelAdapter.dtype` is not in the ABC. D reads `tgt.dtype` directly; H uses `getattr` (`evals/arms.py adapter_dtype`).
   - `Example.loss_rows` and `Example.source_prefix` (D's ifc).
   - `ChatFormat.split_turn`, `join_turn` and `strip_think`, plus the DECISIONS #23 endpoint fields `thinking_modes`, `reasoning_returned` and `effort`: none exist yet.
   - The `DecodeState` docstring wrongly says the MLA buffers live in `engine/padded.py` (B's ifc).
   - Agents changed their own stub signatures:
     - C: `MomentAccumulator.add`, `save_moments`, `ridge_from_moments(width=)`;
     - F: engine constructors, `parity_report`;
     - H: `resolve_arms`, `run_eval`;
     - I: `Scorer.score` needs `reply=`.
   - J's `step_key` hashes config fields, not the real output keys (deviates from SCHEMAS §2).
   - `harness_lock` is 12 hex characters, SCHEMAS says sha16.
   - select_k and NRMSE share one `ctx.ckpt` under names, but SCHEMAS lists separate `job_key` kinds `select_k` and `nrmse`. Pick one.

9. **Phase-3 wiring that will break if missed:**
   - `Stage2Context.teacher` must be built with `kvt.train.teacher.memo_for`.
   - Step bodies must write the resolved "auto" knobs to the ledger (from `Stage2Speed.record()`, the engine bucket plan, `moments_device`), or J's OOM halving does nothing.
   - New data pins must be declared and restored: `eval-raw`, `eval-hf-datasets`, the BCB parquet, `bcb-env`, `qmsum-keyfacts`.
   - Migrated DevEval score files need a computed lock (K).
   - Minor resume gap: student rollouts are saved only after the whole set is sampled (`kl_distill.py:76`), so a crash mid-rollout redoes all of them. Save them in chunks.

10. **Hidden constants still in code (DECISIONS #33, wave-1 files):**
    - `evals/benches/generation.py`: `QMSUM_MAX_TOKENS = 28000`, `QMSUM_EVAL`, and `LENGTH_RULE_HEAD = "<|im_start|>user\n"`, a Qwen chat literal outside `models/`.
    - `reasoning.py`: `ZEBRA_SIZES`, `MATH500_N`.
    - `options.py:191`: the `qwen3-kv-transfer-` namespace.
    - `gen/answers.py`: `REASK_EXTRA`, `REASK_ROUNDS`.
    - `reldepth_ridge.py:21`: `SOLVE_DTYPE`.
    - `kl_distill.py:122`: the held-out selection path chosen by `isinstance(TraceData)`.
    - `pipeline/dag.py:447` checks `trace_tokens + 64 <= budget_first`. The old rule was equality, and a larger budget changes which rows count as looped or dropped. Make it an equality check.
    - No AST or allowlist test exists yet.

11. **Model-name branches and env vars: clean.** No model-type or slot-name branches outside `kvt/models/`, and nothing new reads a `KVT_*` variable. The only env read is `OPENROUTER_API_KEY` (`gen/openrouter.py:68`), a credential. The model-family literal is the `LENGTH_RULE_HEAD` noted in item 10.

12. **Kept benches and suites: checked, no errors.**
    - full18, ladder, think_only, mistral13 (with `n_all = 200`, DevEval 500, QMSum 274) and ernie3 match the old scripts.
    - Budgets for math500/bcb (4096→16384) and zebralogic_cot (4096→8192) match `full_evals.sh`.
    - The traces budgets (1088 / 1024 / 512 / 4096) match each preset's `trace_tokens`.

13. **Decisions to flag to the user:**
    - **Smoke pipeline runs full phases.** J: `JobConfig.stop_after_screen` is missing from the schema, so `smoke.toml` runs full phases (500 QuALITY items per arm on the pod).
    - **Full-phase item set changed.** I: it is now "the first n items"; the old plots used the intersection of the natives' rows. This may break the bitwise plot gate.
    - **Absorbed decode on Flash.** B: GLM-4.7-Flash now decodes absorbed; the old code absorbed only on GLM-5.3. Float noise in new native rows.
    - **No early stop for looping answer rows.** F: answer sets and rollouts keep loops to the full budget, as before; evals stop loops early only through H's subclass.
    - **`fixed_best` uses `min_delta`.** D: the old fixed_best used a strict `<`. All presets set 0, so nothing differs today.
    - **No legacy fallback for thinking mismatches.** H: they are refused, and ERNIE runs no longer fall back to the plain turn.
    - **Mixed harness locks abort the plot.** I: the whole plot fails, not one group.