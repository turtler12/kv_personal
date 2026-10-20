**DeepSeek critic: can a new architecture be added locally?**

**Verdict:** The model boundary is mostly sound. Nothing outside `kvt/models/` and `tests/` branches on a model name or adapter kind, the method plug-ins only see `Slots`/`CacheSpec`/`Capability`, and model-specific values live in TOML. DeepSeek-V3/V3.2 is close to a data-only change. DeepSeek-V4 is not. Its cache has a sliding window, compressed entries at two rates on different layer subsets, and per-layer state that is not per-token. The current `Slot`/`to_slots`/`from_slots` contract cannot describe that, so V4 would leak into stats, train, evals, rope and tests unless a few interface points are fixed now, while phase-2 callers are still being written.

I checked the installed transformers 5.20.1 (`.venv`). It ships `deepseek_v3`, `deepseek_v32` and `deepseek_v4`. V3 and V3.2 cache the compressed latent the same way GLM does (`kv_nope` [B,1,T,512] + `k_rot`; V3.2 also uses `update_indexer`). V4 does not (details below).

---

## 1. Step-by-step change list a future agent would follow

**A. DeepSeek-V3 / V3.2 (MLA, optional DSA indexer): reuse `MlaDsaAdapter`**
1. `kvt/models/mla_dsa.py`:
   - add `deepseek_v3` and `deepseek_v32` to `MODEL_TYPES` (:70);
   - make `dsa` (:137) a per-model_type rule. V3.2 has no `indexer_types` (every layer has an indexer), so `cfg.indexer_types[:n]` (:147) raises `AttributeError`;
   - make `BF16_IN_CHECKPOINT` (:71) per model_type.
2. `kvt/models/chat.py`: add a `FORMATS` entry `deepseek_v3` (`<｜begin▁of▁sentence｜>`, `<｜User｜>`, `<｜Assistant｜>`, `<think>`/`</think>`, eos `<｜end▁of▁sentence｜>`).
3. `configs/models/deepseek-v3*.toml`:
   - `adapter="mla_dsa"`, `weights="fp8_native"`, `fp8_bwd_dtype`, `seq_prefix=["<｜begin▁of▁sentence｜>"]`;
   - `rope={rope_k="half", latent="none"[, index="half"]}`. `rope_interleave=True` de-interleaves and then applies a half rotation, the same as GLM;
   - `geometry`, `gpus`, `prefill_chunk`.
4. `tests/fixtures/tiny_models.py`: add a `TinyRecipe` for each of `deepseek_v3` and `deepseek_v32`.
5. `configs/openrouter.toml` endpoints, `configs/pairs/<src>__<rcv>.toml`, a `[[jobs]]` entry, then `kvt smoke --model`, then `kvt run --plan`.

**B. DeepSeek-V4: new family `kvt/models/csa_hca.py`**
1. Add a new adapter class with `kind="csa_hca"`, `engine="padded"` and capabilities `NONE` (it could later claim `ATTENTION_SCORES`).
2. Slots, read from `modeling_deepseek_v4.py:156-298`:
   - `kv`: 512 wide, shared K=V, RoPE on the trailing 64 dims at the "main" theta, only the last `sliding_window-1` tokens kept, all layers;
   - `csa_kv`: one entry per 4 tokens, compress theta + yarn, CSA layers;
   - `csa_index`: 128 wide, one entry per 4 tokens, CSA layers;
   - `hca_kv`: one entry per 128 tokens, HCA layers;
   - non-per-token state: `buffer_kv`/`buffer_gate` (fewer than m pending projected tokens), `overlap_kv`/`overlap_gate` (the Ca slice of the last CSA window), `entry_count`.
3. Register it in `registry.ADAPTERS`, the `AdapterKind` literal, the `ModelSpec.adapter` literal and `_ROUTES`. That is four places today (see 2a).
4. Add a RoPE convention for V4: `repeat_interleave` cos combined with `rotate_half`, on the trailing dims, fp32 math (`modeling_deepseek_v4.py:339-357`). This is neither `half` nor `interleaved` in `rope.py`.
5. Add a placement rule for `model.hc_head`.
6. Add a chat format, a TOML (two rope parameter sets: `main` and `compress`), a tiny recipe and a fake adapter.

---

## 2. Places where the change would leak out of its module

**(a) Several registries to edit, all in shared files**
- `kvt/models/base.py:41` `AdapterKind = Literal["gqa","mla_dsa"]`.
- `kvt/config/schema.py:281` `adapter: Literal["gqa","mla_dsa"]`.
- `kvt/models/registry.py:24` `ADAPTERS`.
- `kvt/models/base.py:331-336` `_ROUTES`: a hard-coded match on kind pairs inside the frozen base file.
- `kvt/methods/base.py:177-178` repeats the "same kind" refusal, so cross-family routing would also need a methods edit.
- PLAN.md:173 and design.md:711-718 tell future agents to "extend `routing()`", which means editing `base.py`.

**(b) The Slot model assumes one lossless entry per token**
- `base.py:37-39`: `Slots` is defined as per layer [B, T, width].
- `base.py:282-291`: `to_slots(stride)` and `from_slots(positions=[T])` give one entry per position.
- `base.py:86`: `bytes_per_token` assumes every slot stores one entry per token.
- `Slot` (:61-77) has no fields for:
  - tokens per entry (4 or 128);
  - window retention (128);
  - state slots (one entry per sequence);
  - "derived, not mapped" slots.
- What breaks: `SlotMap.apply` (`artifact.py`) concatenates inputs on the last dim and needs equal T. Moments pair x(t) with y(t). Mixed-rate routes would fail deep inside stage 1 instead of at `--plan`.

**(c) Capture goes through prefill + `to_slots`**
- `kvt/stats/capture.py:1-3` (agent C is writing it now).
- A V4 cache after prefill holds only the last 127 `kv` tokens. Stage-1 capture would silently use 127 samples per doc instead of T/stride. Nothing would error.

**(d) Mapped prefix length vs compressor state**
- When the prefix length is not a multiple of m, V4 needs `buffer_*`. At every window boundary it needs `overlap_*`.
- Three callers pick the prefix/cont split today:
  - stage-2 `Example.prefix` (`data/base.py:55-64`);
  - eval `prompt_ids` split (`chat.py:192`);
  - select_k's `[0, L-2)`.
- Each would grow a V4 special case unless the adapter declares an alignment.

**(e) Batching**
- `train/base.py:19-33` fixes left-padded batches with positions starting at 0 at the first real token.
- Contract test #5 (`test_adapter_contract.py:340`) requires left-padded = unbatched for every adapter.
- V4 compressor windows follow `entry_count*m`, and the model is `_is_stateful`. If the V4 adapter cannot meet this contract, the only fix today is in `train/batching.py`, the engines and choice evals.

**(f) Copying caches**
- `PrefixProvider` (`base.py:211-222`) shares one build across requests, and choice evals batch options. Both imply cloning or expanding a `NativeCache`.
- V4's cache holds Python dicts of buffers and is not rewindable. Any `deepcopy`, `crop` or `batch_repeat_interleave` in `evals/*` breaks it. No adapter method exists for this.

**(g) RoPE**
- `rope.py:152-155`: `rope_spec` reads `hf_config.rope_parameters["rope_theta"]`. V4 nests its parameters under `main` and `compress`, so this raises.
- `rope.py:230` puts partial RoPE on the first dims. V4 rotates the last dims.
- `rope.py:183` and `schema.py:244` hard-code the two conventions.
- So a V4 convention means editing shared `rope.py`, the schema literal and the codec branches.

**(h) Weights and placement**
- `placement.py:266` `_LAST=("norm","lm_head")` and :308-311 raise "no placement rule" for `model.hc_head`.
- `placement.py:290` sets one byte size for all decoder-layer parameters. FP4 experts at 0.5 B, or V4's bf16 compressor projections, would unbalance the map.
- `schema.py:288` `weights` literal and `schema.py:306-307` `fp8_bwd_dtype iff fp8_native` are shared-schema edits for any FP4 or mixed format.

**(i) Keys that would not capture the change**
- `schema.py:298-305` `identity()` leaves out `adapter`. The same `hf_id` served by two adapters, or under a changed slot definition, would collide in `stats_key`, `run_key`, `teacher_key` and `answers_key`.
- `stats/base.py:22` `MOMENTS_SCHEME` is global. A per-adapter change in what `to_slots` returns (for example, V3.2 later mapping `index`) would reuse stale moments.
- There is no field for adapter behaviour choices, such as dense vs sparse DSA selection. The only place to put one would be a new `ModelSpec` field in shared schema.

**(j) Chat span splitting (DECISIONS 17)**
- `chat.py` has no `split_turn`, `think_markers` or `strip_think` yet.
- The planned signature `split_turn(turn_ids)` is missing a thinking flag. For GLM and DeepSeek, `<think>` is in the assistant-open tail, not in the generated ids, and thinking-off turns contain no marker. So "think-on, truncated" and "think-off" look the same.
- Without the flag, `data/examples.py` and scoring will each add their own fix-up.

**(k) Outputs shaped for d_model**
- `base.py:135-142` `ForwardOut.hidden` is [B,T,d_model]. V4's mHC residual is [B,T,hc_mult,d].
- `base.py:314-321` `attention_mass` is per token key. V4 attends to the window plus compressed entries, and adds an attention sink.
- Both are acceptable only because they are capability-gated. The docs should say so.

**(l) Tests that would not catch a mistake, or break for unrelated reasons**
- `tests/models/test_registry.py:60-80`:
  - branches on model-name prefix;
  - its `else` branch assumes GLM, so a DeepSeek TOML fails on `seq_prefix==[gMASK]<sop>`;
  - `name == "glm5.3"` adds the index slot;
  - `assert len(...) == 12`.
- `test_registry.py:84` asserts `ADAPTERS == {"gqa","mla_dsa"}`.
- `tests/fixtures/tiny_models.py:369-395` `_expected` and `_geometry` are `if gqa … else MLA`, so a third family falls into the MLA branch.
- `test_adapter_contract.py:171` picks `FakeAdapter if gqa else FakeMlaAdapter`.
- The contract tests never use prefix lengths, chunk sizes or decode steps that cross span or window boundaries (T<128, T>128, chunk not a multiple of 4). An off-by-one in V4 compressed-entry positions would pass.

---

## 3. Fixes that keep the change local (file:line)

1. **Keep adapter kinds in one registry.**
   - `schema.py:281`: `adapter: str`, checked in `load.py` against `registry.ADAPTERS`, the way `check_chat` does it (`load.py:271`).
   - `base.py:41`: `AdapterKind: TypeAlias = str`.
   - Adding a family then means adding one `ADAPTERS` line.

2. **Let each adapter own its routes.**
   - Replace `_ROUTES` (`base.py:331`) with `ModelAdapter.ROUTES: ClassVar[Mapping[str, tuple[str, ...]]]` for same-kind pairs, plus an empty `kvt/models/routes.py: CROSS = {(src, tgt): {...}}` for later.
   - `routing(src_cls, tgt_cls, src_spec, tgt_spec)`.
   - Delete `methods/base.py:177-178` and call `routing()` only.
   - Validation in `routing()`: every slot of a route has equal `span` with its target. State slots route only to state slots.
   - Update PLAN.md:173 and design.md:713 to say "set `ROUTES` on the class".

3. **Make `Slot` describe what V4 needs** (`base.py:61-77`):
   ```python
   span: int = 1                       # tokens per entry (CSA 4, HCA 128)
   window: int | None = None           # entries retained (V4 kv: 127)
   kind: Literal["token", "block", "state"] = "token"   # state = [B, 1, width], positions ignored
   mapped: bool = True                 # False = adapter rebuilds or zero-fills in from_slots; not routed or captured
   ```
   - Replace `bytes_per_token` (:86) with `CacheSpec.entries(slot, T)` and `bytes_for(T)`.
   - Reword :37-39 and :282-291 to say "per layer [B, entries(T), width]; `positions` are TOKEN positions; the adapter derives entry positions".

4. **Capture hook.**
   - Add `ModelAdapter.capture_slots(ids, *, stride) -> Slots`, with the default `to_slots(prefill(ids).cache, stride)`.
   - Tell agent C, before the code lands: `stats/capture.py` must call `capture_slots` and nothing else.
   - V4 overrides it with hooks that keep every token's pre-window `kv`.

5. **Prefix alignment hook.**
   - Add `ModelAdapter.mappable_prefix(length: int) -> int` (default: identity). V4 returns `length - length % 128`, or its chosen rule.
   - Document in `base.py`, `data/base.py:55`, `chat.prompt_ids` and select_k that every caller sends the remainder to the receiver's native tail. Then no caller needs a V4 case.

6. **Batching and cache copies.**
   - Add `ModelAdapter.left_padded_batches: ClassVar[bool] = True`.
   - `train/batching.py`, the engines and `evals/choice.py` fall back to B=1 when it is False. Contract test #5 checks it only when True.
   - Add `ModelAdapter.clone_cache(cache, n=1) -> NativeCache`, with a default for DynamicCache. Ban `deepcopy` and `crop` on caches outside `kvt/models/` with a grep gate in phase 3.

7. **RoPE as a table.**
   - Split `RopeSpec` (`base.py:48-58`) into orthogonal fields: `pairs: "half"|"interleaved"`, `freq_layout: "cat"|"repeat"`, `side: "first"|"last"`, `math: "key"|"fp32"`.
   - Add `rope.py: CONVENTIONS = {"half": ..., "interleaved": ..., "v4": ...}` and resolve the TOML string through it (`schema.py:244` becomes `str`, checked against `CONVENTIONS`).
   - `rope_spec(conv, params: Mapping, *, rotary_dim, max_pos)`: the adapter passes the parameter sub-dict, so `rope.py` never reads `hf_config.rope_parameters` directly.

8. **Weights and placement.**
   - Add `kvt/models/weights.py: WEIGHT_FORMATS = {name: WeightFormat(bytes_per_param(path), needs_bwd_dtype)}`.
   - `schema.py:288` becomes `weights: str`. Move the `schema.py:306` check onto `WeightFormat.needs_bwd_dtype`.
   - `placement.module_bytes` (:269) takes `bytes_per_param` and `last_names` from the adapter: `ModelAdapter.placement_last: ClassVar = ("norm", "lm_head")`, which V4 extends with `"hc_head"`.

9. **Keys.**
   - Add `"adapter": self.adapter` and `"adapter_options": dict(...)` to `identity()` (`schema.py:298`). Add `adapter_options: Mapping[str, str|int|bool] = {}` to `ModelSpec`, validated by `adapter_cls.check_options`.
   - Add `ModelAdapter.SLOT_SCHEME: ClassVar[str]` and hash it into `stats_key` and `run_key` next to `MOMENTS_SCHEME`.

10. **Chat.**
    - Keep `ChatFormat` as data (good: DeepSeek is then one entry).
    - Implement one generic `split_turn(fmt, tok, turn_ids, *, thinking: bool) -> TurnSpans` driven by `think_open` and `think_close` ids, plus a `think_open_in_tail: bool` field.
    - Fix the DECISIONS.md 17 signature to match.

11. **mla_dsa variants.**
    - Replace `MODEL_TYPES`, `dsa`, `indexer_types` and `BF16_IN_CHECKPOINT` (`mla_dsa.py:70-71`, :137-150) with `VARIANTS: dict[str, MlaVariant(index_layers: Callable[[cfg], tuple[int, ...]] | None, bf16_in_ckpt: tuple[str, ...])]`. V3 and V3.2 are then one entry each.

12. **Tests.**
    - `test_registry.py:60-80`: drop the name branches and the count. Check that `set(s.rope)` equals the adapter's slot names from `cache_spec_for` on the tiny config of the same `TinyRecipe`, and keep per-model pins in the TOML comments or goldens.
    - `test_registry.py:84`: change it to "every TOML adapter is in `ADAPTERS`".
    - `tiny_models.py:369-395`: make `TinyRecipe.expected` and `TinyRecipe.geometry` per-recipe callables.
    - `test_adapter_contract.py:171`: replace the binary choice with `FAKES[family].cls`.
    - Add contract parameters `lengths=(span-1, span, window+3, 2*window+1)` and a chunk size coprime to every span. Assert `to_slots` entry counts equal `CacheSpec.entries`.

---

## 4. Ambiguous; decisions for you

1. **What is mapped for V4?** V4 compressed entries come from hidden states (`self.compressor(hidden_states, ...)`), not from the cached `kv`, so they cannot be rebuilt from a mapped `kv`. Options:
   - (a) map `kv`, `csa_kv`, `csa_index` and `hca_kv` as separate slots, with per-entry moments and fewer samples at 1/128;
   - (b) map only `kv` plus the windowed tail and have the receiver re-prefill the compressed parts, which defeats the speedup.
   This is a research choice, not a code one.
2. **Non-per-token state** (buffers, CSA overlap): should it be mapped as state slots, or avoided by aligning the prefix (fix 5)? Alignment still leaves `overlap`, which needs one state slot per CSA layer.
3. **Does V3/V3.2 join kind `mla_dsa`?** If yes, "kind" means "slot vocabulary", and GLM↔DeepSeek counts as same-family; only the shared-tokenizer check would stop such a pair. Please confirm that is intended.
4. **Relative depth on layer subsets:** `ReldepthRidgeConfig` (`schema.py:421`) says "nearest t*(S-1)/(T-1)". For slots on CSA-only or HCA-only layers, should the band be measured on absolute layer ids but restricted to `Slot.layers`? This needs to be defined before agent C writes `reldepth_ridge`.
5. **FP4:** if the pinned V4 checkpoint ships MXFP4 experts, the backward through frozen experts needs a new `fp4_grad` path in `grad_context`. Is a dequantize-at-load format acceptable as a first step?
6. **DSA at eval:** should DeepSeek and GLM evals use the sparse top-k as served (today's implicit default) or dense? If this ever becomes a choice, it needs `adapter_options` (fix 9) so it enters the keys.