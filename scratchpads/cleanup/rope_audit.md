RoPE AUDIT: MERGED REPORT (repo /home/xiaoqingsun004/kv_cache, nothing in kvt/ was edited)

Bottom line: stripping and re-applying RoPE is correct today for every pinned model and every slot that carries RoPE. That covers Qwen3, Ministral-3B, Mistral-Medium-128B, ERNIE dense and MoE, GLM-4.7-Flash and GLM-5.3 (both rope_k and the indexer slot). No current model has a confirmed bug. What remains is three things: one precision difference against the old training paths, an unpadded-cache assumption that nothing enforces, and rope types that would fail silently if a future model used them. Each has an exact fix below.

I ran the suite once: `cd /home/xiaoqingsun004/kv_cache && OMP_NUM_THREADS=4 .venv/bin/python -m pytest tests/rope_audit -q -rA -s`. There were 0 failures and exactly 6 XFAILs: dynamic at T=48, longrope at T=24 and T=48, and proportional-partial at T=12, 24 and 48. Everything else passed; the auditor's count is 108 passed out of 114. All errors below are max-abs relative to the largest entry.

==== 1. How RoPE is stripped and re-applied ====

The general mechanism, used by every family:
- The model writes cache keys as `k_cache = s * R(pos) k_pre`.
  - R is the rotation at angle `pos * inv_freq`.
  - s is `attention_scaling`. It is 1.0 for every model except yarn with mscale; Mistral-128B has s = 1.415888.
- Strip computes `k_pre = R(-pos) k_cache / s`. In code it applies cos/sin that already contain s, using the inverse rotation, and then divides by s². That is the same thing.
- The map runs on `k_pre`.
- Re-apply computes `s_dst * R_dst(pos_dst) k_mapped` with the receiver's own codec.
- Values carry no RoPE. GLM's latent slot carries no RoPE either: in the test it is identical at every position.

New code: `kvt/models/rope.py` `RotaryCodec`.
- `rope_spec()` reads theta and scaling from `hf_config.rope_parameters` and throws away `partial_rotary_factor`.
- `inv_freq()` recomputes the frequencies:
  - for default RoPE, the closed form;
  - otherwise, `ROPE_INIT_FUNCTIONS[rope_type]` on a SimpleNamespace stand-in config with `head_dim = rotary_dim`.
- The codec never reads the loaded model's `rotary_emb`.
- The convention ("half" or "interleaved") is set per slot in `configs/models/*.toml`. `rotary_dim` comes from the adapter.

Old code: `~/kvt_ref/kvt/modeling.py` `QwenRotaryAdapter`.
- It called the live model's rotary module for cos/sin at the given positions, so yarn frequencies and s came along automatically.
- It applied the inverse rotation, divided by s², and took the partial rotation width from the width of cos.
- The convention came from the model type: ERNIE used interleaved pairs in fp32, everything else half-split.

On every one of the 8 slots, new and old codecs are bit-identical: 96 of 96 comparisons, at positions 0–5, 16381–16386, 31490 and 262000. The frequencies from transformers 4.57.3 and 5.20.1 are also bit-identical.

Per family:
- **Qwen3** (half, rotary_dim 128, theta 1e6)
  - `k_norm` runs before RoPE, so the stripped key is exactly `k_norm(k_proj(x))`: error 8.6e-8, against 0.55 for raw `k_proj`.
  - Nothing normalizes twice. Applying `k_norm` again would move the key by 0.27, and `from_slots` reproduces the cache exactly.
  - Normalization before RoPE does not affect stripping, as you expected.
- **Ministral-3B and Mistral-Medium** (half, yarn)
  - The codec's frequencies and s are bitwise equal to the live module's for the real pinned configs. s is 1.0 for the 3B and 1.415888 for the 128B.
  - The cache's norm ratio is exactly 1.415888, so the cache really holds s × the rotated key.
  - Moving keys 3B→128B gives 1.10e-7 and 128B→3B gives 1.56e-7.
  - The Llama-4 beta scaling touches queries only: cached keys are bit-identical at beta 0 and 0.1.
- **ERNIE 4.5, dense and MoE** (interleaved, 128, theta 5e5)
  - The interleaved path already does its math in fp32.
  - Stripping with the wrong ("half") convention gives 1.18, so the test does tell the two conventions apart.
- **GLM-4.7-Flash and GLM-5.3, rope_k** (half, 64)
  - Both models have `rope_interleave=True`. HF de-interleaves before rotating with rotate_half, so the "half" strip is exact: 9.8e-8 against `deinterleave(raw)`.
  - The stripped basis is therefore a fixed permutation of the raw `kv_a_proj` output. That is the same on both sides of the map and linear, so the map absorbs it.
- **GLM-5.3 indexer** (half, rotary_dim 64 of 128)
  - The first 64 dims are rotated and the other 64 pass through unchanged.
  - The GLM adapter (`mla_dsa.py:277,282`) strips in fp32 and rounds once, and re-applies in fp32 and casts once.

Where RoPE is applied: `SlotMap.apply` contains no RoPE. `from_slots` assigns into the cache directly rather than calling `update`, and frozen layers return `cat(prefix, new)`. Nothing is rotated twice and no path skips the rotation.

Numeric evidence:
- **Strip vs. the true pre-RoPE key**, captured with hooks at per-row positions up to 31498:
  - fp32: 6e-8 to 1.8e-7.
  - bf16: 2.7e-3 to 1.13e-2.
- **Codec apply vs. HF's cache:** bit-exact, error 0, in fp32 and bf16 for every family.
- **Adapter round trip** `from_slots(to_slots(cache))` vs. cache: ≤1.4e-7 in fp32 and 1.4e-3 to 5.8e-3 in bf16.
- **Layer-0 position shift** (stripped keys at position 0 vs. 20000): ≤1.5e-7 for all 7 tiny families.
- **Moves between models with different RoPE:**
  - theta changes, the yarn pair, and both GLM slots: ≤1.8e-7.
  - chunked prefill and left padding with explicit per-row positions: ≤1e-5.

==== 2. Confirmed bugs ====

No current model gets the strip or re-apply wrong. Two numeric findings are confirmed but are not correctness bugs.

**B1. GQA strips in bf16, GLM strips in fp32** (precision; differs from the old training paths)
- Evidence:
  - `gqa.py:468` is `ks = self.codec.strip(ks, ...)`, which runs on bf16 keys with bf16 angles in the half convention.
  - `mla_dsa.py:277` does `.float()` first.
  - In bf16, strip error vs. the true key, as bf16 math → fp32 math:

    | Model | bf16 strip | fp32 strip |
    |---|---|---|
    | Qwen3 | 1.13e-2 | 5.1e-3 |
    | Ministral | 5.8e-3 | 4.2e-3 |
    | GLM rope_k | 7.9e-3 | 4.3e-3 |

  - On a 16k-position cache, 34% (Qwen) and 45% (Mistral-128B) of elements differ from the old fp32 strip.
- Old code:
  - The old capture and training paths stripped in fp32 and then rounded: `calibration.py:422`, `distill.py:1079/1100`, `attn_calib.py:752`, `task_stage2.py:365`.
  - Only the old `map_fused` eval stripped in bf16, and the new GQA code reproduces that path bit for bit.
  - ERNIE is unaffected because the interleaved path already uses fp32.
- Fix, in `gqa.py` `to_slots`: `ks = self.codec.strip(ks.float(), torch.arange(0, t, stride, device=k.device)).to(k.dtype)`.
  - This breaks the bit-exact goldens in `tests/models/test_rope.py` and the bit match with the old `map_fused`, so you need to decide.
  - If eval must stay bit-exact, add `strip_dtype: torch.dtype | None = None` to `to_slots` instead.

**B2. `to_slots` treats column t as position t, and nothing enforces that**
- Evidence:
  - On a left-padded row the strip error is 0.97 to 1.99 for every family, with no warning.
  - The contract is documented only in a docstring (`base.py:282-285`).
  - `kvt/train/batching.py` line 1 explicitly plans "the batched source prefill" with left padding.
  - The old `glm5_map.doc_kl_many` prefilled each document on its own at `arange(sp)` and only then padded.
- Fix (pick one):
  - (a) Add `positions: Tensor | None = None` (shape [B, T]) to `to_slots` in `base.py`, `gqa.py:461` and `mla_dsa.py:265`. Strip at `positions[:, ::stride]` when it is given.
  - (b) When `forward`/`chunked_prefill` gets an `attention_mask` containing zeros, set `cache._kvt_padded = True`, and have `to_slots` raise `ValueError("left-padded cache: pass positions or prefill unpadded")`.
- Stage-2 callers must also pass per-row positions to `from_slots`, with pad columns clamped to 0 and the tail at `sp_i + arange(m)`. Enforce prefixes at `arange(L)` in `GqaDecodeState.insert` (`gqa.py:726-738`) and the MLA engine: record the positions on the cache and assert them.

==== 3. Risks for future rope types, with fixes ====

**R1. Rope types that change with sequence length are accepted and come out silently wrong** (`rope.py:48-61` accepts any key in `ROPE_INIT_FUNCTIONS`).
- **dynamic:**
  - HF recomputes `inv_freq` once a position passes `max_position_embeddings`: error 6.05e-1 at T=48 with a limit of 32.
  - After chunked prefill the cache even holds mixed frequencies. The per-chunk errors are 6.8e-8, 1.1e-7 and 7.2e-1.
  - No single set of frequencies can undo that, so the old code fails too.
- **longrope:** HF switches to the long factors once a forward's max position passes `original_max_position_embeddings`, and it decides per forward. Error 1.60 at T=24 and 1.31 at T=48; layer-0 shift error 1.6 for Phi3.
- Fix: in `rope_spec`, after reading `rope_type`, add:

      ALLOWED = {"default", "linear", "llama3", "yarn"}  # + "proportional" only after R2's fix
      if rope_type not in ALLOWED:
          raise ValueError(f"{type(hf_config).__name__}: rope_type {rope_type!r} is not static; RotaryCodec cannot strip it")

  An optional relaxation: allow longrope or dynamic only when `context_max <= original_max_position_embeddings` (dynamic: `<= max_position_embeddings`), passing `context_max` from the ModelSpec.

**R2. proportional with `partial_rotary_factor` is wrong at every length** (error 1.59 / 1.58 / 1.29 at T=12 / 24 / 48).
- `rope_spec` drops the factor, and `GqaAdapter.cache_spec_for` (`gqa.py:396`) narrows `rotary_dim` to `head_dim × factor`.
- HF instead rotates the full head with zero frequencies at the tail of each half (pairs i and i+d/2), with `head_dim` as the exponent denominator. The "first rotary_dim dims" model cannot express that.
- Static types are fine today: linear, yarn (including `truncate=False`, an explicit `attention_factor`, and DeepSeek mscale), llama3, and proportional without a partial factor all match HF's module bit for bit.
- Fix A (recommended): take the frequencies from HF's own rotary class instead of the SimpleNamespace path.
  - In each adapter, run `rot = RotaryCls(config=text)` once, using the model's own `rotary_emb` class.
  - Pass `inv_freq=rot.inv_freq.float()` and `attention_scaling=rot.attention_scaling` into `rope_spec`.
  - Set `rotary_dim = 2 * inv_freq.numel()`, which is the cos width HF slices by. Zero-frequency pairs then pass through, since cos = 1 and sin = 0.
  - Add `RopeSpec.inv_freq: tuple[float, ...]` and have `RotaryCodec` use it directly.
  - This fixes R2, removes the duplicated init path, and follows future HF changes automatically. Keep R1's allowlist.

**R3. The codec is rebuilt from the config and never checked against the live model** (`rope.py:41-80`, `gqa.py:383`, `mla_dsa.py:194`).
- Scaling the live module's frequencies by 1.01 gives a strip error of 2.8e-1.
- A whole-model `.to(torch.bfloat16)` turns `inv_freq` into bf16: error 1.57 at position about 31k.
- Production is safe today:
  - `from_pretrained(dtype=bf16)` keeps `inv_freq` in fp32 (checked per family).
  - `gqa.py:176` rebuilds the rotary module.
  - All 12 pinned configs match bitwise.
- Fix: the load-time self-check in section 4.

**R4. Config shapes one `RopeSpec` per slot cannot represent.**
- The cases are mrope (`mrope_section` / `mrope_interleaved`), nested per-layer-type `rope_parameters` (Gemma-3 local/global), `no_rope_layers` (SmolLM3), and Llama-4 NoPE layers.
- These are refused today only by accident: `family_of`, `_check_full_attention`, or a generic "no rope_theta" message.
- Fix: in `rope_spec`, raise explicitly in each of these cases:
  - `rope_parameters` has a nested dict value;
  - it has any key outside `{rope_theta, rope_type, factor, original_max_position_embeddings, max_position_embeddings, attention_factor, beta_fast, beta_slow, mscale, mscale_all_dim, truncate, low_freq_factor, high_freq_factor, partial_rotary_factor, llama_4_scaling_beta}`;
  - the config has `no_rope_layers` or a non-empty `no_rope_layer_interval`.

**R5. GLM's stripped basis depends on `rope_interleave`.**
- The test variant with `rope_interleave=False` strips correctly (≤1.4e-7).
- Its content basis is a permutation of the True case's. A linear map absorbs that, but an identity-initialised map between a True model and a False model would not.
- Fix: in `MlaDsaAdapter.cache_spec_for`, put `rope_interleave` into the RopeSpec (or the ModelSpec) and require it to match across a source/receiver pair. Both pinned GLMs are True.

**R6. The tests miss wrong RoPE parameters.**
- The round-trip and identity-map contract tests strip and re-apply with the same codec at the same positions, so a wrong rotation cancels out.
- Fix: add the layer-0 position-shift test (0 vs. ≥20000) to `tests/contract/test_adapter_contract.py` for every tiny family. Add Llama-dynamic and Phi3-longrope configs that must raise.

**Other notes.** These are not bugs but should be written down:
- **Re-apply order:**
  - GQA casts to bf16 and then rotates in bf16, which matches HF and the old distill / map_fused.
  - GLM rotates in fp32 and then casts, which matches the old `glm5_map`. Its bf16 cache is therefore not bit-identical to HF's own bf16 write; this is intentional.
- **Future static Qwen yarn** (s = 1.1386) is handled correctly: the test matches bit for bit.

==== 4. Load-time self-check spec (add to every adapter after load) ====

Add `self._rope_selfcheck()` at the end of `GqaAdapter.load` and `MlaDsaAdapter.load`, and run it for every slot that has `rope.convention != "none"`.

1. **Static checks.** These cost nothing. With `rot = model.model.rotary_emb` (or `language_model.rotary_emb`):
   - `rot.inv_freq.dtype == torch.float32`;
   - `torch.equal(codec.inv_freq.cpu(), rot.inv_freq.cpu())`;
   - `abs(codec.scaling - float(rot.attention_scaling)) <= 1e-6`;
   - `getattr(rot, "rope_type", "default") in ALLOWED`;
   - `codec.rope.rotary_dim == 2 * rot.inv_freq.numel()`, unless this is the partial index slot, which must equal its configured width;
   - if `rot.inv_freq` is not on the codec's device, compare on CPU.
2. **Functional position-shift check.** This takes two 8-token forwards.
   - Pick 8 fixed token ids, e.g. the first 8 non-special ids of the tokenizer.
   - Prefill once at `position_ids = arange(8)` and once at `arange(P, P+8)`, with `P = max(original_max_position_embeddings or 0, context_max - 8)` and P a multiple of the stride. Use fresh caches, batch 1 and no padding.
   - Strip layer 0 for each slot with RoPE:
     - with the `to_slots(positions=...)` fix, pass the real positions;
     - otherwise call `codec.strip_slot` on the layer-0 keys at the true positions.
   - Require `max|a - b| / max|a| <= 2e-2` in bf16, or `1e-5` in fp32.
   - On failure, raise and put `codec.rope.describe()` and the error in the message.
   - This catches: a wrong convention, theta, `rotary_dim` or scaling; dynamic or longrope switching; norms applied after RoPE (which only real weights reveal); and custom rotary classes.
3. **Round-trip check.**
   - Require `from_slots(to_slots(cache), positions=arange(8), dtype=cache dtype)` to reproduce the layer-0 keys within 1e-2 in bf16.
   - This only catches plumbing errors, not wrong parameters.
4. **Provenance.**
   - Log `codec.rope.describe()` and `sha256(inv_freq.numpy().tobytes())[:12]` for each slot.
   - Store both models' values in capture, map and result records.

Files are in /home/xiaoqingsun004/kv_cache/tests:
- rope_audit/test_rope_audit.py — the suite
- golden/rope_audit/capture_old.py — regenerates the old-code goldens; run it with `tf4` and `tf5` (commands in its docstring)
- golden/rope_audit/old_tf4.safetensors and old_tf4.json — old-code goldens under transformers 4.57.3
- golden/rope_audit/old_tf5.safetensors and old_tf5.json — the same under 5.20.1

Code the fixes refer to is in /home/xiaoqingsun004/kv_cache/kvt/models:
- rope.py:41-80
- gqa.py:176, 396, 461-470, 726-738
- mla_dsa.py:265-282
- base.py:282-285