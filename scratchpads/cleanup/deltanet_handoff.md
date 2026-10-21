# DeltaNet hand-off: Qwen3.5 0.8B → 4B (Gated DeltaNet hybrid) for the new kvt

Written 2026-10-21 for the CodeOpt lead session, from the "DeltaNet / Qwen3.5" discussion session (2026-10-20/21).
Status: **architecture fully read from source + checkpoints; NOTHING measured yet** (no R², no mapping, no exactness
run — see §2). Nothing under `kvt/`, `configs/`, `tests/` was touched; no git was run.

---------------------------------------------------------------------------------------------------------------------
## 1. What we found

### 1.1 Sources (pinned)
| what | id / revision |
|---|---|
| A = `Qwen/Qwen3.5-0.8B` | `2fc06364715b967f1860aea9cf38778875588b17` |
| B = `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| (Base variants, if wanted) | `Qwen3.5-0.8B-Base` `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`, `Qwen3.5-4B-Base` `1001bb4d826a52d1f399e183466143f4da7b741b` |
| transformers source read | main @ `60f49549e0db78f022ee30aa1571d9ab6e4a15bf` (2026-10-20) and v5.20.1 (= our `uv.lock` pin); the Qwen3.5 code is identical up to cosmetic cache-accessor names. Line refs below: **M** = `src/transformers/models/qwen3_5/modeling_qwen3_5.py`, **C** = `src/transformers/cache_utils.py` (main @ 60f49549) |
| fla read | flash-linear-attention main @ `9d478facb282410dc150051d5f57205cd3812f31` (PyPI 0.5.2) |
| vLLM read | main @ `c6936455a97d9dd580551f24121177c223fe1ab3` (0.32.0) — only for its cache layout |

Base and post-trained repos of a size share a byte-identical `config.json`. Both public checkpoints are VLM-style
(`Qwen3_5ForConditionalGeneration`, text fields under `text_config`, weights under `model.language_model.*`, plus
`model.visual.*` and one MTP layer `mtp.*`). Text-only: `Qwen3_5ForCausalLM.from_pretrained(repo)` drops `^mtp.*` and
`^model.visual.*` and strips the `language_model` prefix (M:1662-1677, `conversion_mapping.py:1151`) — read, **not run**.
MTP is never used by HF inference.

### 1.2 Layer layout of the pair
`layer_types` = (L, L, L, F) repeated (`full_attention_interval=4`): **full attention at layers 3, 7, 11, …**; the last
layer is always F.

| | 0.8B (A) | 4B (B) |
|---|---|---|
| layers (DeltaNet L / full-attn F) | 24 (18 L / 6 F: 3,7,11,15,19,23) | 32 (24 L / 8 F: 3,7,…,31) |
| hidden | 1024 | 2560 |
| DeltaNet key heads Hk × dk | 16 × 128 | 16 × 128 |
| DeltaNet value heads Hv × dv | 16 × 128 | **32** × 128 (each key head serves 2 value heads) |
| `in_proj_qkv` width = conv_dim = q + k + v | 2048 + 2048 + 2048 = 6144 | 2048 + 2048 + 4096 = 8192 |
| `in_proj_a` / `in_proj_b` | 16 / 16 | 32 / 32 |
| full attn Q heads / KV heads × head_dim | 8 / 2 × 256 | 16 / 4 × 256 |
| per-token full-attn KV width (K+V, one layer) | 2·2·256 = 1024 | 2·4·256 = 2048 |
| dense MLP inter | 3584 | 9216 |
| tied embeddings | yes | yes |
| vocab (padded) | 248,320 | 248,320 |

Shared: `rms_norm_eps` 1e-6, `linear_conv_kernel_dim` 4, partial RoPE 0.25 (64 of 256 dims), θ = 1e7,
`mrope_section` [11,11,10] interleaved (reduces **exactly** to 1-D RoPE for text: all 3 position rows equal),
`mamba_ssm_dtype` float32, max_position 262,144.

**Tokenizer**: identical across all post-trained Qwen3.5 sizes (tokenizer.json sha256 `5f9e4d49…cb42`); the Base
tokenizer differs only by 4 missing added tokens (`<tool_response>`, `</tool_response>`, `<think>`, `</think>`). So
0.8B → 4B is token-aligned (use both post-trained or both Base). **Qwen3 → Qwen3.5 is NOT** (new 248k vocab, ids
coincide only for 0..279, different pre-tokenizer regex).
**Chat template trap**: 0.8B/2B default to **non-thinking** (gen prompt adds `<think>\n\n</think>\n\n`), 4B+ default to
**thinking** (adds `<think>\n`). Always pass `enable_thinking` explicitly and identically on both sides.

### 1.3 Decoder block (M:848-901)
Pre-norm: `x = x + mixer(input_layernorm(x)); x = x + mlp(post_attention_layernorm(x))`; final `model.norm`.
`Qwen3_5RMSNorm` is **zero-centred**: `(x·rsqrt(mean x² + eps)) · (1 + w)` in fp32, cast back (M:828-846). Used for
input/post-attn/final norms and q_norm/k_norm. (Checkpoint values confirm: decoder norm weights ≈ 0-centred.)

### 1.4 Gated DeltaNet layer (`Qwen3_5GatedDeltaNet`, M:490-650), from the normalized input h_t
0. Padding: `h = h · mask[:, :, None]` (M:543, 223-232).
1. Four **bias-free, separate** projections (unlike Qwen3-Next's fused/interleaved `in_proj_qkvz`/`in_proj_ba`):
   `mixed_qkv = in_proj_qkv(h)` = flat **[q (Hk·dk) | k (Hk·dk) | v (Hv·dv)]**, head-major; `z = in_proj_z(h)`
   (Hv·dv, output gate only, **not convolved**); `a = in_proj_a(h)` [Hv]; `b = in_proj_b(h)` [Hv] (M:536-561).
2. Depthwise causal conv1d, kernel 4, **no bias**, over all of q|k|v: `out[c,t] = Σ_j w[c,j]·x[c,t−3+j]`
   (zero left-pad), then **SiLU** (M:507-514, 256-277).
3. Split q, k → [Hk, dk], v → [Hv, dv] (M:591-604).
4. Gates (M:605-607): `beta = sigmoid(b)` (model dtype, **no 2× scaling**);
   `g = −exp(A_log.float()) · softplus(a.float() + dt_bias)` (fp32, log-decay ≤ 0; α = e^g).
5. `q, k = repeat_interleave(Hv // Hk, dim=heads)` — after conv+SiLU (M:608-610). (4B: ratio 2; 0.8B: ratio 1.)
6. Recurrence (M:612-638), `use_qk_l2norm_in_kernel=True`; inside: cast fp32, `k ← k / sqrt(Σk² + 1e-6)` (same for q),
   q scaled by dk^−½. Torch recurrent form (M:424-487), state **S [B, Hv, dk, dv] fp32**:
   ```
   S = S · exp(g_t)                 # decay first
   delta = (v_t − Sᵀ k_t) · beta_t  # read with decayed state
   S = S + k_t ⊗ delta              # write
   o_t = Sᵀ q_t                     # read after update
   ```
   i.e. `S_t = (I − β_t k_t k_tᵀ)(e^{g_t} S_{t−1}) + β_t k_t v_tᵀ`, k_t unit norm. The chunked torch path (chunk 64,
   M:287-421) and fla's `chunk_gated_delta_rule` compute the same thing (fla state layout [N, HV, K, V] fp32; g in
   natural log; chunk kernel has a backward, `fused_recurrent` does not).
7. Output: `Qwen3_5RMSNormGated` per head over dv: `(o·rsqrt(mean o² + eps)) · w · silu(z)` — **plain w (≈1), not
   1+w**, norm before gate (M:204-220); then `out_proj`.

### 1.5 What the GDN cache holds (C:1054-1134, M:563-588, 640-641) — "the stored state"
* `conv_states[l]`: **[B, conv_dim, 4]**, model dtype = the last 4 **pre-conv, pre-SiLU `in_proj_qkv` outputs**
  verbatim (left-zero-padded if L < 4). No z, a, b. On decode only the last 3 columns + the new token are used.
* `recurrent_states[l]`: **S [B, Hv, dk, dv] fp32** after the last prefix token.
* Nothing else from the prefix is ever read again by a GDN layer. (vLLM: conv state 3 columns, S stored V-first
  [Hv, dv, dk] fp32.)
* Injecting: `cache.update_conv_state(cols4, layer_idx, ...)` (sets `has_previous_state`) +
  `cache.update_recurrent_state(S, layer_idx)`; positions come from `get_seq_length()` (= the attention layers), so the
  full-attn KV must be populated too.
* Padding: left padding is harmless (h = 0 ⇒ k = 0, update 0, state stays 0). **Right padding decays S** (inferred).
* Full-attention layers (M:736-808): `q_proj` → per-head **interleaved [q_h | gate_h]** (2·hd per head);
  `q_norm`/`k_norm` zero-centred per head; NeoX partial RoPE on **dims 0..63** of 256; KV cache = post-k_norm,
  post-RoPE K and raw V `[B, Hkv, L, 256]`; output `· sigmoid(gate)` then `o_proj`; scale hd^−½.

### 1.6 "kvab" precisely
Per B GDN layer t and token i, the minimal per-token set that rebuilds B's cache exactly with B's own code:
* **k_pre, v_pre** = the k and v blocks of `in_proj_qkv(h_i)` (pre-conv, pre-SiLU), all tokens;
* **q_pre** = the q block — needed **only for the last 3 tokens** (conv state); not needed for S;
* **a_pre** = `in_proj_a(h_i)`, **b_pre** = `in_proj_b(h_i)` (pre-activation), all tokens.
All are **exactly linear in h_i, per token, no bias, no time mixing**. Everything after (conv over 4 tokens, SiLU,
head repeat, L2 norm, sigmoid, softplus/exp, the scan) is fixed B code with B's own weights (`conv1d.weight`,
`A_log`, `dt_bias`). z is not needed for any cache ingredient.

---------------------------------------------------------------------------------------------------------------------
## 2. Numbers measured
**None.** A CPU exactness check (Qwen3.5-0.8B: capture per-token kvab, rebuild conv + S in pure torch, compare to the
model's cache and the next-16-token logits; 1% noise sensitivity per slot; α / memory-horizon stats) was launched but
did not finish before the session moved hosts; it produced no results. Treat every claim above as "read from code",
not "verified by running".

---------------------------------------------------------------------------------------------------------------------
## 3. Where things live
* No code, branch or commit in kv_cache. This file is the only artifact on this VM.
* The fetched sources / configs / safetensors headers and the two audit reports were in the old ORCD job scratch
  (`/home/xqsun/.claude/jobs/f0478875/tmp/{src_audit,hub_audit,hub_scripts}` on the Engaging login node), likely
  cleaned up. Everything needed is reproduced in §1; the revisions in §1.1 let anyone re-fetch.

---------------------------------------------------------------------------------------------------------------------
## 4. Recommended design

### 4.1 Map per-token kvab, not S
* **Why not S**: S targets are huge (4B: 32·128·128 per layer), one per prefix, highly correlated; per-token targets
  give a row per captured token and a well-conditioned ridge, exactly like K/V. And the scan is differentiable (fla
  chunk kernel), so stage-2 KL trains through the real state and can correct compounding error stage 1 can't see.
* **Cheap S baseline** worth one row: `S_B ≈ M_v S_A M_kᵀ` per head (exact only if gates match and k-norm / erase terms
  commute — they don't), O(1) in length.

### 4.2 How B consumes a mapped prefix (the `from_slots` of a hybrid adapter)
Per B GDN layer, independently of every other layer (no depth-sequential dependence — this is where the time goes):
mapped `[q_pre|k_pre|v_pre]` → conv state = last 4 columns → B's conv1d → SiLU → split / repeat → β = sigmoid(b_pre),
g = −exp(A_log)·softplus(a_pre + dt_bias) → chunked gated delta rule from S = 0 (L2 norm in kernel) → S (fp32) →
`update_conv_state` + `update_recurrent_state`. Full-attn layers: mapped RoPE-free post-k_norm K (re-apply B's partial
RoPE on dims 0..63, θ 1e7) and V, as in the GQA path. q_pre only matters for the last 3 positions — either map q for
all tokens (wasteful) or a separate q map applied to the last 3 tokens only.

### 4.3 kvt interface notes (read-only, current checkout)
* `kvt/models/base.py:80` already has `SlotKind = "state"`, but `routing()` forces state slots to read only state slots
  (`base.py:507`) — that is S→S mapping, the opposite of this design. Model the GDN ingredients as ordinary per-token
  **token** slots (`k_pre`, `v_pre`, `a`, `b`, and a last-3-tokens `q_pre`) on the GDN layer subset, and let the
  receiver's `from_slots` fold them into S.
* `to_slots(cache)` (`base.py:367`) reads features out of the native cache — a hybrid source cache holds only S, so the
  source adapter needs a recording prefill (hooks on `in_proj_qkv/a/b`) for both stage-1 capture (stride 16 is fine:
  targets are pointwise) and inference (at 32k that is KV-cache-sized memory; stream layer-by-layer if needed).
* Routes: GDN targets ← A's GDN slots, attention targets ← A's attention slots (a feature group must share one layer
  set). `relative_depth_band` (`kvt/methods/ridge.py:90`) then runs 18 → 24 (GDN) and 6 → 8 (attention).
* Decode engines: the adapter owns its `DecodeState`; a hybrid one holds fixed-size S + conv state per row plus KV
  for the 8 attention layers. Left-pad only; pass explicit `position_ids` (the text model's default ignores padding).
* `uv.lock` pins transformers 5.20.1 and has **no flash-linear-attention / causal-conv1d**: HF then runs the slow
  pure-torch GDN paths (and raises on `cu_seqlens`). Any timing needs fla on the pod; fla l2-norms q/k in bf16 vs the
  torch path's fp32, so fla-vs-torch numbers differ slightly.

### 4.4 Cost — the one thing that can kill the speedup (FLOP estimates, not measured)
* The fold itself is cheap: chunked scan ≈ 3 MFLOP/token/layer for 4B (Hv 32, 128×128), × 24 layers ≈ 0.08
  GFLOP/token vs B's prefill ≈ 2 × 3.4 B non-embedding ≈ 7 GFLOP/token (~1%; wall share higher since scans are less
  GEMM-efficient). All 24 folds run in parallel across layers.
* **The map is the risk.** GDN per-token targets are wide: 4B per GDN layer k+v+a+b = 2048 + 4096 + 64 = 6208 (vs
  Qwen3-8B K+V = 2048 per layer). A dense band map from A's kvab (0.8B: 4128 per layer) at ν = 8 is
  8·4128·6208 ≈ 205 M MAC per token per layer × 24 ≈ **10 GFLOP/token — more than B's own prefill.**
* **Exact factorisation, no stage-1 loss**: every kvab target is `W_B · h_B`. Ridge on Y = H·W_Bᵀ with the same rows
  and λ gives `W_B · (ridge for H)` exactly, so predict B's normalized layer input h_B (2560) and apply B's own
  `in_proj_qkv/a/b` (≈ 16 M MAC/layer). Likewise A's normalized layer input h_A (1024) spans every A projection, so
  it is a smaller and at-least-as-expressive feature than A's pre-conv kvab (not true for A's post-k_norm keys).
  h_A → h_B → W_B at ν = 2 ≈ (2·1024·2560 + 16 M) × 24 ≈ 1 GFLOP/token; with A's prefill (~1 GFLOP) and the fold,
  ≈ 2–3.5 GFLOP vs ~7 ⇒ roughly **2–3× on prefill FLOPs** for ν 2–8 (before attention's quadratic term, which the
  mapped path skips entirely in B). Changing features/targets to h is a design change — run it as its own one-knob arm,
  not mixed into the first linearity test.

### 4.5 Stage-1 "linear predictability" experiment (what to compute)
Same docs / context / stride / λ / ν as the Qwen3 ladder; one knob at a time.
0. **Exactness gate (CPU or GPU smoke)**: from B's TRUE captured kvab, rebuild conv state + S and match B's native cache
   (fp32 tolerance) and the next-token logits after a short continuation. Also strip/re-apply partial RoPE on the 8
   attention layers.
1. **Per-slot held-out R²** (centred and uncentred) and NRMSE for B's k_pre, v_pre, a_pre, b_pre (q_pre for
   completeness) per layer — plus B's attention K (RoPE-free, post-k_norm) and V. Report R² on its own terms. If a
   Qwen3 1.7B → 8B K/V reference is wanted, **measure it fresh in the same run/settings — do not cite
   `reports/1015_why_long_output.md`** (the user says it is outdated).
2. **Derived diagnostics** that R² hides: cosine of post-SiLU-L2-normed k; per-head **mean error (bias) and RMS of
   log α = g** (bias compounds as ~exp(L·ε) for α ≈ 1 heads); β error; α distribution / memory horizon 1/(1−α) per head.
3. **State-level**: rebuild S from mapped kvab with ONE slot mapped at a time (others true), then all: relative
   Frobenius error of S at lengths 1k / 4k / 16k / 32k (error growth with length), and readout error
   ‖Sᵀq − S_trueᵀq‖ / ‖S_trueᵀq‖ for B's real next-token q.
4. **NLL of token L−1** (canonical selection metric) for: all mapped; oracle S + mapped attention KV; mapped S + oracle
   attention KV; zero-S floor (attention KV only); optional S-sandwich baseline.

---------------------------------------------------------------------------------------------------------------------
## 5. Open questions / risks
* **Decay bias** at 32k on long-memory heads (α ≈ 1): may need a per-head intercept for a_pre (like GLM's index
  intercept) or a direct log-α loss; stage 2 must backprop through the chunk kernel (fla has it; torch fallback is
  slow).
* **k is direction-only** after L2 norm; ridge minimises pre-norm error — check the post-norm cosine.
* **Map cost** (§4.4): dense kvab→kvab bands can exceed B's prefill; decide factorisation/ν before timing.
* **Recording-cache memory** at inference (per-token source features until the map is applied).
* Unverified by running: (1+w) vs w norm forms (read in code and consistent with checkpoint values, not executed);
  whether HF keeps `A_log` / `linear_attn.norm.weight` in fp32 under `dtype=bf16`; text-only loading via
  `Qwen3_5ForCausalLM`; fla-vs-torch numeric gap; right-padding behaviour.
* Thinking-default mismatch between 0.8B and 4B (§1.2) for every chat-wrapped prompt and stage-2 policy.
* MTP layer exists in checkpoints, unused by HF; ignore unless serving with speculative decoding.
