# Qwen3.5 (Gated DeltaNet hybrid) mapper: plan (branch `qwen35-mapper`)

Pair: A = `Qwen/Qwen3.5-0.8B` @2fc06364715b967f1860aea9cf38778875588b17, B = `Qwen/Qwen3.5-4B`
@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a (post-trained; identical tokenizers). Architecture facts:
`scratchpads/cleanup/deltanet_handoff.md` (read from transformers 5.20.1 = our pin; confirmed on the pod: same code paths).
Pod: 1x H200 root@31.24.80.26 -p 11676 (this branch only), venv /root/kvc/.venv + flash-linear-attention 0.5.2
(branch-only, NOT in uv.lock), weights in /dev/shm/hf-hub.

## Layout and routing (user, 2026-10-21)
Blocks of 4 = (DeltaNet, DeltaNet, DeltaNet, full attention). A: 24 layers = 6 blocks (18 L + 6 F: F at 3,7,..,23);
B: 32 layers = 8 blocks (24 L + 8 F: F at 3,7,..,31). Same 1:3 ratio, different layers.
* Type-matched routing: B full-attention layers read only A full-attention layers; B DeltaNet layers read only A
  DeltaNet layers.
* ONE knob nu = band width in BLOCKS (1..6): an attention target reads the nu nearest A attention layers, a DeltaNet
  target the 3*nu nearest A DeltaNet layers, nearest by relative depth WITHIN the layer type (position among that type's
  layers: c = p*(S_type-1)/(T_type-1)). Pure-attention models (Qwen3 etc.): block = layer, so nu and every band are
  unchanged (bands/keys of existing pairs must not move: test).

## Slots
* Full-attention layers: `k` (post-k_norm, partial-RoPE-stripped on dims 0..63, theta 1e7, half-split / NeoX on the
  rotary dims) and `v`, width n_kv*256 (A 2 heads, B 4 heads), exactly like the GQA adapter.
* DeltaNet layers (per token, pre-conv, pre-activation, all exactly linear in the layer's normalized input h):
  `k_pre` (Hk*dk = 2048), `v_pre` (Hv*dv: A 2048, B 4096), `a` (Hv: A 16, B 32), `b` (Hv). `q_pre` (2048) is needed only
  for the last 3 tokens (conv state): map it with its own slot but only the last 3 positions are consumed (first cut:
  capture/map it for all tokens, measure cost later).
* Routes (same kind): k<-k, v<-v; DeltaNet targets q_pre / k_pre / v_pre / a / b <- `h` (2026-10-21, SLOT_SCHEME
  `qwen3_5-fp32strip-preconv-hfeat-v2`): `h` = a FEATURE slot (`mapped=False`, never a target) on every DeltaNet layer =
  the normalized layer input as in_proj_qkv sees it (A 1024, B 2560). v1 routed kvab <- kvab: A's 2048-wide
  pre-projections are rank <= 1024 images of h, so the band Gram was singular (Cholesky failed on all 72 pre-projection
  solves, held-out NRMSE 3-155). Feature groups must share a layer set: k and v on the attention layers, h on the DeltaNet
  layers.

## Adapter `qwen3_5` (kvt/models/qwen3_5.py; registry kind "qwen3_5")
* load: text-only `Qwen3_5ForCausalLM` from the VLM checkpoint (drops model.visual.* / mtp.*), bf16, fla kernels.
* capture_slots / to_slots: a recording prefill (forward hooks on in_proj_qkv / in_proj_a / in_proj_b of every DeltaNet
  layer; attention K/V from the cache like GQA), every stride-th column.
* from_slots (receiver): per DeltaNet layer independently: [q_pre|k_pre|v_pre] -> conv state = last 4 columns ->
  B's conv1d -> SiLU -> split / repeat k (Hv/Hk) -> beta = sigmoid(b), g = -exp(A_log)*softplus(a + dt_bias) ->
  chunked gated delta rule from S = 0 with in-kernel L2 norm -> S (fp32) -> cache.update_conv_state(cols, i) +
  cache.update_recurrent_state(S, i). Attention layers: re-apply B's partial RoPE, set K/V. Positions from the
  attention layers. Left padding only.
* Decode: plain HF generate path first (no paged engine for the hybrid yet).

## Validation gates
0. Exactness: B's TRUE captured slots -> from_slots -> cache equals B's native prefill cache (conv state bitwise /
   S within fp32 tolerance) and the next 16 greedy tokens / logits match. RoPE strip/re-apply round trip on attention.
1. Stage-1 linear predictability, 0.8B -> 4B, same docs / stride 16 / lambda 0.01 / uncentered as the Qwen ladder,
   nu sweep 1..6 blocks: per-slot held-out R^2 (centred + uncentred) and NRMSE per layer; derived: post-SiLU-L2 k cosine,
   per-head bias / RMS of g = log alpha, beta error, alpha distribution; state level: rebuilt-S relative Frobenius error vs
   length (1k / 4k / 16k / 32k) and readout error; NLL of token L-1 for all-mapped, oracle-S + mapped-attention,
   mapped-S + oracle-attention, zero-S floor. NO Qwen3 run on this branch (user): compare against the
   running ladder's qwen3-1.7b -> qwen3-8b stage-1 outputs (same settings; read its fit / NRMSE / NLL records, read-only).
2. Then (if learnable) a preliminary stage-2 run + quality / deveval screen.

## Not in scope here
kvt/ on lily (the other session owns it). Everything lives on this branch; nothing writes /workspace/kvt.
