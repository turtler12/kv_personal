"""Absorbed-MLA decode for GLM-5.3 (``glm_moe_dsa``; 1018): decode steps attend over the compressed cache directly.

transformers' GlmMoeDsaAttention re-expands the WHOLE cache at every step (``expand_kv``: kv_b_proj over [B, T, 512]
-> per-head keys / values [B, 64, T, 192 + 256]), so a decode step costs O(B * T * 64 * 448) multiply-adds and
[B, 64, T, 448] bf16 of transient memory per layer. With W = kv_b_proj's weight split per head into W_uk [192, 512] and
W_uv [256, 512], the same attention is

    score_h(t) = scaling * ((W_uk_h^T q_nope_h) . c_t + q_rot_h . k_rot_t)      (c_t = the cached latent, 512)
    out_h      = W_uv_h (sum_t p_h(t) c_t)

-- the absorbed form (DeepSeek-V2 / vLLM MLA decode): queries are mapped into the latent space once per step and the
attention runs over [B, T, 512 + 64]. The DSA indexer runs unchanged (same top-k, same mask).

Precision: kv_b_proj is FP8 with DYNAMIC activation quantisation (per token, per 128-dim group, e4m3, scale =
amax / 448). The expanded path therefore sees ``fq(c_t)``, not c_t; :func:`fake_quant` applies the same quantise-
dequantise to the cached latents so the absorbed scores / values reproduce the kernel's inputs, with W dequantised
blockwise (kvt.fp8_grad.dequant_fp8_block). What remains is accumulation order (float tolerance). Prefill (more than
one query) keeps the transformers path. ``KVT_GLM5_ABSORB=0`` disables the patch.
"""

from __future__ import annotations

import os
import types
from typing import Any

FP8_MAX = 448.0


def fake_quant(x: Any, group: int = 128) -> Any:
    """Per-row, per-``group`` e4m3 quantise-dequantise with scale = amax / 448 (the dynamic activation quantisation of
    the fine-grained FP8 linear); returns float32."""
    import torch

    shape = x.shape
    g = x.reshape(*shape[:-1], shape[-1] // group, group).to(torch.float32)
    s = (g.abs().amax(-1, keepdim=True) / FP8_MAX).clamp_min(1e-12)
    return ((g / s).to(torch.float8_e4m3fn).to(torch.float32) * s).reshape(shape)


def _absorb_weights(attn: Any) -> tuple[Any, Any, bool]:
    """(W_uk [H, 192, 512], W_uv [H, 256, 512]) float32 on the layer's device (cached on the module), and whether
    kv_b_proj is FP8 (then the latents are fake-quantised)."""
    cached = attn.__dict__.get("_kvt_absorb")
    if cached is not None:
        return cached
    import torch

    from .fp8_grad import dequant_fp8_block

    lin = attn.kv_b_proj
    w = lin.weight
    fp8 = w.element_size() == 1
    if fp8:
        w = dequant_fp8_block(w, lin.weight_scale_inv, getattr(lin, "block_size", None))
    w = w.to(torch.float32).reshape(attn.num_heads, attn.qk_nope_head_dim + attn.v_head_dim, attn.kv_lora_rank)
    out = (w[:, : attn.qk_nope_head_dim].contiguous(), w[:, attn.qk_nope_head_dim:].contiguous(), fp8)
    attn.__dict__["_kvt_absorb"] = out
    return out


def absorbed_forward(self: Any, hidden_states: Any, position_embeddings: Any, attention_mask: Any,
                     past_key_values: Any = None, position_ids: Any = None, prev_topk_indices: Any = None,
                     **kwargs: Any) -> tuple[Any, Any, Any]:
    """GlmMoeDsaAttention.forward for decode steps (one query per row, a cache present) in the absorbed form; any
    other call goes to the original forward (``self._kvt_orig_forward``)."""
    import torch

    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import apply_rotary_pos_emb_interleave

    if (hidden_states.shape[1] != 1 or past_key_values is None or os.environ.get("KVT_GLM5_ABSORB", "1") == "0"
            or attention_mask is None or attention_mask.dtype != torch.bool):
        return self._kvt_orig_forward(hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values,
                                      position_ids=position_ids, prev_topk_indices=prev_topk_indices, **kwargs)
    bsz, seq = hidden_states.shape[:-1]
    q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
    q_states = self.q_b_proj(q_resid).view(bsz, seq, -1, self.qk_head_dim).transpose(1, 2)
    q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
    compressed = self.kv_a_proj_with_mqa(hidden_states)
    kv_pass, k_rot = torch.split(compressed, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
    k_pass = self.kv_a_layernorm(kv_pass).view(bsz, 1, seq, self.kv_lora_rank)
    k_rot = k_rot.view(bsz, 1, seq, self.qk_rope_head_dim)
    cos, sin = position_embeddings
    q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)
    k_pass, k_rot = past_key_values.update(k_pass, k_rot, self.layer_idx)  # [B, 1, T, 512], [B, 1, T, 64]

    if self.indexer is not None:
        topk = self.indexer(hidden_states, q_resid, position_embeddings, attention_mask[:, 0, :, :], position_ids,
                            past_key_values=past_key_values)
    else:
        if prev_topk_indices is None:
            raise ValueError("Shared DSA layers require top-k indices from a previous full indexer layer.")
        topk = prev_topk_indices
    T = k_pass.shape[2]
    selected = torch.zeros((bsz, seq, T), dtype=torch.bool, device=k_pass.device).scatter(-1, topk.long(), True)
    mask = attention_mask[:, 0, :, :T] & selected  # [B, 1, T] (True = attend)

    w_uk, w_uv, fp8 = _absorb_weights(self)
    lat = k_pass[:, 0]  # [B, T, 512]
    lat = fake_quant(lat) if fp8 else lat.to(torch.float32)
    q_lat = torch.einsum("bhd,hdc->bhc", q_pass[:, :, 0].to(torch.float32), w_uk)  # [B, H, 512]
    scores = torch.einsum("bhc,btc->bht", q_lat, lat)
    scores = scores + torch.einsum("bhr,btr->bht", q_rot[:, :, 0].to(torch.float32), k_rot[:, 0].to(torch.float32))
    scores = (scores * self.scaling).masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    ctx = torch.einsum("bht,btc->bhc", probs, lat)  # [B, H, 512]
    out = torch.einsum("bhc,hvc->bhv", ctx, w_uv).to(hidden_states.dtype)  # [B, H, 256]
    out = self.o_proj(out.reshape(bsz, seq, -1))
    return out, None, topk


def install_absorbed_decode(model: Any) -> int:
    """Patch every GlmMoeDsaAttention of ``model`` (idempotent); returns the number of layers patched."""
    n = 0
    for m in model.modules():
        if type(m).__name__ == "GlmMoeDsaAttention" and "_kvt_orig_forward" not in m.__dict__:
            m._kvt_orig_forward = m.forward
            m.forward = types.MethodType(absorbed_forward, m)
            n += 1
    return n
