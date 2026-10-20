"""Absorbed-MLA attention over the compressed cache (GLM-4.7-Flash ``glm4_moe_lite``, GLM-5.3 ``glm_moe_dsa``).

transformers' MLA attention re-expands the WHOLE cache at every step (``expand_kv``: ``kv_b_proj`` over [B, T, 512]
-> per-head keys / values [B, H, T, 192 + 256]), so one decode step costs O(B * T * H * 448) multiply-adds and
[B, H, T, 448] of transient memory per layer. With ``kv_b_proj``'s weight split per head into W_uk [nope, 512] and
W_uv [v, 512], the same attention is

    score_h(t) = scaling * ((W_uk_h^T q_nope_h) . c_t + q_rot_h . k_rot_t)      (c_t = the cached latent)
    out_h      = W_uv_h (sum_t p_h(t) c_t)

-- the absorbed form (DeepSeek-V2 / vLLM MLA decode): queries are mapped into the latent space once per step and the
attention runs over [B, T, 512 + 64]. The DSA indexer runs unchanged (same top-k, same mask).

Precision: an FP8 ``kv_b_proj`` quantises its activations DYNAMICALLY (per token, per 128-dim group, e4m3, scale =
amax / 448), so the expanded path sees ``fq(c_t)``, not c_t; :func:`fake_quant` applies the same quantise-dequantise
to the cached latents, with W dequantised blockwise (``kvt.models.fp8_grad.dequant_fp8_block``). The scores, softmax
and context run in float32; what remains is accumulation order (float tolerance vs the expanded path).

Use: :func:`install_absorbed_decode` patches every MLA attention module of a model, but the absorbed form only runs
for one-query calls on a cache that opts in (``kvt_absorb = True``: the static decode state of
``kvt.models.mla_dsa``); every other call (prefill, stage-2 forwards, plain DynamicCache decode) takes the
transformers path unchanged. Ported from the old ``kvt/glm5_absorb.py`` (which patched GLM-5.3 only); here both GLM
families use it because the math is the same MLA (judgment call, recorded in the agent report).
"""

from __future__ import annotations

import sys
import types
from typing import Any

import torch
from torch import Tensor, nn

FP8_MAX = 448.0
"""Largest finite float8 e4m3fn magnitude: the dynamic activation scale is amax / FP8_MAX (a true constant)."""


def fake_quant(x: Tensor, group: int = 128) -> Tensor:
    """Per-row, per-``group`` e4m3 quantise-dequantise with scale = amax / 448 (the dynamic activation quantisation
    of the fine-grained FP8 linear); returns float32."""
    shape = x.shape
    g = x.reshape(*shape[:-1], shape[-1] // group, group).to(torch.float32)
    s = (g.abs().amax(-1, keepdim=True) / FP8_MAX).clamp_min(1e-12)
    return ((g / s).to(torch.float8_e4m3fn).to(torch.float32) * s).reshape(shape)


def is_mla_attention(m: nn.Module) -> bool:
    """A transformers MLA attention module (compressed latent cache: ``kv_a_proj_with_mqa`` + ``kv_b_proj``)."""
    return hasattr(m, "kv_b_proj") and hasattr(m, "kv_a_proj_with_mqa") and hasattr(m, "kv_lora_rank")


def absorb_weights(attn: nn.Module) -> tuple[Tensor, Tensor, bool]:
    """(W_uk [H, nope, C], W_uv [H, v, C]) float32 on the layer's device (cached on the module), and whether
    ``kv_b_proj`` is FP8 (then the latents are fake-quantised before use)."""
    cached = attn.__dict__.get("_kvt_absorb")
    if cached is not None:
        return cached
    from kvt.models.fp8_grad import dequant_fp8_block

    lin = attn.kv_b_proj
    w = lin.weight
    fp8 = w.element_size() == 1
    if fp8:
        w = dequant_fp8_block(w, lin.weight_scale_inv, getattr(lin, "block_size", None))
    w = w.detach().to(torch.float32).reshape(attn.num_heads, attn.qk_nope_head_dim + attn.v_head_dim,
                                             attn.kv_lora_rank)
    out = (w[:, : attn.qk_nope_head_dim].contiguous(), w[:, attn.qk_nope_head_dim:].contiguous(), fp8)
    attn.__dict__["_kvt_absorb"] = out
    return out


def rotate(attn: nn.Module, q_rot: Tensor, k_rot: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    """The attention module's own RoPE of (queries [B, H, S, r], keys [B, 1, S, r]): interleaved or not per the
    model type's rule (:func:`kvt.models.mla_dsa.rope_interleave`, the same rule the slots' RopeSpec records)."""
    from kvt.models.mla_dsa import rope_interleave

    mod = sys.modules[type(attn).__module__]
    fn = mod.apply_rotary_pos_emb_interleave if rope_interleave(attn.config) else mod.apply_rotary_pos_emb
    return fn(q_rot, k_rot, cos, sin)


def queries(attn: nn.Module, hidden: Tensor) -> tuple[Tensor | None, Tensor, Tensor]:
    """(q_resid [B, S, q_lora] or None, q_pass [B, H, S, nope], q_rot [B, H, S, r] before RoPE) as the module
    computes them."""
    bsz, seq = hidden.shape[:-1]
    if getattr(attn, "q_lora_rank", None) is None:
        q_resid, q_states = None, attn.q_proj(hidden)
    else:
        q_resid = attn.q_a_layernorm(attn.q_a_proj(hidden))
        q_states = attn.q_b_proj(q_resid)
    q_states = q_states.view(bsz, seq, -1, attn.qk_head_dim).transpose(1, 2)
    q_pass, q_rot = torch.split(q_states, [attn.qk_nope_head_dim, attn.qk_rope_head_dim], dim=-1)
    return q_resid, q_pass, q_rot


def latent_scores(attn: nn.Module, q_pass: Tensor, q_rot: Tensor, latent: Tensor, rope_k: Tensor
                  ) -> tuple[Tensor, Tensor]:
    """Absorbed attention logits: (scores [B, H, S, T] float32 incl. ``attn.scaling``, the float32 latents used
    [B, T, C]) for queries ``q_pass`` / RoPE'd ``q_rot`` [B, H, S, .] over the cache ``latent`` [B, T, C] and
    RoPE'd ``rope_k`` [B, T, r]."""
    w_uk, _w_uv, fp8 = absorb_weights(attn)
    lat = fake_quant(latent) if fp8 else latent.to(torch.float32)
    q_lat = torch.einsum("bhsd,hdc->bhsc", q_pass.to(torch.float32), w_uk)
    scores = torch.einsum("bhsc,btc->bhst", q_lat, lat)
    scores = scores + torch.einsum("bhsr,btr->bhst", q_rot.to(torch.float32), rope_k.to(torch.float32))
    return scores * attn.scaling, lat


def absorbed_attention(attn: nn.Module, q_pass: Tensor, q_rot: Tensor, latent: Tensor, rope_k: Tensor,
                       mask: Tensor, out_dtype: torch.dtype) -> Tensor:
    """Attention output after ``o_proj`` [B, S, d_model] in the absorbed form. ``mask`` [B, S, T] bool (True =
    attend) over the cache ``latent`` [B, T, C] / ``rope_k`` [B, T, r]."""
    bsz, _, seq, _ = q_pass.shape
    _w_uk, w_uv, _fp8 = absorb_weights(attn)
    scores, lat = latent_scores(attn, q_pass, q_rot, latent, rope_k)
    probs = torch.softmax(scores.masked_fill(~mask[:, None], float("-inf")), dim=-1)
    ctx = torch.einsum("bhst,btc->bhsc", probs, lat)
    out = torch.einsum("bhsc,hvc->bshv", ctx, w_uv).to(out_dtype)
    return attn.o_proj(out.reshape(bsz, seq, -1))


def absorbed_forward(self: nn.Module, hidden_states: Tensor, position_embeddings: tuple[Tensor, Tensor],
                     attention_mask: Tensor | None, past_key_values: Any = None, **kwargs: Any) -> tuple[Any, ...]:
    """The MLA attention forward for one-query calls on an opted-in cache (``past_key_values.kvt_absorb``) with a
    bool 4-D mask, in the absorbed form; every other call goes to the module's original forward. Returns what the
    original returns: (out, None, topk) on GLM-5.3, (out, None) on GLM-4.7-Flash."""
    if (hidden_states.shape[1] != 1 or not getattr(past_key_values, "kvt_absorb", False) or attention_mask is None
            or attention_mask.dtype != torch.bool):
        return self._kvt_orig_forward(hidden_states, position_embeddings, attention_mask,
                                      past_key_values=past_key_values, **kwargs)
    bsz, seq = hidden_states.shape[:-1]
    q_resid, q_pass, q_rot = queries(self, hidden_states)
    compressed = self.kv_a_proj_with_mqa(hidden_states)
    kv_pass, k_rot = torch.split(compressed, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
    k_pass = self.kv_a_layernorm(kv_pass).view(bsz, 1, seq, self.kv_lora_rank)
    k_rot = k_rot.view(bsz, 1, seq, self.qk_rope_head_dim)
    cos, sin = position_embeddings
    q_rot, k_rot = rotate(self, q_rot, k_rot, cos, sin)
    k_pass, k_rot = past_key_values.update(k_pass, k_rot, self.layer_idx)   # [B, 1, T, C], [B, 1, T, r]
    T = k_pass.shape[2]
    mask = attention_mask[:, 0, :, :T]
    dsa = hasattr(self, "skip_topk")
    topk = None
    if dsa:
        if self.indexer is not None:
            topk = self.indexer(hidden_states, q_resid, position_embeddings, attention_mask[:, 0, :, :],
                                kwargs.get("position_ids"), past_key_values=past_key_values)
        else:
            topk = kwargs.get("prev_topk_indices")
            if topk is None:
                raise ValueError("Shared DSA layers require top-k indices from a previous full indexer layer.")
        selected = torch.zeros((bsz, seq, T), dtype=torch.bool, device=k_pass.device).scatter(-1, topk.long(), True)
        mask = mask & selected
    out = absorbed_attention(self, q_pass, q_rot, k_pass[:, 0], k_rot[:, 0], mask, hidden_states.dtype)
    return (out, None, topk) if dsa else (out, None)


def install_absorbed_decode(model: nn.Module) -> int:
    """Patch every MLA attention module of ``model`` with :func:`absorbed_forward` (idempotent); returns the number of
    modules patched by this call."""
    n = 0
    for m in model.modules():
        if is_mla_attention(m) and "_kvt_orig_forward" not in m.__dict__:
            m._kvt_orig_forward = m.forward
            m.forward = types.MethodType(absorbed_forward, m)
            n += 1
    return n
