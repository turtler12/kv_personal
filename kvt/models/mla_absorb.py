"""Absorbed-MLA decode over the compressed latent cache (GLM-4.7-Flash, GLM-5.3), instead of re-expanding it.

Queries are mapped into the latent space once per step (``score = scaling * ((W_uk^T q) . c_t + q_rot . k_rot)``,
``out = W_uv sum_t p(t) c_t``); FP8 latents are fake-quantised like the expanded path, so outputs match it up to
float noise. Runs only for one-query calls on a cache with ``kvt_absorb = True``. Multi-query no-grad calls inside
:func:`causal_feed` run the expanded path with a lower-right causal SDPA bias (flash) instead of the explicit mask.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch
from torch import Tensor, nn

FP8_MAX = 448.0
"""Largest finite float8 e4m3fn magnitude: the dynamic activation scale is amax / FP8_MAX (a true constant)."""


def fake_quant(x: Tensor, group: int = 128) -> Tensor:
    """Per-``group`` e4m3 quantise-dequantise with scale = amax / 448, as the FP8 linear does; returns float32."""
    shape = x.shape
    g = x.reshape(*shape[:-1], shape[-1] // group, group).to(torch.float32)
    s = (g.abs().amax(-1, keepdim=True) / FP8_MAX).clamp_min(1e-12)
    return ((g / s).to(torch.float8_e4m3fn).to(torch.float32) * s).reshape(shape)


_CAUSAL: ContextVar[bool] = ContextVar("kvt_mla_causal", default=False)


@contextmanager
def causal_feed(on: bool = True) -> Iterator[None]:
    """Declare that every multi-query attention mask inside is plain causal over [cache, new tokens] (no pads)."""
    tok = _CAUSAL.set(on)
    try:
        yield
    finally:
        _CAUSAL.reset(tok)


def is_mla_attention(m: nn.Module) -> bool:
    """A transformers MLA attention module."""
    return hasattr(m, "kv_b_proj") and hasattr(m, "kv_a_proj_with_mqa") and hasattr(m, "kv_lora_rank")


def absorb_weights(attn: nn.Module) -> tuple[Tensor, Tensor, bool]:
    """(W_uk [H, nope, C], W_uv [H, v, C] float32, ``kv_b_proj`` is FP8), cached on the module."""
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
    """The module's own RoPE (interleaved or not per model type) of queries [B, H, S, r] and keys [B, 1, S, r]."""
    from kvt.models.mla_dsa import rope_interleave

    mod = sys.modules[type(attn).__module__]
    fn = mod.apply_rotary_pos_emb_interleave if rope_interleave(attn.config) else mod.apply_rotary_pos_emb
    return fn(q_rot, k_rot, cos, sin)


def queries(attn: nn.Module, hidden: Tensor) -> tuple[Tensor | None, Tensor, Tensor]:
    """(q_resid or None, q_pass [B, H, S, nope], q_rot [B, H, S, r] before RoPE) as the module computes them."""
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
    """(scaled float32 scores [B, H, S, T], float32 latents used [B, T, C]) over the cached ``latent`` / ``rope_k``."""
    w_uk, _w_uv, fp8 = absorb_weights(attn)
    lat = fake_quant(latent) if fp8 else latent.to(torch.float32)
    q_lat = torch.einsum("bhsd,hdc->bhsc", q_pass.to(torch.float32), w_uk)
    scores = torch.einsum("bhsc,btc->bhst", q_lat, lat)
    scores = scores + torch.einsum("bhsr,btr->bhst", q_rot.to(torch.float32), rope_k.to(torch.float32))
    return scores * attn.scaling, lat


def split_mm(x: Tensor, y: Tensor) -> Tensor:
    """float32 ``x`` [B, M, K] @ bf16 ``y`` [B, K, N] -> float32 [B, M, N] as bf16 GEMMs of x's high and residual
    halves with float32 output (relative error ~2^-16 of x; ``y`` read once in bf16, never upcast)."""
    hi = x.to(torch.bfloat16)
    both = torch.cat([hi, (x - hi.float()).to(torch.bfloat16)], 1)
    out = torch.bmm(both, y, out_dtype=torch.float32) if y.is_cuda else torch.bmm(both.float(), y.float())
    return out[:, : x.shape[1]] + out[:, x.shape[1]:]


def absorbed_attention(attn: nn.Module, q_pass: Tensor, q_rot: Tensor, latent: Tensor, rope_k: Tensor,
                       mask: Tensor, out_dtype: torch.dtype) -> Tensor:
    """Attention output after ``o_proj`` [B, S, d_model]; ``mask`` [B, S, T] bool, True = attend. A bf16 latent
    cache (no FP8) is read in bf16 via :func:`split_mm`; else as float32 latents."""
    bsz, heads, seq, _ = q_pass.shape
    w_uk, w_uv, fp8 = absorb_weights(attn)
    if fp8 or latent.dtype != torch.bfloat16 or rope_k.dtype != torch.bfloat16:
        scores, lat = latent_scores(attn, q_pass, q_rot, latent, rope_k)
        probs = torch.softmax(scores.masked_fill(~mask[:, None], float("-inf")), dim=-1)
        ctx = torch.einsum("bhst,btc->bhsc", probs, lat)
    else:
        T = latent.shape[1]
        q_lat = torch.einsum("bhsd,hdc->bhsc", q_pass.to(torch.float32), w_uk).reshape(bsz, heads * seq, -1)
        scores = (split_mm(q_lat, latent.transpose(1, 2))
                  + split_mm(q_rot.to(torch.float32).reshape(bsz, heads * seq, -1), rope_k.transpose(1, 2)))
        scores = scores.view(bsz, heads, seq, T) * attn.scaling
        probs = torch.softmax(scores.masked_fill(~mask[:, None], float("-inf")), dim=-1)
        ctx = split_mm(probs.reshape(bsz, heads * seq, T), latent).view(bsz, heads, seq, -1)
    out = torch.einsum("bhsc,hvc->bshv", ctx, w_uv).to(out_dtype)
    return attn.o_proj(out.reshape(bsz, seq, -1))


def absorbed_forward(self: nn.Module, hidden_states: Tensor, position_embeddings: tuple[Tensor, Tensor],
                     attention_mask: Tensor | None, past_key_values: Any = None, **kwargs: Any) -> tuple[Any, ...]:
    """Absorbed forward for one-query calls on an opted-in cache with a bool mask, else the original; same returns."""
    if (hidden_states.shape[1] > 1 and _CAUSAL.get() and not torch.is_grad_enabled() and attention_mask is not None
            and not hasattr(self, "skip_topk") and attention_mask.shape[-2] == hidden_states.shape[1]):
        from torch.nn.attention.bias import causal_lower_right

        bias = causal_lower_right(hidden_states.shape[1], attention_mask.shape[-1])
        return self._kvt_orig_forward(hidden_states, position_embeddings, bias, past_key_values=past_key_values,
                                      **kwargs)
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
    lat, rk = k_pass[:, 0], k_rot[:, 0]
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
        idx = topk.long()                                   # [B, 1, k] distinct columns: attend only those
        lat = lat.gather(1, idx[:, 0, :, None].expand(-1, -1, lat.shape[-1]))
        rk = rk.gather(1, idx[:, 0, :, None].expand(-1, -1, rk.shape[-1]))
        mask = mask.gather(-1, idx)
    out = absorbed_attention(self, q_pass, q_rot, lat, rk, mask, hidden_states.dtype)
    return (out, None, topk) if dsa else (out, None)


def install_absorbed_decode(model: nn.Module) -> int:
    """Patch every MLA attention module with :func:`absorbed_forward` (idempotent); returns how many were patched."""
    n = 0
    for m in model.modules():
        if is_mla_attention(m) and "_kvt_orig_forward" not in m.__dict__:
            m._kvt_orig_forward = m.forward
            m.forward = types.MethodType(absorbed_forward, m)
            n += 1
    return n
