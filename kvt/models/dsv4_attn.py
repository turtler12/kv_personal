"""DeepSeek-V4 attention for kvt: HF's math (shared K=V head, sink, window + compressed rows) a query piece at a
time over only the keys a query can see (its window slice; the CSA top-k blocks gathered when that is cheaper than
HF's -inf block mask), and the lightning indexer under no_grad with its fp32 scores built a query piece at a time.
Equal to HF's eager attention up to float reassociation; installed per module by :func:`install`."""

from __future__ import annotations

import math
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

ATTN_PIECE_BYTES = 1 << 30
"""Bound on one attention query piece's logits (+ gathered keys)."""
INDEXER_PIECE_BYTES = 1 << 30
"""Bound on one indexer query piece's fp32 [B, s, heads, T] scores."""
LOGIT_PASSES = 6
"""Elementwise passes over the logits per query (scale, mask, sink, max, softmax, cast): the cost model's weight."""
GATHER_PASSES = 3
"""Passes over a query's gathered key rows (gather, scores, output): the cost model's weight."""

FORCE_SPARSE: bool | None = None
"""Tests only: True / False takes the gathered / masked path wherever blocks are picked (None = the cost model)."""

_PATCHED = "_kvt_dsv4_attn"
_PICKS = "_kvt_picks"


def _hf(module: nn.Module) -> Any:
    return sys.modules[type(module).__module__]


def install(model: nn.Module) -> None:
    """Patch every DeepSeek-V4 attention, indexer and indexer scorer of ``model`` in place (idempotent)."""
    for layer in model.model.layers:
        attn = layer.self_attn
        if getattr(attn, _PATCHED, False):
            continue
        attn.forward = _attention(attn)
        ix = getattr(attn.compressor, "indexer", None)
        if ix is not None:
            ix.forward = _indexer(ix)
            ix.scorer.forward = _scorer(ix.scorer)
        setattr(attn, _PATCHED, True)


@contextmanager
def hf_attention(model: nn.Module) -> Iterator[None]:
    """HF's own dense-masked attention and indexer inside (the reference the patch must equal)."""
    mods = [m for layer in model.model.layers for m in (layer.self_attn, getattr(layer.self_attn.compressor,
                                                                                 "indexer", None)) if m is not None]
    mods += [m.scorer for m in mods if hasattr(m, "scorer")]
    saved = {m: m.__dict__.pop("forward") for m in mods if "forward" in m.__dict__}
    try:
        yield
    finally:
        for m, f in saved.items():
            m.forward = f


# ------------------------------------------------------------------------------------------------- indexer
def _indexer(ix: nn.Module) -> Any:
    """``ix.forward`` under no_grad (top-k indices only: no gradient path), its picks kept for the attention."""
    base = type(ix).forward

    @torch.no_grad()
    def forward(*args: Any, **kwargs: Any) -> Tensor:
        picks = base(ix, *args, **kwargs)
        setattr(ix, _PICKS, picks)
        return picks

    return forward


def _scorer(sc: nn.Module) -> Any:
    """HF's ``sum_h w_h relu(q_h . k) * scale`` [B, S, T] in fp32, a query piece at a time."""

    def forward(q: Tensor, compressed_kv: Tensor, hidden_states: Tensor) -> Tensor:
        k = compressed_kv.transpose(-1, -2).float().unsqueeze(1)                           # [B, 1, d, T]
        w = sc.weights_proj(hidden_states).float() * sc.weights_scaling                     # [B, S, H]
        b, s, h, _ = q.shape
        t = int(k.shape[-1])
        step = max(1, INDEXER_PIECE_BYTES // max(1, b * h * t * 4))
        if step >= s:
            return (F.relu(torch.matmul(q.float(), k)) * sc.softmax_scale * w.unsqueeze(-1)).sum(dim=2)
        out = q.new_empty(b, s, t, dtype=torch.float32)
        for a in range(0, s, step):
            x = F.relu(torch.matmul(q[:, a:a + step].float(), k)) * sc.softmax_scale
            out[:, a:a + step] = (x * w[:, a:a + step].unsqueeze(-1)).sum(dim=2)
        return out

    return forward


# ------------------------------------------------------------------------------------------------- attention
def _attention(attn: nn.Module) -> Any:
    """``attn.forward``: HF's projections, cache update and compressor, then :func:`attend`."""
    hf = _hf(attn)
    rope = hf.apply_rotary_pos_emb
    base = type(attn).forward

    def forward(hidden_states: Tensor, position_embeddings: Any, position_ids: Tensor, attention_mask: Tensor | None,
                past_key_values: Any = None, **kwargs: Any) -> tuple[Tensor, None]:
        if not isinstance(attention_mask, Tensor) or attention_mask.ndim != 4:
            return base(attn, hidden_states, position_embeddings, position_ids, attention_mask, past_key_values,
                        **kwargs)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, attn.head_dim)
        cos, sin = position_embeddings[attn.rope_layer_type]
        q_residual = attn.q_a_norm(attn.q_a_proj(hidden_states))
        q = attn.q_b_norm(attn.q_b_proj(q_residual).view(*hidden_shape).transpose(1, 2))
        q = rope(q, cos, sin)
        kv = rope(attn.kv_norm(attn.kv_proj(hidden_states)).view(*hidden_shape).transpose(1, 2), cos, sin)
        if past_key_values is not None:
            kv = past_key_values.update(kv, kv, attn.layer_idx)[0]
        if int(attention_mask.shape[-1]) != int(kv.shape[2]):
            raise ValueError(f"DeepSeek-V4 layer {attn.layer_idx}: mask covers {attention_mask.shape[-1]} keys, "
                             f"the window {kv.shape[2]}")
        comp = bias = picks = None
        if attn.compressor is not None:
            comp, bias = attn.compressor(hidden_states, q_residual, position_ids, past_key_values, attn.layer_idx)
            ix = getattr(attn.compressor, "indexer", None)
            if ix is not None:
                picks = getattr(ix, _PICKS)
                setattr(ix, _PICKS, None)
        out = attend(attn, q, kv[:, 0], attention_mask, None if comp is None else comp[:, 0], bias, picks)
        out = rope(out.transpose(1, 2), cos, -sin).transpose(1, 2)
        grouped = attn.o_a_proj(out.reshape(*input_shape, attn.config.o_groups, -1)).flatten(2)
        return attn.o_b_proj(grouped), None

    return forward


def sparse_cheaper(heads: int, head_dim: int, window: int, topk: int, n: int) -> bool:
    """Whether gathering a query's ``topk`` blocks costs less than masking all ``n`` (per query, elements touched)."""
    gather = (window + topk) * (GATHER_PASSES * head_dim + LOGIT_PASSES * heads)
    return gather < LOGIT_PASSES * heads * (window + n)


def attend(attn: nn.Module, q: Tensor, full: Tensor, mask: Tensor, comp: Tensor | None, bias: Tensor | None,
           picks: Tensor | None) -> Tensor:
    """HF's eager attention output [B, S, H, D] of queries ``q`` [B, H, S, D] over the window keys ``full`` [B, L, D]
    (HF's float ``mask`` [B, 1, S, L]: the last S are the queries' own) and the compressed rows ``comp`` [B, N, D]:
    all of them under ``bias`` [B, 1, S, N] (None = zeros), or each query's ``picks`` [B, S, k] (-1 = none)."""
    b, h, s, d = (int(x) for x in q.shape)
    n = 0 if comp is None else int(comp.shape[1])
    w, isz = int(attn.sliding_window), q.element_size()
    k = 0 if picks is None else int(picks.shape[-1])
    if picks is not None and k < n and (sparse_cheaper(h, d, w, k, n) if FORCE_SPARSE is None else FORCE_SPARSE):
        table = torch.cat([full, comp], dim=1)                                        # [B, L + N, D]
        step = max(1, ATTN_PIECE_BYTES // (b * (w + k) * (d + LOGIT_PASSES * h) * isz))
        pieces = [_sparse_piece(attn, q, table, int(full.shape[1]), mask, picks, a, min(s, a + step))
                  for a in range(0, s, step)]
    else:
        c = ATTN_PIECE_BYTES / (b * LOGIT_PASSES * h * isz)                          # step * (step + w + n) <= c
        step = max(1, int((math.sqrt((w + n) ** 2 + 4 * c) - (w + n)) / 2))
        pieces = [_dense_piece(attn, q, full, mask, comp, bias, a, min(s, a + step)) for a in range(0, s, step)]
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)


def _probs(logits: Tensor, sinks: Tensor, dtype: torch.dtype) -> Tensor:
    """HF's sink softmax of ``logits`` (max-shifted, in their dtype, the sink column dropped) as ``dtype``."""
    combined = torch.cat([logits, sinks], dim=-1)
    combined = combined - combined.max(dim=-1, keepdim=True).values
    return F.softmax(combined, dim=-1, dtype=combined.dtype)[..., :-1].to(dtype)


def _dense_piece(attn: nn.Module, q: Tensor, full: Tensor, mask: Tensor, comp: Tensor | None, bias: Tensor | None,
                 a: int, z: int) -> Tensor:
    """Queries [a, z) over their window slice of ``full`` + every compressed row (HF's mask and block bias)."""
    b, h, s, d = (int(x) for x in q.shape)
    big, r = int(full.shape[1]), z - a
    lo, hi = max(0, big - s + a - int(attn.sliding_window) + 1), big - s + z        # the window rows these queries see
    keys, m = full[:, lo:hi], mask[:, :, a:z, lo:hi]
    if comp is not None and comp.shape[1]:
        keys = torch.cat([keys, comp], dim=1)
        cb = bias[:, :, a:z] if bias is not None else m.new_zeros(b, 1, r, int(comp.shape[1]))
        m = torch.cat([m, cb.to(m.dtype)], dim=-1)
    qq = q[:, :, a:z].reshape(b, h * r, d)                                            # one K=V head: heads as rows
    logits = (torch.matmul(qq, keys.transpose(1, 2)) * attn.scaling).view(b, h, r, -1) + m
    probs = _probs(logits, attn.sinks.reshape(1, -1, 1, 1).expand(b, -1, r, -1), keys.dtype)
    return torch.matmul(probs.reshape(b, h * r, -1), keys).view(b, h, r, d).transpose(1, 2)


def _sparse_piece(attn: nn.Module, q: Tensor, table: Tensor, big: int, mask: Tensor, picks: Tensor, a: int,
                  z: int) -> Tensor:
    """Queries [a, z) over their own gathered keys of ``table`` (window rows, then compressed from ``big``): the
    window + the picked blocks."""
    b, s, w, dev = int(q.shape[0]), int(q.shape[2]), int(attn.sliding_window), q.device
    f = torch.arange(big - s + a, big - s + z, device=dev)[:, None] + torch.arange(1 - w, 1, device=dev)  # [s', W]
    f_ok = f >= 0
    f = f.clamp(min=0).expand(b, -1, -1)
    m_band = mask[:, 0, a:z].gather(-1, f).masked_fill(~f_ok, float("-inf"))
    p = picks[:, a:z]
    m_pick = torch.zeros(p.shape, dtype=mask.dtype, device=dev).masked_fill(p < 0, float("-inf"))
    idx = torch.cat([f, big + p.clamp(min=0)], dim=-1)                                 # [B, s', W + k]
    keys = table[torch.arange(b, device=dev)[:, None, None], idx]                     # [B, s', W + k, D]
    logits = torch.matmul(q[:, :, a:z].transpose(1, 2), keys.transpose(-1, -2)) * attn.scaling   # [B, s', H, W + k]
    logits = logits + torch.cat([m_band, m_pick], dim=-1)[:, :, None]
    probs = _probs(logits, attn.sinks.reshape(1, 1, -1, 1).expand(b, z - a, -1, -1), keys.dtype)
    return torch.matmul(probs, keys)
