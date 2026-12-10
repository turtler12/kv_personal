"""Causal progressive residuals with fixed local blocks and pooled prefix history.

Every earlier position belongs to exactly one deterministic history bin. Bins
cover 1, 2, 4, ... completed blocks; the current block retains ordinary causal
attention. This costs O(N * (block_size + log(N))) attention scores per stage.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from scripts.inkling_attention_aux_fit import GlobalAttentionAux
from scripts.inkling_progressive_attention import IdentityAttentionBlock


def history_ranges(blocks, device=None):
    index = torch.arange(blocks, device=device)[:, None]
    widths = 2 ** torch.arange(max(1, math.ceil(math.log2(max(1, blocks)))), device=device)[None, :]
    end = (index - widths + 1).clamp_min(0)
    begin = (index - 2 * widths + 1).clamp_min(0)
    return begin, end


def pooled_attention(q, k, v, block_size):
    """Inputs [tokens, heads, channels]; output matches that shape."""
    assert q.shape == k.shape == v.shape and q.ndim == 3 and block_size > 0 and len(q) > 0
    tokens, heads, channels = q.shape
    blocks = math.ceil(tokens / block_size)
    pad = blocks * block_size - tokens
    qb, kb, vb = [
        F.pad(t, (0, 0, 0, 0, 0, pad)).reshape(blocks, block_size, heads, channels).transpose(1, 2) for t in (q, k, v)
    ]
    begin, end = history_ranges(blocks, q.device)
    counts = (end - begin) * block_size
    summary = []
    for tensor in (kb, vb):
        prefix = F.pad(tensor.float().sum(2).cumsum(0), (0, 0, 0, 0, 1, 0))
        means = (prefix[end] - prefix[begin]) / counts.clamp_min(1)[..., None, None]
        summary.append(means.permute(0, 2, 1, 3).to(q.dtype))
    sk, sv = summary
    local = torch.einsum("bhqd,bhkd->bhqk", qb, kb).float() / math.sqrt(channels)
    future = torch.ones(block_size, block_size, device=q.device, dtype=torch.bool).triu(1)
    local = local.masked_fill(future, -torch.inf)
    # Padded local keys are always after every real query, hence already causal-masked.
    history = torch.einsum("bhqd,bhmd->bhqm", qb, sk).float() / math.sqrt(channels)
    history = history + counts.clamp_min(1).float().log()[:, None, None, :]
    history = history.masked_fill(counts[:, None, None, :] == 0, -torch.inf)
    probabilities = torch.cat((local, history), -1).softmax(-1).to(q.dtype)
    context = torch.einsum("bhqk,bhkd->bhqd", probabilities[..., :block_size], vb)
    context = context + torch.einsum("bhqm,bhmd->bhqd", probabilities[..., block_size:], sv)
    return context.transpose(1, 2).reshape(-1, heads, channels)[:tokens]


class PooledIdentityBlock(IdentityAttentionBlock):
    def __init__(self, width, heads, block_size):
        super().__init__(width, heads)
        self.block_size = block_size

    def forward(self, hidden):
        q, k, v = self.qkv(self.attn_norm(hidden)).reshape(len(hidden), 3, self.heads, -1).unbind(1)
        context = pooled_attention(q, k, v, self.block_size).flatten(1)
        hidden = hidden + self.attn_out(context)
        return hidden + self.ff(self.ff_norm(hidden))


class PooledProgressiveAux(GlobalAttentionAux):
    def __init__(self, dims, width, loc, inv, scale, *, anchor=5, heads=4, block_size=128, progressive=True):
        assert anchor == 5, "This experiment pins the cheap native Small5 anchor"
        super().__init__(dims, width, loc, inv, scale, heads=heads)
        self.anchor, self.block_size, self.progressive = anchor, block_size, progressive
        self.stages = nn.ModuleList(
            PooledIdentityBlock(width, heads, block_size) for _ in range(6 if progressive else 0)
        )

    def encode(self, x):
        h = F.silu(self.input((x.float() - self.loc) * self.inv))
        q, k, v = self.qkv(self.attn_norm(h)).reshape(len(h), 3, self.heads, -1).unbind(1)
        h = h + self.attn_out(pooled_attention(q, k, v, self.block_size).flatten(1))
        h = h + self.ff(self.ff_norm(h))
        levels = [h, h]
        for stage in self.stages:
            h = stage(h)
            levels.append(h)
        if not self.progressive:
            levels = levels[:1] * 8
        return torch.stack(levels)

    def correction(self, h, group, rank):
        return super().correction(h[group], group, rank)
