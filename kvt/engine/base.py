"""Sampling primitives shared by every generator: per-item seeds, per-item uniform streams and the token draw. A row's
tokens depend only on (seed, item id, salt) and its logits, never on the batch or slot: token i uses u[i] of the
row's stream. ``SAMPLER`` tags every generated row."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Protocol

import torch
from torch import Tensor

from kvt.config.schema import Sampling

if TYPE_CHECKING:
    from kvt.gen.base import GenRequest, GenResult

__all__ = ["SAMPLER", "Engine", "Sampling", "item_seed", "penalize", "sample", "uniforms"]

SAMPLER = "continuous-v1"  # tag on every generated row


def item_seed(seed: int, item_id: str, salt: str = "") -> int:
    """sha256(f"{seed}|{item_id}|{salt}") first 8 bytes, little-endian, >> 1."""
    return int.from_bytes(hashlib.sha256(f"{seed}|{item_id}|{salt}".encode()).digest()[:8], "little") >> 1


def uniforms(seed: int, n: int) -> Tensor:
    """The first ``n`` float64 uniforms of an item's stream; a longer stream extends a shorter one, so u[i] is
    independent of the budget."""
    return torch.rand(n, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def penalize(logits: Tensor, generated: Tensor, presence_penalty: Tensor) -> Tensor:
    """vLLM's presence penalty on fp32 ``logits`` [B, V] at the ids each row generated (prompt tokens never count); a
    zero penalty is bit-exact identity."""
    x = logits.float()
    return torch.where(generated, x - presence_penalty[:, None], x)


def sample(logits: Tensor, u: Tensor, temperature: Tensor, top_p: Tensor, top_k: Tensor, k_max: int,
           log_min_p: Tensor | None = None) -> Tensor:
    """Next token per row [B]: inverse CDF at ``u`` of each row's temperature / top-k / min-p / top-p distribution
    (after :func:`penalize`). Per-row parameter tensors, no host sync; ``k_max`` >= every row's top_k."""
    top = torch.topk(logits.float() / temperature[:, None], k_max, dim=-1)   # sorted, most likely first
    keep = torch.arange(k_max, device=logits.device)[None] < top_k[:, None]
    if log_min_p is not None:
        keep &= top.values >= top.values[:, :1] + log_min_p[:, None]
    probs = torch.softmax(top.values.masked_fill(~keep, float("-inf")), dim=-1)
    probs = probs * (torch.cumsum(probs, dim=-1) - probs < top_p[:, None])
    cdf = torch.cumsum(probs, dim=-1) / probs.sum(-1, keepdim=True)
    i = torch.minimum((cdf < u.to(cdf)[:, None]).sum(-1, keepdim=True), top_k[:, None] - 1)
    return top.indices.gather(-1, i)[:, 0]


class Engine(Protocol):
    """A local continuous-batching engine bound to one adapter; streams finished rows to ``sink``, which may return
    follow-up requests."""

    def generate(self, reqs: Sequence[GenRequest], sink: Callable[[GenResult], Iterable[GenRequest] | None], *,
                 done: frozenset[str]) -> None: ...
