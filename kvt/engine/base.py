"""Sampling primitives shared by every generator: per-item RNG seeds, per-item uniform streams and the token draw,
bit-compatible with the old ``kvt/reason.py`` (``item_seed``, ``_uniforms``, ``_pick``) so migrated rows and new rows
draw identical tokens from identical logits.

A row's sampled tokens depend only on (seed, item id, salt) and its logits, never on the batch, slot or other rows:
token i is drawn with u[i] of the row's stream. ``SAMPLER`` tags every generated row.
"""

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

SAMPLER = "continuous-v1"   # tag on every generated row (the old reason.SAMPLER value)


def item_seed(seed: int, item_id: str, salt: str = "") -> int:
    """sha256(f"{seed}|{item_id}|{salt}") first 8 bytes, little-endian, >> 1 (old ``reason.item_seed``)."""
    return int.from_bytes(hashlib.sha256(f"{seed}|{item_id}|{salt}".encode()).digest()[:8], "little") >> 1


def uniforms(seed: int, n: int) -> Tensor:
    """The first ``n`` uniforms of an item's stream: ``torch.rand(n, generator=Generator().manual_seed(seed),
    dtype=float64)`` (old ``reason._uniforms``; a longer stream extends a shorter one, so token i is drawn with the
    same u[i] whatever budget the row runs at)."""
    return torch.rand(n, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def penalize(logits: Tensor, generated: Tensor, presence_penalty: Tensor) -> Tensor:
    """vLLM's presence penalty: fp32 ``logits`` [B, V] minus each row's ``presence_penalty`` [B] at the token ids the
    row has generated so far (``generated`` [B, V] bool; prompt tokens never count). A zero penalty returns the
    logits unchanged, bit for bit."""
    x = logits.float()
    return torch.where(generated, x - presence_penalty[:, None], x)


def sample(logits: Tensor, u: Tensor, temperature: Tensor, top_p: Tensor, top_k: Tensor, k_max: int,
           log_min_p: Tensor | None = None) -> Tensor:
    """Next token per row [B] from ``logits`` [B, V] (penalised first, :func:`penalize`): the inverse CDF at ``u`` [B]
    of each row's temperature / top-k / min-p / top-p distribution (old ``reason._pick``: topk of logits.float() /
    temperature, softmax, keep cumsum - p < top_p, cdf = cumsum / sum, index = #(cdf < u) clamped to top_k - 1).
    Parameters are per-row tensors ([B] fp32, top_k [B] int64) so rows of different profiles share one call and the
    call has no host sync (the engine runs it on the device every step); ``k_max`` >= every row's top_k (entries past
    a row's own k get zero probability, so the row draws as with ``topk(k)``, up to the order in which exactly tied
    logits leave topk). ``log_min_p`` [B] = log(min_p) (-inf = off): vLLM's min-p, a token survives when its probability
    is at least min_p x the top token's, i.e. its scaled logit >= the top one + log(min_p) (the top token is in every
    top-k, so masking inside it is exact); -inf masks nothing, bit for bit. ``u`` is compared in the cdf's dtype
    (fp32), as before. Greedy = argmax of ``logits.float()`` (the caller's choice per row)."""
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
    """A local continuous-batching engine bound to one loaded adapter (``kvt/engine/padded.py``); streams finished
    rows to ``sink``, which may return follow-up requests for the same stream."""

    def generate(self, reqs: Sequence[GenRequest], sink: Callable[[GenResult], Iterable[GenRequest] | None], *,
                 done: frozenset[str]) -> None: ...
