"""Sampling primitives shared by every generator: per-item RNG seeds, per-item uniform streams and the token pick.
Interface: phase 1; bodies: P1-maps, bit-compatible with the old ``kvt/reason.py`` (``item_seed``, ``_uniforms``,
``_pick``) so migrated rows and new rows draw identical tokens from identical logits.

A row's sampled tokens depend only on (seed, item id, salt) and its logits, never on the batch, slot or other rows:
token i is drawn with u[i] of the row's stream. ``SAMPLER`` tags every generated row.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Protocol

import torch
from torch import Tensor

from kvt.config.schema import Sampling

if TYPE_CHECKING:
    from kvt.gen.base import GenRequest, GenResult

__all__ = ["SAMPLER", "Engine", "Sampling", "UniformStream", "item_seed", "pick", "uniforms"]

SAMPLER = "continuous-v1"   # tag on every generated row (the old reason.SAMPLER value)


def item_seed(seed: int, item_id: str, salt: str = "") -> int:
    """sha256(f"{seed}|{item_id}|{salt}") first 8 bytes, little-endian, >> 1 (old ``reason.item_seed``)."""
    return int.from_bytes(hashlib.sha256(f"{seed}|{item_id}|{salt}".encode()).digest()[:8], "little") >> 1


def uniforms(seed: int, n: int) -> list[float]:
    """The first ``n`` uniforms of an item's stream: ``torch.rand(n, generator=Generator().manual_seed(seed),
    dtype=float64)`` (old ``reason._uniforms``; a longer stream extends a shorter one)."""
    return torch.rand(n, generator=torch.Generator().manual_seed(seed), dtype=torch.float64).tolist()


class UniformStream:
    """Lazily extended per-item stream: ``u(i)`` = uniforms(seed, n)[i] for any n > i.

    The stream is regenerated from the seed at a doubled length when ``i`` runs past it (the CPU generator's float64
    draws are a prefix-stable sequence, tested against the old ``_uniforms``), so a row's draws never depend on the
    budget it was started with."""

    _MIN = 256

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self._u: list[float] = []

    def u(self, i: int) -> float:
        if i < 0:
            raise IndexError(f"uniform index {i} < 0")
        if i >= len(self._u):
            self._u = uniforms(self.seed, max(self._MIN, 2 * len(self._u), i + 1))
        return self._u[i]


def pick(logits: Tensor, u: Tensor | None, sampling: Sampling | None) -> Tensor:
    """Next token per row [B, 1] from ``logits`` [B, V]: argmax when ``u`` is None (greedy), else the inverse CDF at
    ``u`` [B] of the temperature / top-k / top-p distribution (old ``reason._pick``: topk of logits.float() /
    temperature, softmax, keep cumsum - p < top_p, cdf = cumsum / sum, index = #(cdf < u) clamped to top_k - 1).

    ``u`` is compared in the cdf's dtype (fp32), as before. Sampling with ``u`` but no ``sampling`` is refused (the old
    code silently fell back to the thinking defaults)."""
    if u is None:
        return logits.float().argmax(-1, keepdim=True)
    if sampling is None:
        raise ValueError("pick: a uniform draw needs an explicit Sampling (greedy = u None)")
    top = torch.topk(logits.float() / sampling.temperature, sampling.top_k, dim=-1)   # sorted, most likely first
    probs = torch.softmax(top.values, dim=-1)
    probs = probs * (torch.cumsum(probs, dim=-1) - probs < sampling.top_p)
    cdf = torch.cumsum(probs, dim=-1) / probs.sum(-1, keepdim=True)
    i = (cdf < u.to(cdf)[:, None]).sum(-1, keepdim=True).clamp(max=sampling.top_k - 1)
    return top.indices.gather(-1, i)


class Engine(Protocol):
    """A local continuous-batching engine bound to one loaded adapter (``kvt/engine/ring.py`` for
    ``ModelAdapter.engine == "ring"``, ``kvt/engine/padded.py`` for ``"padded"``); streams finished rows to ``sink``."""

    def generate(self, reqs: Sequence[GenRequest], sink: Callable[[GenResult], None], *,
                 done: frozenset[str]) -> None: ...
