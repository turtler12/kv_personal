"""Whole-head views of a head-sharded receiver (tensor parallelism, ``docs/TP.md``): what stage-1 statistics, the
held-out pass and the capability hooks see is the FULL model's, so moments, maps and probes are those of TP 1.

A head-sharded adapter (``adapter.tp``, a :class:`~kvt.dist.shard.ShardPlan`) is LOCAL: its CacheSpec slots, its
captured slots and its probes count this rank's heads. :func:`gather_heads` all-gathers a head-major dimension in rank
order (every rank gets the whole tensor); KV heads replicated over ranks (world > n_kv: rank r holds KV head
``r * n_kv // world``) are kept once, from their first rank. :func:`full_cache` is the CacheSpec of the whole receiver
(the stage-1 accumulator, the slot cache and ``attn_calib`` size from it) and :func:`gather_slots` the whole slots of a
local capture. Without a plan (an unsharded adapter, TP 1) each returns its input.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

if TYPE_CHECKING:
    from kvt.dist.shard import ShardPlan
    from kvt.models.base import CacheSpec, ModelAdapter, Slots


def plan_of(adapter: Any) -> ShardPlan | None:
    """The head shard of ``adapter`` (None: a whole model)."""
    return getattr(adapter, "tp", None)


def gather_heads(x: Tensor, plan: ShardPlan | None, dim: int, *, kv: bool) -> Tensor:
    """``x``'s head-major ``dim`` (this rank's heads, equal blocks on every rank) all-gathered in rank order (no
    autograd; collective). ``kv``: the blocks are KV heads, so a head replicated over ``world / n_kv`` ranks is kept
    from its first rank only; query heads are never replicated. ``x`` itself without a plan."""
    if plan is None or plan.world == 1:
        return x
    from kvt.dist import tp

    dim = dim % x.ndim
    comm = tp.device() if tp.backend == "nccl" else torch.device("cpu")    # where the backend's collectives run
    got = tp.all_gather(x.to(comm), dim)
    if kv and plan.world > plan.n_kv:
        size, rep = x.shape[dim], plan.world // plan.n_kv
        idx = torch.cat([torch.arange(r * size, (r + 1) * size) for r in range(0, plan.world, rep)]).to(got.device)
        got = got.index_select(dim, idx)
    return got.to(x.device)


def full_cache(adapter: ModelAdapter) -> CacheSpec:
    """The CacheSpec of the whole receiver: every slot widened back from this rank's KV heads to the plan's ``n_kv``
    (``adapter.cache`` itself when not sharded)."""
    plan = plan_of(adapter)
    if plan is None:
        return adapter.cache
    return replace(adapter.cache, slots=tuple(replace(s, width=plan.n_kv * s.head_dim, heads=plan.n_kv)
                                              for s in adapter.cache.slots))


def gather_slots(adapter: ModelAdapter, slots: Slots) -> Slots:
    """The whole-receiver slots of ``adapter``'s local slots ([B, T, local width] per layer, head-major): every layer
    gathered on the width (collective; KV heads kept once). ``slots`` itself when not sharded."""
    plan = plan_of(adapter)
    if plan is None:
        return slots
    return {s: [None if t is None else gather_heads(t, plan, -1, kv=True) for t in per] for s, per in slots.items()}


class WholeView:
    """``adapter`` seen with its whole-receiver CacheSpec (:func:`full_cache`); every other attribute is the
    adapter's. The slot cache reads and writes whole-receiver entries through it, so they are TP 1's entries."""

    def __init__(self, adapter: ModelAdapter) -> None:
        self._adapter = adapter
        self.cache = full_cache(adapter)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._adapter, name)
