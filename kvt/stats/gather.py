"""Whole-head views of a head-sharded receiver (TP, ``docs/TP.md``): stage-1 statistics, the held-out pass and the
capability hooks see the FULL model's heads, so moments, maps and probes equal TP 1's. Each helper returns its input
unchanged without a shard plan."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

if TYPE_CHECKING:
    from kvt.dist.shard import ShardPlan
    from kvt.models.base import CacheSpec, ModelAdapter, Slots


def plan_of(adapter: Any) -> ShardPlan | None:
    """The head shard of ``adapter`` (None: a whole model)."""
    return getattr(adapter, "tp", None)


def gather_heads(x: Tensor, plan: ShardPlan | None, dim: int, *, kv: bool, chunk_rows: int | None = None) -> Tensor:
    """All-gather ``x``'s head-major ``dim`` in rank order (collective, no autograd); with ``kv`` replicated KV heads
    are kept once. One KV head (MLA): ``x`` itself."""
    if plan is None or plan.world == 1:
        return x
    if kv and plan.n_kv == 1:          # one KV head on every rank (MLA's latent): every copy is the same, keep ours
        return x
    from kvt.dist import tp

    dim = dim % x.ndim
    comm = tp.device() if tp.backend == "nccl" else torch.device("cpu")    # where the backend's collectives run
    src = x.to(comm)
    row_dim = x.ndim - 2
    if chunk_rows is None or row_dim == dim or x.shape[row_dim] <= chunk_rows:
        got = tp.all_gather(src, dim)
    else:
        shape = list(x.shape)
        shape[dim] *= plan.world
        got = torch.empty(shape, dtype=x.dtype, device=comm)
        for row0 in range(0, x.shape[row_dim], chunk_rows):
            rows = min(chunk_rows, x.shape[row_dim] - row0)
            piece = tp.all_gather(src.narrow(row_dim, row0, rows), dim)
            got.narrow(row_dim, row0, rows).copy_(piece)
            del piece
    if kv and plan.world > plan.n_kv:
        size, rep = x.shape[dim], plan.world // plan.n_kv
        idx = torch.cat([torch.arange(r * size, (r + 1) * size) for r in range(0, plan.world, rep)]).to(got.device)
        got = got.index_select(dim, idx)
    return got.to(x.device)


def full_cache(adapter: ModelAdapter) -> CacheSpec:
    """The CacheSpec of the whole receiver (sharded slots widened to their global heads)."""
    plan = plan_of(adapter)
    if plan is None:
        return adapter.cache
    from kvt.dist.shard_deltanet import whole_cache

    return whole_cache(adapter.cache, plan)


def gather_slots(adapter: ModelAdapter, slots: Slots, *, chunk_rows: int | None = None) -> Slots:
    """The whole-receiver slots of ``adapter``'s local slots (collective; KV heads kept once)."""
    plan = plan_of(adapter)
    if plan is None:
        return slots
    from kvt.dist.shard_deltanet import gather_slots as gather_each

    return gather_each(slots, plan, chunk_rows=chunk_rows)
