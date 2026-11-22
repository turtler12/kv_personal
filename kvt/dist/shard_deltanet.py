"""Megatron-style head sharding of a Qwen3.5 hybrid (Gated DeltaNet + gated full attention) over the TP group
(``docs/TP.md``).

Full-attention layers shard as GQA (:mod:`kvt.dist.shard`); DeltaNet layers by value head, with each rank's key heads
following its value-head groups. Module attributes become LOCAL while ``model.config`` keeps the global geometry.
Each cache slot has its own head geometry (:func:`slot_plan`)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from kvt.dist import tp
from kvt.dist.shard import (
    RowParallelLinear,
    ShardPlan,
    _dense_mlp,
    _even,
    _input_hook,
    _rows,
    _slice_linear,
    _text,
    kv_slice,
    q_slice,
    shard_of,
)

if TYPE_CHECKING:
    from kvt.models.base import CacheSpec, Slots

__all__ = ["HybridShardPlan", "gather_slots", "hybrid_plan", "local_cache", "shard_hybrid_model", "slot_plan",
           "whole_cache", "world_error"]

KEY_SLOTS = ("q_pre", "k_pre")
VALUE_SLOTS = ("v_pre",)
GATE_SLOTS = ("a", "b")
REPLICATED_SLOTS = ("h", "tok", "tokwin")   # token features (kvt.maps.tokfeat): id lookups, whole on every rank


@dataclass(frozen=True)
class HybridShardPlan(ShardPlan):
    """How one rank holds a head-sharded Qwen3.5: inherited fields = full-attention geometry; ``n_k`` / ``n_v`` /
    ``k_dim`` / ``v_dim`` / ``k`` / ``v`` = DeltaNet key / value heads."""

    n_k: int = 0
    n_v: int = 0
    k_dim: int = 0
    v_dim: int = 0
    k: slice = slice(0, 0)
    v: slice = slice(0, 0)
    index_cuts: dict[str, tuple[int, Tensor]] = field(default_factory=dict)

    @property
    def n_k_local(self) -> int:
        return self.k.stop - self.k.start

    @property
    def n_v_local(self) -> int:
        return self.v.stop - self.v.start

    def take(self, name: str, t: Tensor) -> Tensor:
        """Checkpoint tensor ``name`` cut to this rank's shape (incl. index cuts); replicated tensors pass unchanged."""
        cut = self.index_cuts.get(name)
        if cut is None:
            return super().take(name, t)
        dim, idx = cut
        return t.index_select(dim, idx.to(t.device)).contiguous()

    def slot_plan(self, name: str) -> ShardPlan | None:
        """Slot ``name``'s head geometry as a plain :class:`ShardPlan` (global heads, this rank's heads, head width);
        None for a replicated slot."""
        if name in ("k", "v"):
            return ShardPlan(rank=self.rank, world=self.world, n_q=self.n_q, n_kv=self.n_kv, head_dim=self.head_dim,
                             q=self.q, kv=self.kv)
        if name in KEY_SLOTS:
            return ShardPlan(rank=self.rank, world=self.world, n_q=self.n_v, n_kv=self.n_k, head_dim=self.k_dim,
                             q=self.v, kv=self.k)
        if name in VALUE_SLOTS or name in GATE_SLOTS:
            hd = self.v_dim if name in VALUE_SLOTS else 1
            return ShardPlan(rank=self.rank, world=self.world, n_q=self.n_v, n_kv=self.n_v, head_dim=hd, q=self.v,
                             kv=self.v)
        if name in REPLICATED_SLOTS:
            return None
        raise KeyError(f"HybridShardPlan: unknown slot {name!r}")


def slot_plan(plan: ShardPlan | None, name: str) -> ShardPlan | None:
    """Slot ``name``'s head geometry under any ``plan`` (a GQA plan is its own); None when unsharded or replicated.
    Shard slots by THIS, not ``plan.kv``."""
    if plan is None:
        return None
    own = getattr(plan, "slot_plan", None)
    return own(name) if own is not None else plan


def local_cache(cache: CacheSpec, plan: ShardPlan | None) -> CacheSpec:
    """``cache`` with every head-sharded slot narrowed to this rank's heads; ``cache`` itself without a plan."""
    if plan is None:
        return cache
    slots = []
    for s in cache.slots:
        sub = slot_plan(plan, s.name)
        if sub is None:
            slots.append(s)
            continue
        if s.heads != sub.n_kv:
            raise ValueError(f"slot {s.name}: {s.heads} heads, the shard plan has {sub.n_kv}")
        slots.append(replace(s, width=sub.n_kv_local * s.head_dim, heads=sub.n_kv_local))
    return replace(cache, slots=tuple(slots))


def whole_cache(cache: CacheSpec, plan: ShardPlan | None) -> CacheSpec:
    """The inverse of :func:`local_cache`: every head-sharded slot widened back to its global heads."""
    if plan is None:
        return cache
    slots = []
    for s in cache.slots:
        sub = slot_plan(plan, s.name)
        slots.append(s if sub is None else replace(s, width=sub.n_kv * s.head_dim, heads=sub.n_kv))
    return replace(cache, slots=tuple(slots))


def gather_slots(slots: Slots, plan: ShardPlan | None, *, chunk_rows: int | None = None) -> Slots:
    """The whole model's slots from a rank's local ``slots`` (all-gather on the width, collective on every rank);
    ``slots`` itself without a plan."""
    if plan is None or plan.world == 1:
        return slots
    from kvt.stats.gather import gather_heads

    out: Slots = {}
    for name, per in slots.items():
        sub = slot_plan(plan, name)
        out[name] = list(per) if sub is None else [None if t is None else gather_heads(t, sub, -1, kv=True,
                                                                                       chunk_rows=chunk_rows)
                                                  for t in per]
    return out


# ------------------------------------------------------------------------------------------------- the plan
def world_error(cfg: Any, world: int) -> str | None:
    """Why ``world`` ranks cannot head-shard the Qwen3.5 of ``cfg`` (None: they can)."""
    text = _text(cfg)
    n_q, n_kv = int(text.num_attention_heads), int(text.num_key_value_heads)
    n_k, n_v = int(text.linear_num_key_heads), int(text.linear_num_value_heads)
    try:
        for r in range(world):
            q_slice(n_q, n_kv, world, r)
            q_slice(n_v, n_k, world, r)
        if world > 1:
            _even(int(text.intermediate_size), world, 0, "the MLP width")
    except (ValueError, AssertionError) as e:
        return (f"the hybrid model (attention {n_q} q / {n_kv} kv heads, DeltaNet {n_k} key / {n_v} value heads) cannot be "
                f"split over {world} tensor-parallel ranks: {e}")
    return None


def hybrid_plan(model: nn.Module, rank: int, world: int) -> HybridShardPlan:
    """The cuts of ``model`` (HF ``Qwen3_5ForCausalLM``, real or meta tensors) for ``rank`` of ``world``;
    ``ValueError`` when heads do not split."""
    text = _text(model.config)
    why = world_error(text, world)
    if why is not None:
        raise ValueError(why)
    n_q, n_kv, hd = int(text.num_attention_heads), int(text.num_key_value_heads), int(text.head_dim)
    n_k, n_v = int(text.linear_num_key_heads), int(text.linear_num_value_heads)
    dk, dv = int(text.linear_key_head_dim), int(text.linear_value_head_dim)
    q, kv = q_slice(n_q, n_kv, world, rank), kv_slice(n_kv, world, rank)
    v, k = q_slice(n_v, n_k, world, rank), kv_slice(n_k, world, rank)
    key_dim = n_k * dk
    qkv = torch.cat([torch.arange(k.start * dk, k.stop * dk), key_dim + torch.arange(k.start * dk, k.stop * dk),
                     2 * key_dim + torch.arange(v.start * dv, v.stop * dv)])
    cuts: dict[str, tuple[int, slice]] = {}
    index_cuts: dict[str, tuple[int, Tensor]] = {}
    for i, layer in enumerate(model.model.layers):
        base = f"model.layers.{i}"
        if hasattr(layer, "self_attn"):
            attn = layer.self_attn
            for proj, rows in (("q_proj", _rows(q, 2 * hd)), ("k_proj", _rows(kv, hd)), ("v_proj", _rows(kv, hd))):
                cuts[f"{base}.self_attn.{proj}.weight"] = (0, rows)
                if getattr(attn, proj).bias is not None:
                    cuts[f"{base}.self_attn.{proj}.bias"] = (0, rows)
            cuts[f"{base}.self_attn.o_proj.weight"] = (1, _rows(q, hd))
        else:
            la = layer.linear_attn
            index_cuts[f"{base}.linear_attn.in_proj_qkv.weight"] = (0, qkv)
            index_cuts[f"{base}.linear_attn.conv1d.weight"] = (0, qkv)
            if la.conv1d.bias is not None:
                index_cuts[f"{base}.linear_attn.conv1d.bias"] = (0, qkv)
            cuts[f"{base}.linear_attn.in_proj_z.weight"] = (0, _rows(v, dv))
            for name in ("in_proj_a.weight", "in_proj_b.weight", "A_log", "dt_bias"):
                cuts[f"{base}.linear_attn.{name}"] = (0, v)
            cuts[f"{base}.linear_attn.out_proj.weight"] = (1, _rows(v, dv))
        mlp = layer.mlp
        if _dense_mlp(mlp):
            inter = _even(int(mlp.gate_proj.out_features), world, rank, "the MLP width")
            for proj in ("gate_proj", "up_proj"):
                cuts[f"{base}.mlp.{proj}.weight"] = (0, inter)
                if getattr(mlp, proj).bias is not None:
                    cuts[f"{base}.mlp.{proj}.bias"] = (0, inter)
            cuts[f"{base}.mlp.down_proj.weight"] = (1, inter)
    return HybridShardPlan(rank=rank, world=world, n_q=n_q, n_kv=n_kv, head_dim=hd, q=q, kv=kv, cuts=cuts,
                           n_k=n_k, n_v=n_v, k_dim=dk, v_dim=dv, k=k, v=v, index_cuts=index_cuts)


def _cut(mod: nn.Module, leaf: str, plan: HybridShardPlan, name: str) -> None:
    """``mod.<leaf>`` replaced by this rank's cut (same module object)."""
    old = getattr(mod, leaf)
    setattr(mod, leaf, nn.Parameter(plan.take(name, old.detach()), requires_grad=old.requires_grad))


def shard_hybrid_model(model: nn.Module, *, rank: int | None = None,
                       world: int | None = None) -> HybridShardPlan | None:
    """Shard ``model`` in place over ``world`` ranks and return its :class:`HybridShardPlan` (also
    ``model._kvt_tp``); world 1 returns None, model untouched."""
    rank = tp.rank if rank is None else rank
    world = tp.world if world is None else world
    if world == 1:
        return None
    if shard_of(model) is not None:
        raise ValueError("model is already sharded")
    plan = hybrid_plan(model, rank, world)
    hd = plan.head_dim
    for i, layer in enumerate(model.model.layers):
        base = f"model.layers.{i}"
        if hasattr(layer, "self_attn"):
            attn = layer.self_attn
            _slice_linear(attn.q_proj, _rows(plan.q, 2 * hd))
            _slice_linear(attn.k_proj, _rows(plan.kv, hd))
            _slice_linear(attn.v_proj, _rows(plan.kv, hd))
            attn.o_proj = RowParallelLinear.from_linear(attn.o_proj, _rows(plan.q, hd))
            attn.num_key_value_groups = plan.n_q_local // plan.n_kv_local
            attn.register_forward_pre_hook(_input_hook, with_kwargs=True)
        else:
            la = layer.linear_attn
            pre = f"{base}.linear_attn"
            _cut(la.in_proj_qkv, "weight", plan, f"{pre}.in_proj_qkv.weight")
            _cut(la.conv1d, "weight", plan, f"{pre}.conv1d.weight")
            if la.conv1d.bias is not None:
                _cut(la.conv1d, "bias", plan, f"{pre}.conv1d.bias")
            _slice_linear(la.in_proj_z, _rows(plan.v, plan.v_dim))
            _slice_linear(la.in_proj_a, plan.v)
            _slice_linear(la.in_proj_b, plan.v)
            _cut(la, "A_log", plan, f"{pre}.A_log")
            _cut(la, "dt_bias", plan, f"{pre}.dt_bias")
            la.out_proj = RowParallelLinear.from_linear(la.out_proj, _rows(plan.v, plan.v_dim))
            la.num_k_heads, la.num_v_heads = plan.n_k_local, plan.n_v_local
            la.key_dim, la.value_dim = plan.n_k_local * plan.k_dim, plan.n_v_local * plan.v_dim
            la.conv_dim = 2 * la.key_dim + la.value_dim
            la.in_proj_qkv.out_features = la.conv_dim
            la.conv1d.in_channels = la.conv1d.out_channels = la.conv1d.groups = la.conv_dim
            la.register_forward_pre_hook(_input_hook, with_kwargs=True)
        mlp = layer.mlp
        if _dense_mlp(mlp):
            inter = plan.cuts[f"{base}.mlp.down_proj.weight"][1]
            _slice_linear(mlp.gate_proj, inter)
            _slice_linear(mlp.up_proj, inter)
            mlp.down_proj = RowParallelLinear.from_linear(mlp.down_proj, inter)
            if hasattr(mlp, "intermediate_size"):
                mlp.intermediate_size = inter.stop - inter.start
            mlp.register_forward_pre_hook(_input_hook, with_kwargs=True)
    model._kvt_tp = plan
    return plan
