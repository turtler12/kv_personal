"""Stage 1 / stage 2 under tensor parallelism (``docs/TP.md``): what the training code adds so every rank of a
head-sharded receiver runs the SAME control flow and the result is TP 1's up to float noise. Nothing here runs at
world 1 (each helper returns its input or calls the TP-1 code), so TP 1 is today's path.

* **Gradients** (:class:`GradSync`, ``kvt.train.loop``): the stage-2 :class:`~kvt.maps.trainable.TrainableMap` of a
  rank holds its OUTPUT heads' columns (lowrank ``B``, mlp ``V``, full ``W``, a trained ``y_mean``: "sliced") and the
  whole input side (``A``, ``U``, ``b1``: "shared"). Backward through the sharded receiver gives each rank the exact
  gradient of its own columns, and a partial gradient of the shared parameters (its heads' share), so the shared ones
  are all-reduced (one flat SUM). A KV head replicated over ``world / n_kv`` ranks (world > n_kv) gets a partial
  gradient on each of them (each sees only its query heads): its columns are summed over those ranks. The grad-norm
  clip then uses the GLOBAL norm (shared parameters once, sliced ones over every rank, a replicated head once), so the
  AdamW step is TP 1's.
* **Agreement**: held-out values, the stop signal and save decisions are rank 0's on every rank
  (``tp.agree_obj``); every decision that hangs on a local read (a checkpoint, a memo entry on disk) goes through
  ``tp.agree_min`` so no rank runs a forward (collectives) that another skips.
* **Checkpoints** (:class:`MainCheckpoint`, wrapped around every resume unit by ``kvt.fit``): rank 0 alone saves
  state every rank holds identically (stage 1, moments, attn_calib, rollouts); a per-rank name (:func:`rank_name`:
  the stage-2 optimizer state of this rank's columns) is saved by every rank. A load is used only when every rank
  read the same state; otherwise every rank starts that unit clean (always valid: resume is exact).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from kvt.config.keys import h16
from kvt.dist import tp

if TYPE_CHECKING:
    from kvt.dist.shard import ShardPlan
    from kvt.maps.artifact import SlotMap
    from kvt.store.checkpoint import Checkpoint
    from kvt.train.base import StopSignal

RANK_MARK = "@rank"


# ------------------------------------------------------------------------------------------------- agreement
def agree(value: Any) -> Any:
    """Rank 0's ``value`` on every rank (``value`` itself at world 1)."""
    return tp.agree_obj(value) if tp.active else value


def agree_flag(flag: bool) -> bool:
    """True on every rank iff ``flag`` holds on every rank (``flag`` at world 1)."""
    return bool(tp.agree_min(int(flag))) if tp.active else flag


def agreed_signal(stop: StopSignal) -> str:
    """``stop.requested()`` as rank 0 read it (each rank reading the stop file could see it at a different step)."""
    return agree(stop.requested() if tp.is_main else None) if tp.active else stop.requested()


def agree_map(m: SlotMap) -> SlotMap:
    """Rank 0's map on every rank (``m`` at world 1), broadcast tensor by tensor: one tensor in flight on the
    communication device, never the whole map pickled through a byte buffer (GiBs for a 128B receiver, staged on the
    GPU under NCCL while the models are resident). Every rank's map must have rank 0's structure (layers, shapes);
    each tensor keeps its device."""
    if not tp.active:
        return m
    from dataclasses import replace

    shape = [(layer.structure(), [tuple(t.shape) for t in layer.tensors().values()]) for layer in m.layers]
    if not agree_flag(agree(shape) == shape):
        raise RuntimeError("tensor-parallel ranks solved stage-1 maps of different structure")
    dev = tp.device() if tp.backend == "nccl" else torch.device("cpu")

    def own(t: Tensor | None) -> Tensor | None:
        if t is None:
            return None
        buf = t.detach().to(dev, copy=True, memory_format=torch.contiguous_format)
        return tp.broadcast(buf).to(t.device)

    layers = []
    for layer in m.layers:
        mlp = layer.mlp if layer.mlp is None else replace(layer.mlp, up=own(layer.mlp.up), b1=own(layer.mlp.b1),
                                                          down=own(layer.mlp.down))
        layers.append(replace(layer, W=own(layer.W), x_mean=own(layer.x_mean), y_mean=own(layer.y_mean), mlp=mlp))
    return replace(m, layers=tuple(layers))


def barrier() -> None:
    """Every rank reaches this point before any leaves it (rank 0's writes before it are on disk for the others)."""
    if tp.active:
        tp.agree_min(0)


# ------------------------------------------------------------------------------------------------- checkpoints
def rank_name(name: str) -> str:
    """The checkpoint name of state that differs per rank (``name`` at world 1)."""
    return name if not tp.active else f"{name}{RANK_MARK}{tp.rank}of{tp.world}"


def _state_digest(got: tuple[dict[str, Tensor], dict[str, object]] | None) -> str | None:
    if got is None:
        return None
    tensors, state = got
    return h16({"state": json.loads(json.dumps(state, sort_keys=True, default=str)),
                "tensors": sorted((k, list(t.shape)) for k, t in tensors.items())})


class MainCheckpoint:
    """A :class:`~kvt.store.checkpoint.Checkpoint` for a tensor-parallel rank (module doc): :meth:`save` writes on
    rank 0 only, or on every rank for a :func:`rank_name`; :meth:`load` returns the state only when every rank read
    the same (rank-0 names: same state digest; rank names: every rank has one). Other attributes are the wrapped
    checkpoint's."""

    def __init__(self, ckpt: Checkpoint) -> None:
        self._ckpt = ckpt

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ckpt, name)

    def save(self, name: str, tensors: Any, state: Any) -> None:
        if tp.is_main or RANK_MARK in name:
            self._ckpt.save(name, tensors, state)

    def load(self, name: str) -> tuple[dict[str, Tensor], dict[str, object]] | None:
        got = self._ckpt.load(name)
        if RANK_MARK in name:
            return got if agree_flag(got is not None) else None
        mine = _state_digest(got)
        return got if agree_flag(agree(mine) == mine) else None


def for_rank(ckpt: Checkpoint) -> Checkpoint:
    """``ckpt`` wrapped in :class:`MainCheckpoint` inside a tensor-parallel group (itself at world 1)."""
    return MainCheckpoint(ckpt) if tp.active else ckpt  # type: ignore[return-value]


# ------------------------------------------------------------------------------------------------- gradients
def _part(name: str) -> str:
    return name.rsplit("__", 1)[-1]


def sliced_parts(params: nn.Module) -> frozenset[str]:
    """The parameter parts of a TrainableMap that hold OUTPUT columns: the adapter parts whose shape follows the
    map's ``d_out`` (found on meta tensors, so no random draw is taken), plus ``y_mean``."""
    adapter, cfg = params.adapter, params.cfg   # type: ignore[attr-defined]
    with torch.random.fork_rng(devices=[]):
        a = adapter.init(cfg, torch.empty(2, 3, device="meta"))
        b = adapter.init(cfg, torch.empty(2, 5, device="meta"))
    return frozenset({k for k in a if a[k].shape != b[k].shape} | {"y_mean"})


def full_numel(params: nn.Module) -> int:
    """Trainable parameter count of the whole (TP 1) map from a rank's TrainableMap: shared parameters once, the
    sliced ones scaled from this rank's KV heads to all of them."""
    plan: ShardPlan | None = getattr(params, "tp", None)
    named = [(n, p) for n, p in params.named_parameters() if p.requires_grad]
    if plan is None:
        return sum(p.numel() for _, p in named)
    sliced = sliced_parts(params)
    loc = sum(p.numel() for n, p in named if _part(n) in sliced)
    return sum(p.numel() for n, p in named if _part(n) not in sliced) + loc * plan.n_kv // plan.n_kv_local


def _flat_sum(grads: Sequence[Tensor]) -> None:
    """All-reduce (SUM) ``grads`` in place as one flat buffer."""
    if not grads:
        return
    flat = tp.all_reduce(torch.cat([g.reshape(-1) for g in grads]))
    at = 0
    for g in grads:
        g.copy_(flat[at:at + g.numel()].view_as(g))
        at += g.numel()


class GradSync:
    """Gradient reduction and the global-norm clip of one rank's TrainableMap (module doc)."""

    def __init__(self, params: nn.Module, plan: ShardPlan) -> None:
        self.plan = plan
        sliced = sliced_parts(params)
        named = [(n, p) for n, p in params.named_parameters() if p.requires_grad]
        self.shared = [p for n, p in named if _part(n) not in sliced]
        self.sliced = [p for n, p in named if _part(n) in sliced]
        self.rep = max(1, plan.world // plan.n_kv)       # ranks holding each KV head

    def reduce(self) -> None:
        """Shared gradients summed over every rank; a replicated head's columns over the ranks that hold it."""
        _flat_sum([p.grad for p in self.shared if p.grad is not None])
        if self.rep == 1:
            return
        grads = [p.grad for p in self.sliced if p.grad is not None]
        if not grads:
            return
        h, n_kv = self.plan.kv.start, self.plan.n_kv     # one KV head per rank when replicated
        wide = []
        for g in grads:
            w = g.shape[-1]
            full = g.new_zeros(*g.shape[:-1], n_kv * w)
            full[..., h * w:(h + 1) * w] = g
            wide.append(full)
        _flat_sum(wide)
        for g, full in zip(grads, wide, strict=True):
            w = g.shape[-1]
            g.copy_(full[..., h * w:(h + 1) * w])

    def clip(self, max_norm: float) -> float:
        """``torch.nn.utils.clip_grad_norm_`` over the WHOLE map's gradients (after :meth:`reduce`); returns the norm."""
        def sq(ps: Sequence[nn.Parameter]) -> Tensor:
            gs = [p.grad.float().square().sum() for p in ps if p.grad is not None]
            return torch.stack(gs).sum() if gs else torch.zeros((), dtype=torch.float32)

        dev = next((p.device for p in (*self.shared, *self.sliced)), torch.device("cpu"))
        local = (sq(self.sliced).to(dev) / self.rep).reshape(1)
        total = sq(self.shared).to(dev) + tp.all_reduce(local)[0]
        norm = float(total.sqrt())
        coef = max_norm / (norm + 1e-6)
        if not coef >= 1.0:             # as torch: a NaN norm makes every gradient NaN
            for p in (*self.shared, *self.sliced):
                if p.grad is not None:
                    p.grad.mul_(coef)
        return norm


def grad_sync(params: nn.Module) -> GradSync | None:
    """The :class:`GradSync` of a tensor-parallel TrainableMap (``params.tp`` set, world > 1); None otherwise (the
    TP-1 loop: ``clip_grad_norm_`` as before)."""
    plan = getattr(params, "tp", None)
    return None if plan is None or plan.world == 1 else GradSync(params, plan)
