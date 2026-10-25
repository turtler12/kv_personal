"""Head sharding of a GQA text model over the tensor-parallel group (Megatron style; ``docs/TP.md``).

Rank r of ``world`` holds the KV heads :func:`kv_slice` and the query heads :func:`q_slice` grouped with them (when
``world`` > n_kv the KV heads are replicated: rank r holds KV head ``r * n_kv // world``, as vLLM). ``q_proj`` /
``k_proj`` / ``v_proj`` and the MLP's ``gate_proj`` / ``up_proj`` are column-parallel, ``o_proj`` / ``down_proj``
row-parallel (:class:`RowParallelLinear`: local product, all-reduce, then the bias once); embeddings, ``lm_head``,
norms (incl. Qwen3's per-head-dim ``q_norm`` / ``k_norm``) and the rotary module are replicated. The residual stream
is identical on every rank after each all-reduce, so the logits are too.

**MoE blocks are refused** (:func:`refuse_moe`): the GQA expert-parallel path served one removed model family only
and was deleted (lily-merge 2026-10-23, docs/MIGRATION.md); GLM's MoE blocks shard in ``kvt.dist.mla`` / ``kvt.dist.moe``.

:func:`shard_gqa_model` keeps q / k / v and gate / up as plain ``nn.Linear`` holding their local rows (so
``kvt.models.gqa_decode.fuse_qkv`` fuses the local projections unchanged) and puts Megatron's f
(:meth:`~kvt.dist.group.TensorParallel.copy_to`) on the attention / MLP input as a forward pre-hook: backward
all-reduces the input gradient once per block. The row-parallel modules keep the parameter names ``weight`` /
``bias``, so a checkpoint streams into a sharded meta model by name (:meth:`ShardPlan.take`). Attention modules get
the LOCAL ``num_key_value_groups``; ``model.config`` keeps the GLOBAL geometry (a config is shared and its head counts
define ``head_dim`` for families without one); the local geometry is the :class:`ShardPlan` on ``model._kvt_tp``
(:func:`shard_of`).

``TP_DEVICE`` is the ``Placement`` device that asks ``kvt.models.gqa.load_text_model`` for a sharded load on
``tp.device()`` (:func:`tp_placement`; at world 1 a plain load on that device).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar

import torch
from torch import Tensor, nn

from kvt.dist import tp

if TYPE_CHECKING:
    from kvt.models.base import Placement

TP_DEVICE = "tp"
_M = TypeVar("_M", bound=nn.Module)


def tp_placement() -> Placement:
    """The ``Placement`` of a head-sharded model: one device, ``TP_DEVICE`` (resolved to ``tp.device()`` at load)."""
    from kvt.models.base import Placement

    return Placement(devices=(TP_DEVICE,))


def is_tp_placement(placement: Placement) -> bool:
    return tuple(placement.devices) == (TP_DEVICE,)


# ------------------------------------------------------------------------------------------------- head slices
def kv_slice(n_kv: int, world: int, rank: int) -> slice:
    """KV heads of ``rank``: an equal contiguous block when ``world`` divides n_kv; one replicated head
    ``rank * n_kv // world`` when ``world`` > n_kv (``world`` a multiple of n_kv)."""
    if world <= n_kv:
        if n_kv % world:
            raise ValueError(f"TP world {world} does not divide the {n_kv} KV heads")
        per = n_kv // world
        return slice(rank * per, (rank + 1) * per)
    if world % n_kv:
        raise ValueError(f"TP world {world} > {n_kv} KV heads must be a multiple of them")
    h = rank * n_kv // world
    return slice(h, h + 1)


def q_slice(n_q: int, n_kv: int, world: int, rank: int) -> slice:
    """Query heads of ``rank``: ``n_q / world`` contiguous heads, exactly those grouped with :func:`kv_slice`'s KV
    heads (query head j attends with KV head ``j // (n_q / n_kv)``)."""
    if n_q % world or n_q % n_kv:
        raise ValueError(f"TP world {world} must divide the {n_q} query heads (n_kv {n_kv})")
    per = n_q // world
    out = slice(rank * per, (rank + 1) * per)
    kv, group = kv_slice(n_kv, world, rank), n_q // n_kv
    if out.start // group != kv.start or (out.stop - 1) // group != kv.stop - 1:
        raise AssertionError(f"query heads {out} not grouped with KV heads {kv}")
    return out


def _even(n: int, world: int, rank: int, what: str) -> slice:
    if n % world:
        raise ValueError(f"TP world {world} does not divide {what} {n}")
    per = n // world
    return slice(rank * per, (rank + 1) * per)


def _rows(heads: slice, head_dim: int) -> slice:
    return slice(heads.start * head_dim, heads.stop * head_dim)


# ------------------------------------------------------------------------------------------------- parallel linears
class ColumnParallelLinear(nn.Module):
    """``y = x W_r^T + b_r`` with this rank's output rows ``W_r`` / ``b_r``; the input passes Megatron's f
    (``copy_input``, backward all-reduce) and ``gather_output`` all-gathers the full output on the last dim."""

    def __init__(self, weight: Tensor, bias: Tensor | None, *, gather_output: bool = False,
                 copy_input: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=weight.requires_grad)
        self.bias = None if bias is None else nn.Parameter(bias, requires_grad=bias.requires_grad)
        self.gather_output, self.copy_input = gather_output, copy_input

    @classmethod
    def from_linear(cls, linear: nn.Linear, rows: slice, **kw: Any) -> ColumnParallelLinear:
        """This rank's ``rows`` of ``linear`` (copied, so the full weight can be freed)."""
        b = None if linear.bias is None else _take(linear.bias.detach(), 0, rows)
        return _grads_as(cls(_take(linear.weight.detach(), 0, rows), b, **kw), linear)

    def forward(self, x: Tensor) -> Tensor:
        y = nn.functional.linear(tp.copy_to(x) if self.copy_input else x, self.weight, self.bias)
        return tp.gather_last(y) if self.gather_output else y


class RowParallelLinear(nn.Module):
    """``y = all_reduce(x_r W_r^T) + b``: this rank's input columns ``W_r`` of the weight, the bias (replicated)
    added once after the sum. Parameter names ``weight`` / ``bias`` as ``nn.Linear``."""

    def __init__(self, weight: Tensor, bias: Tensor | None) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=weight.requires_grad)
        self.bias = None if bias is None else nn.Parameter(bias, requires_grad=bias.requires_grad)

    @property
    def in_features(self) -> int:
        return int(self.weight.shape[1])

    @property
    def out_features(self) -> int:
        return int(self.weight.shape[0])

    @classmethod
    def from_linear(cls, linear: nn.Linear, cols: slice) -> RowParallelLinear:
        b = None if linear.bias is None else linear.bias.detach()
        return _grads_as(cls(_take(linear.weight.detach(), 1, cols), b), linear)

    def forward(self, x: Tensor) -> Tensor:
        y = tp.reduce_from(nn.functional.linear(x, self.weight))
        return y if self.bias is None else y + self.bias


def _grads_as(mod: _M, like: nn.Linear) -> _M:
    """``mod``'s weight / bias take ``like``'s ``requires_grad``."""
    mod.weight.requires_grad_(like.weight.requires_grad)
    if mod.bias is not None and like.bias is not None:
        mod.bias.requires_grad_(like.bias.requires_grad)
    return mod


def _take(t: Tensor, dim: int, s: slice) -> Tensor:
    """``t``'s ``s`` along ``dim`` as its own contiguous tensor (a meta tensor stays meta)."""
    piece = t.narrow(dim, s.start, s.stop - s.start)
    return piece if piece.is_meta else piece.clone(memory_format=torch.contiguous_format)


# ------------------------------------------------------------------------------------------------- model sharding
@dataclass(frozen=True)
class ShardPlan:
    """How one rank holds a head-sharded GQA text model: global and local head counts, the slices, and per sliced
    parameter name its (dim, slice) (:meth:`take` cuts a full checkpoint tensor to the local shape)."""

    rank: int
    world: int
    n_q: int
    n_kv: int
    head_dim: int
    q: slice
    kv: slice
    cuts: dict[str, tuple[int, slice]] = field(default_factory=dict)

    @property
    def n_q_local(self) -> int:
        return self.q.stop - self.q.start

    @property
    def n_kv_local(self) -> int:
        return self.kv.stop - self.kv.start

    def take(self, name: str, t: Tensor) -> Tensor:
        """Checkpoint tensor ``name`` (model key) cut to this rank's shape; replicated tensors pass unchanged."""
        cut = self.cuts.get(name)
        return t if cut is None else _take(t, *cut)


def shard_of(model: nn.Module) -> ShardPlan | None:
    """The :class:`ShardPlan` of a model sharded by :func:`shard_gqa_model` (None: not sharded)."""
    return getattr(model, "_kvt_tp", None)


def _text(cfg: Any) -> Any:
    get = getattr(cfg, "get_text_config", None)
    return get(decoder=True) if get is not None else cfg


def _text_geometry(cfg: Any) -> tuple[int, int, int]:
    text = _text(cfg)
    n_q = int(text.num_attention_heads)
    n_kv = int(getattr(text, "num_key_value_heads", None) or n_q)
    hd = int(getattr(text, "head_dim", None) or text.hidden_size // n_q)
    return n_q, n_kv, hd


def _dense_mlp(mlp: nn.Module) -> bool:
    return all(type(getattr(mlp, n, None)) is nn.Linear for n in ("gate_proj", "up_proj", "down_proj"))


def refuse_moe(where: str, mlp: nn.Module) -> None:
    """Refuse a GQA MLP that is not a dense gate / up / down block (an MoE block): the GQA expert-parallel path was
    removed (module doc)."""
    raise ValueError(f"{where}: {type(mlp).__name__} is not a dense MLP; tensor parallelism of a GQA MoE block is not "
                     "supported (the expert-parallel path was removed 2026-10-23, docs/MIGRATION.md)")


def shard_plan(model: nn.Module, rank: int, world: int) -> ShardPlan:
    """The cuts of ``model`` (a HF Qwen3 / Ministral3 causal LM, ``model.model.layers``) for ``rank``: heads and
    dense-MLP widths; any other MLP (an MoE block) is refused (:func:`refuse_moe`)."""
    n_q, n_kv, hd = _text_geometry(model.config)
    q, kv = q_slice(n_q, n_kv, world, rank), kv_slice(n_kv, world, rank)
    cuts: dict[str, tuple[int, slice]] = {}
    for i, layer in enumerate(model.model.layers):
        base = f"model.layers.{i}"
        attn = layer.self_attn
        for proj, rows in (("q_proj", _rows(q, hd)), ("k_proj", _rows(kv, hd)), ("v_proj", _rows(kv, hd))):
            cuts[f"{base}.self_attn.{proj}.weight"] = (0, rows)
            if getattr(attn, proj).bias is not None:
                cuts[f"{base}.self_attn.{proj}.bias"] = (0, rows)
        cuts[f"{base}.self_attn.o_proj.weight"] = (1, _rows(q, hd))
        mlp = layer.mlp
        if _dense_mlp(mlp):
            inter = _even(int(mlp.gate_proj.out_features), world, rank, "the MLP width")
            for proj in ("gate_proj", "up_proj"):
                cuts[f"{base}.mlp.{proj}.weight"] = (0, inter)
                if getattr(mlp, proj).bias is not None:
                    cuts[f"{base}.mlp.{proj}.bias"] = (0, inter)
            cuts[f"{base}.mlp.down_proj.weight"] = (1, inter)
        else:
            refuse_moe(f"{base}.mlp", mlp)
    return ShardPlan(rank=rank, world=world, n_q=n_q, n_kv=n_kv, head_dim=hd, q=q, kv=kv, cuts=cuts)


def _input_hook(mod: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict] | None:
    """Forward pre-hook: Megatron's f on a block's input (first positional or ``hidden_states`` / ``x``)."""
    if not torch.is_grad_enabled():
        return None
    if args:
        return (tp.copy_to(args[0]), *args[1:]), kwargs
    for key in ("hidden_states", "x"):
        if key in kwargs:
            return args, {**kwargs, key: tp.copy_to(kwargs[key])}
    raise ValueError(f"{type(mod).__name__}: no input tensor to mark for tensor parallelism")


def _slice_linear(lin: nn.Linear, rows: slice) -> None:
    """``lin`` keeps output ``rows`` (in place: the same module object, a new local weight / bias)."""
    lin.weight = nn.Parameter(_take(lin.weight.detach(), 0, rows), requires_grad=lin.weight.requires_grad)
    if lin.bias is not None:
        lin.bias = nn.Parameter(_take(lin.bias.detach(), 0, rows), requires_grad=lin.bias.requires_grad)
    lin.out_features = rows.stop - rows.start


def shard_gqa_model(model: nn.Module, *, rank: int | None = None, world: int | None = None) -> ShardPlan | None:
    """Shard ``model`` (real or meta tensors) in place over ``world`` ranks (default: the ``tp`` group) and return
    its :class:`ShardPlan` (also ``model._kvt_tp``); world 1 leaves the model untouched and returns None. Column
    slices for q / k / v (+ the local ``num_key_value_groups``) and dense-MLP gate / up, :class:`RowParallelLinear`
    for o_proj / down_proj, Megatron's f as a pre-hook on each attention and dense MLP; an MoE block is refused
    (:func:`refuse_moe`, raised by :func:`shard_plan`)."""
    rank = tp.rank if rank is None else rank
    world = tp.world if world is None else world
    if world == 1:
        return None
    if shard_of(model) is not None:
        raise ValueError("model is already sharded")
    plan = shard_plan(model, rank, world)
    hd = plan.head_dim
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        _slice_linear(attn.q_proj, _rows(plan.q, hd))
        _slice_linear(attn.k_proj, _rows(plan.kv, hd))
        _slice_linear(attn.v_proj, _rows(plan.kv, hd))
        attn.o_proj = RowParallelLinear.from_linear(attn.o_proj, _rows(plan.q, hd))
        attn.num_key_value_groups = plan.n_q_local // plan.n_kv_local
        for name, val in (("num_heads", plan.n_q_local), ("num_key_value_heads", plan.n_kv_local)):
            if isinstance(getattr(attn, name, None), int):
                setattr(attn, name, val)
        attn.register_forward_pre_hook(_input_hook, with_kwargs=True)
        mlp = layer.mlp
        if _dense_mlp(mlp):
            inter = plan.cuts[f"model.layers.{i}.mlp.down_proj.weight"][1]
            _slice_linear(mlp.gate_proj, inter)
            _slice_linear(mlp.up_proj, inter)
            mlp.down_proj = RowParallelLinear.from_linear(mlp.down_proj, inter)
            if hasattr(mlp, "intermediate_size"):
                mlp.intermediate_size = inter.stop - inter.start
            mlp.register_forward_pre_hook(_input_hook, with_kwargs=True)
    model._kvt_tp = plan
    return plan
