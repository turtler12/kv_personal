"""Head sharding of a GQA text model over the tensor-parallel group (Megatron style; ``docs/TP.md``).

Rank r of ``world`` holds the KV heads :func:`kv_slice` and the query heads :func:`q_slice` grouped with them (when
``world`` > n_kv the KV heads are replicated: rank r holds KV head ``r * n_kv // world``, as vLLM). ``q_proj`` /
``k_proj`` / ``v_proj`` and the MLP's ``gate_proj`` / ``up_proj`` are column-parallel, ``o_proj`` / ``down_proj``
row-parallel (:class:`RowParallelLinear`: local product, all-reduce, then the bias once); embeddings, ``lm_head``,
norms (incl. Qwen3's per-head-dim ``q_norm`` / ``k_norm``) and the rotary module are replicated. The residual stream
is identical on every rank after each all-reduce, so the logits are too.

**MoE blocks: expert parallel** (:func:`shard_moe_block`; ERNIE-4.5-21B-A3B, and any HF MoE block whose ``experts``
hold 3-D ``gate_up_proj`` / ``down_proj`` [experts, ...] next to a ``gate`` router, as GLM-4.7-Flash / GLM-5.3). The
router (``gate``, incl. its score-correction bias) is replicated, so every rank routes every token identically; rank r
holds the whole experts :func:`expert_slice` (every experts tensor whose first dim is the expert count is cut there)
and runs the routed tokens of its own experts only (the others' ids become HF's expert-parallel sentinel = the local
expert count, their weights 0: every HF experts implementation skips them). The shared experts (a dense MLP) are
column / row cut WITHOUT their own all-reduce (or, when their width does not split, they are not plain linears or
their down projection has a bias, run whole on rank 0 alone), so the block's output is a partial sum on every rank
and ONE all-reduce per block (a forward hook) makes it whole; Megatron's f on the block input sums the input
gradient. TP 1 is untouched.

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


def _text_geometry(cfg: Any) -> tuple[int, int, int]:
    get = getattr(cfg, "get_text_config", None)
    text = get(decoder=True) if get is not None else cfg
    n_q = int(text.num_attention_heads)
    n_kv = int(getattr(text, "num_key_value_heads", None) or n_q)
    hd = int(getattr(text, "head_dim", None) or text.hidden_size // n_q)
    return n_q, n_kv, hd


def _dense_mlp(mlp: nn.Module) -> bool:
    return all(type(getattr(mlp, n, None)) is nn.Linear for n in ("gate_proj", "up_proj", "down_proj"))


def shard_plan(model: nn.Module, rank: int, world: int) -> ShardPlan:
    """The cuts of ``model`` (a HF Qwen3 / Ministral3 / ERNIE-4.5 (MoE) causal LM, ``model.model.layers``) for
    ``rank``: heads, dense-MLP widths and (MoE blocks) whole experts + shared-expert widths (:func:`moe_cuts`)."""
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
        elif moe_experts(mlp) is not None:
            cuts.update(moe_cuts(f"{base}.mlp", mlp, rank, world))
    return ShardPlan(rank=rank, world=world, n_q=n_q, n_kv=n_kv, head_dim=hd, q=q, kv=kv, cuts=cuts)


# ------------------------------------------------------------------------------------------------- MoE: expert parallel
def moe_experts(mlp: nn.Module) -> nn.Module | None:
    """The routed-experts module of an HF MoE block (``mlp.experts`` holding a 3-D ``gate_up_proj`` [experts, ...]
    next to a ``gate`` router), else None (a dense MLP or no MLP)."""
    ex = getattr(mlp, "experts", None)
    w = getattr(ex, "gate_up_proj", None) if isinstance(ex, nn.Module) else None
    return ex if isinstance(w, Tensor) and w.ndim == 3 and getattr(mlp, "gate", None) is not None else None


def expert_slice(n_experts: int, world: int, rank: int) -> slice:
    """The routed experts of ``rank``: ``n_experts / world`` whole experts, contiguous (``world`` must divide)."""
    return _even(n_experts, world, rank, "the routed experts")


def _expert_tensors(ex: nn.Module) -> list[tuple[str, Tensor]]:
    """The experts module's own parameters and buffers whose first dim is the expert count (weights, biases, FP8
    scales), by name."""
    n = int(ex.gate_up_proj.shape[0])
    own = [*ex.named_parameters(recurse=False), *ex.named_buffers(recurse=False)]
    return [(name, t) for name, t in own if t is not None and t.ndim and int(t.shape[0]) == n]


def _shared_split(mlp: nn.Module, world: int, rank: int) -> slice | None:
    """The shared-expert width slice of ``rank``, or None when the shared experts run whole on rank 0 (their width does
    not split over ``world``, they are not plain linears, or their down projection has a bias)."""
    shared = getattr(mlp, "shared_experts", None)
    if (shared is None or not _dense_mlp(shared) or int(shared.gate_proj.out_features) % world
            or shared.down_proj.bias is not None):
        return None
    return _even(int(shared.gate_proj.out_features), world, rank, "the shared-expert width")


def moe_cuts(prefix: str, mlp: nn.Module, rank: int, world: int) -> dict[str, tuple[int, slice]]:
    """The checkpoint cuts of MoE block ``mlp`` at ``prefix`` (``model.layers.<i>.mlp``) for ``rank``: every experts
    tensor of :func:`_expert_tensors` on its expert dim, the shared experts' gate / up rows and down columns."""
    ex = moe_experts(mlp)
    if ex is None:
        raise ValueError(f"{prefix}: not an MoE block with 3-D experts")
    es = expert_slice(int(ex.gate_up_proj.shape[0]), world, rank)
    cuts = {f"{prefix}.experts.{name}": (0, es) for name, _ in _expert_tensors(ex)}
    inter = _shared_split(mlp, world, rank)
    if inter is not None:
        shared = mlp.shared_experts
        for proj in ("gate_proj", "up_proj"):
            cuts[f"{prefix}.shared_experts.{proj}.weight"] = (0, inter)
            if getattr(shared, proj).bias is not None:
                cuts[f"{prefix}.shared_experts.{proj}.bias"] = (0, inter)
        cuts[f"{prefix}.shared_experts.down_proj.weight"] = (1, inter)
    return cuts


class _LocalExperts:
    """Forward pre-hook of a sharded experts module: the global expert ids of the routed tokens become local ids
    (``id - start``), every other rank's expert the sentinel ``n`` (= the local expert count) with weight 0, which
    every HF experts implementation skips (expert parallel)."""

    def __init__(self, start: int, n: int) -> None:
        self.start, self.n = start, n

    def remap(self, idx: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
        local = idx - self.start
        inside = (local >= 0) & (local < self.n)
        return torch.where(inside, local, torch.full_like(local, self.n)), w * inside.to(w.dtype)

    def __call__(self, mod: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        if len(args) >= 3:              # (hidden_states, top_k_index, top_k_weights, ...)
            idx, w = self.remap(args[1], args[2])
            return (args[0], idx, w, *args[3:]), kwargs
        names = [k for k in kwargs if "ind" in k] + [k for k in kwargs if "weight" in k]
        if len(args) == 1 and len(names) == 2:
            idx, w = self.remap(kwargs[names[0]], kwargs[names[1]])
            return args, {**kwargs, names[0]: idx, names[1]: w}
        raise ValueError(f"{type(mod).__name__}: no (expert ids, routing weights) arguments to remap")


def _zeros_like_input(x: Tensor, *args: Any, **kwargs: Any) -> Tensor:
    """The shared experts of ranks other than 0 when they run whole on rank 0: a zero partial sum."""
    return torch.zeros_like(x)


def _reduce_output(mod: nn.Module, args: tuple, out: Any) -> Any:
    """Forward hook of an expert-parallel MoE block: the ranks' partial outputs summed (Megatron's g; a tuple output's
    first element). The output is cloned under autograd (it may be a view of the block's buffer)."""
    first = out[0] if isinstance(out, tuple) else out
    if torch.is_grad_enabled() and first.requires_grad:
        first = first.clone()
    first = tp.reduce_from(first)
    return (first, *out[1:]) if isinstance(out, tuple) else first


def shard_moe_block(mlp: nn.Module, *, rank: int, world: int) -> None:
    """Expert-parallel ``mlp`` in place (module doc): the experts tensors cut to :func:`expert_slice` (``num_experts``
    local, ids remapped by a pre-hook), the shared experts width-cut without all-reduce (or zero on ranks other than 0),
    Megatron's f on the block input and one all-reduce of its output. The router stays whole."""
    ex = moe_experts(mlp)
    if ex is None:
        raise ValueError(f"{type(mlp).__name__}: not an MoE block with 3-D experts")
    es = expert_slice(int(ex.gate_up_proj.shape[0]), world, rank)
    for name, t in _expert_tensors(ex):
        piece = _take(t.detach(), 0, es)
        if name in ex._parameters:
            ex._parameters[name] = nn.Parameter(piece, requires_grad=t.requires_grad)
        else:
            ex._buffers[name] = piece
    if isinstance(getattr(ex, "num_experts", None), int):
        ex.num_experts = es.stop - es.start
    ex._is_expert_parallel = True   # HF grouped_mm / batched_mm mask the sentinel rows only with this flag set
    ex.register_forward_pre_hook(_LocalExperts(es.start, es.stop - es.start), with_kwargs=True)
    shared = getattr(mlp, "shared_experts", None)
    inter = _shared_split(mlp, world, rank)
    if inter is not None:
        _slice_linear(shared.gate_proj, inter)
        _slice_linear(shared.up_proj, inter)
        _slice_cols(shared.down_proj, inter)
        if hasattr(shared, "intermediate_size"):
            shared.intermediate_size = inter.stop - inter.start
    elif shared is not None and rank != 0:
        shared.forward = _zeros_like_input
    mlp.register_forward_pre_hook(_input_hook, with_kwargs=True)
    mlp.register_forward_hook(_reduce_output)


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


def _slice_cols(lin: nn.Linear, cols: slice) -> None:
    """``lin`` (no bias) keeps input ``cols`` in place: a partial product, NOT all-reduced (the caller sums)."""
    if lin.bias is not None:
        raise ValueError("a partial-sum linear must have no bias")
    lin.weight = nn.Parameter(_take(lin.weight.detach(), 1, cols), requires_grad=lin.weight.requires_grad)
    lin.in_features = cols.stop - cols.start


def shard_gqa_model(model: nn.Module, *, rank: int | None = None, world: int | None = None) -> ShardPlan | None:
    """Shard ``model`` (real or meta tensors) in place over ``world`` ranks (default: the ``tp`` group) and return
    its :class:`ShardPlan` (also ``model._kvt_tp``); world 1 leaves the model untouched and returns None. Column
    slices for q / k / v (+ the local ``num_key_value_groups``) and dense-MLP gate / up, :class:`RowParallelLinear`
    for o_proj / down_proj, Megatron's f as a pre-hook on each attention and dense MLP; MoE blocks expert parallel
    (:func:`shard_moe_block`)."""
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
        elif moe_experts(mlp) is not None:
            shard_moe_block(mlp, rank=rank, world=world)
    model._kvt_tp = plan
    return plan
