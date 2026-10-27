"""Expert parallelism of a transformers MoE block (router ``gate``, fused 3-D ``experts``, ``shared_experts``) over the
tensor-parallel group (``docs/TP.md``). Rank r owns whole contiguous experts (:func:`expert_slice`); the router is
replicated, foreign experts get the transformers EP sentinel (weight 0), the shared experts are tensor parallel, and
ONE all-reduce sums routed + shared partials. Matches TP 1 to float tolerance (only the sum order changes)."""

from __future__ import annotations

import types
from typing import Any

import torch
from torch import Tensor, nn

from kvt.dist import tp
from kvt.dist.shard import _even


def expert_slice(n_experts: int, world: int, rank: int) -> slice:
    """The routed experts of ``rank``: ``n_experts / world`` contiguous experts (``world`` must divide them)."""
    return _even(n_experts, world, rank, "the routed experts")


def is_moe(module: nn.Module) -> bool:
    """A transformers MoE block this module shards: router ``gate``, 3-D ``experts.gate_up_proj``, ``shared_experts``.
    """
    experts = getattr(module, "experts", None)
    return (hasattr(module, "gate") and hasattr(module, "shared_experts")
            and getattr(getattr(experts, "gate_up_proj", None), "ndim", 0) == 3)


def input_hook(mod: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict] | None:
    """Forward pre-hook: Megatron's f on a block's input; nothing without grad."""
    if not torch.is_grad_enabled():
        return None
    if args:
        return (tp.copy_to(args[0]), *args[1:]), kwargs
    for key in ("hidden_states", "x"):
        if key in kwargs:
            return args, {**kwargs, key: tp.copy_to(kwargs[key])}
    raise ValueError(f"{type(mod).__name__}: no input tensor to mark for tensor parallelism")


def reduce_hook(_mod: nn.Module, _args: tuple, out: Tensor) -> Tensor:
    """Forward hook of a row-parallel projection: Megatron's g (all-reduce SUM of the partial product)."""
    return tp.reduce_from(out)


def ep_forward(self: nn.Module, hidden_states: Tensor) -> Tensor:
    """The MoE block's forward on an expert-parallel rank: original order of operations, local experts only, then ONE
    all-reduce."""
    residuals = hidden_states
    orig_shape = hidden_states.shape
    bias = self._buffers.get("e_score_correction_bias")     # a router bias held by the block (Hy3), not the router
    _, weights, index = self.gate(hidden_states) if bias is None else self.gate(hidden_states, bias)
    own: slice = self._kvt_ep
    local = (index >= own.start) & (index < own.stop)
    index = torch.where(local, index - own.start, torch.full_like(index, own.stop - own.start))
    weights = weights.masked_fill(~local, 0.0)
    out = self.experts(hidden_states.view(-1, hidden_states.shape[-1]), index, weights).view(*orig_shape)
    out = out + self.shared_experts(residuals)
    return tp.reduce_from(out)


def moe_cuts(moe: nn.Module, prefix: str, rank: int, world: int) -> dict[str, tuple[int, slice]]:
    """(dim, slice) per tensor name that :func:`shard_moe` narrows: expert-dim tensors on dim 0, the shared experts'
    gate / up rows and down columns (+ FP8 scale blocks)."""
    experts = moe.experts
    n_exp = int(experts.gate_up_proj.shape[0])
    own = expert_slice(n_exp, world, rank)
    cuts: dict[str, tuple[int, slice]] = {}
    for name, t in [*experts.named_parameters(recurse=False), *experts.named_buffers(recurse=False)]:
        if t is not None and t.ndim >= 1 and int(t.shape[0]) == n_exp:
            cuts[f"{prefix}.experts.{name}"] = (0, own)
    sh = moe.shared_experts
    inter = _even(int(sh.gate_proj.weight.shape[0]), world, rank, "the shared experts' width")
    for proj, dim in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
        cuts.update(linear_cuts(getattr(sh, proj), f"{prefix}.shared_experts.{proj}", dim, inter))
    return cuts


def linear_cuts(lin: nn.Module, name: str, dim: int, s: slice) -> dict[str, tuple[int, slice]]:
    """Cuts of a (FP8) linear keeping ``s`` of its weight's ``dim`` (0 = rows + bias, 1 = columns), scales included."""
    cuts = {f"{name}.weight": (dim, s)}
    if dim == 0 and getattr(lin, "bias", None) is not None:
        cuts[f"{name}.bias"] = (0, s)
    if lin.weight.element_size() == 1 and getattr(lin, "weight_scale_inv", None) is not None:
        cuts[f"{name}.weight_scale_inv"] = (dim, fp8_cut(lin, dim, s, name))
    return cuts


def fp8_cut(mod: nn.Module, dim: int, s: slice, name: str) -> slice:
    """The ``weight_scale_inv`` blocks of weight slice ``s`` on ``dim``; refuses a slice not on block edges."""
    block = getattr(mod, "block_size", None)
    if block is None:
        raise ValueError(f"{name}: per-tensor FP8 scales cannot be sharded")
    b = int(block[dim])
    n = int(mod.weight.shape[dim])
    if s.start % b or (s.stop % b and s.stop != n):
        raise ValueError(f"{name}: TP slice {s.start}:{s.stop} of dim {dim} splits a {b}-wide FP8 block")
    return slice(s.start // b, -(-s.stop // b))


def shard_moe(moe: nn.Module, prefix: str, cuts: dict[str, tuple[int, slice]]) -> None:
    """Make ``moe`` expert-parallel in place after its tensors were narrowed by ``cuts`` (:func:`moe_cuts`)."""
    if getattr(moe, "enable_moe_fp32_combine", False):
        raise ValueError(f"{prefix}: an fp32 routed + shared combine is not supported under expert parallelism")
    experts = moe.experts
    own = cuts[f"{prefix}.experts.gate_up_proj"][1]
    experts.num_experts = own.stop - own.start
    experts._is_expert_parallel = True
    sh = moe.shared_experts
    if hasattr(sh, "intermediate_size"):
        sh.intermediate_size = int(sh.gate_proj.weight.shape[0])
    moe._kvt_ep = own
    moe.forward = types.MethodType(ep_forward, moe)
    moe.register_forward_pre_hook(input_hook, with_kwargs=True)


def narrow_(model: nn.Module, name: str, dim: int, s: slice) -> None:
    """Replace parameter / buffer ``name`` by its ``s`` on ``dim`` (contiguous; meta stays meta); a linear's feature
    counts follow."""
    mod_name, _, leaf = name.rpartition(".")
    mod = model.get_submodule(mod_name)
    old = getattr(mod, leaf)
    piece = old.narrow(dim, s.start, s.stop - s.start)
    piece = piece if piece.is_meta else piece.clone(memory_format=torch.contiguous_format)
    if leaf in mod._parameters:
        mod._parameters[leaf] = nn.Parameter(piece, requires_grad=old.requires_grad)
    else:
        mod._buffers[leaf] = piece
    if leaf == "weight" and old.ndim == 2:
        for attr, d in (("out_features", 0), ("in_features", 1)):
            if isinstance(getattr(mod, attr, None), int):
                setattr(mod, attr, int(piece.shape[d]))


def describe(moe: nn.Module) -> dict[str, Any]:
    """This rank's experts of an expert-parallel block (tests, logs)."""
    own = getattr(moe, "_kvt_ep", None)
    return {"experts": None if own is None else (own.start, own.stop), "local": int(moe.experts.num_experts)}
