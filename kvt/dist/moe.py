"""Expert parallelism of a transformers MoE block over the tensor-parallel group (``docs/TP.md``; GLM-4.7-Flash
``Glm4MoeLiteMoE`` and GLM-5.3 ``GlmMoeDsaMoE``: a top-k router ``gate``, the routed ``experts`` as fused 3-D
``gate_up_proj`` [E, 2I, H] / ``down_proj`` [E, H, I] (+ ``*_scale_inv`` FP8 block scales), and a ``shared_experts``
MLP).

Rank r of ``world`` owns the contiguous experts :func:`expert_slice` (WHOLE experts, so FP8 128 x 128 blocks stay
aligned); the router (incl. ``e_score_correction_bias``) is replicated, so every rank routes every token identically
(identical inputs after the previous all-reduce). :func:`ep_forward` hands the experts module the router's top-k with
foreign experts replaced by the transformers expert-parallel SENTINEL (local id ``E_local``, routing weight 0: the
eager loop skips id ``num_experts``, the grouped / batched kernels mask ids >= ``num_experts`` when
``_is_expert_parallel``), so a rank computes exactly its local experts' weighted outputs for every routed token. The
shared experts are tensor parallel (gate / up column-parallel, down row-parallel WITHOUT its own all-reduce), and ONE
all-reduce (``tp.reduce_from``) sums routed + shared partials. Megatron's f (``tp.copy_to``) on the block input
all-reduces the input gradient once: every gradient path into the input (local experts, local routing-weight
gradients through the replicated router, the shared experts' column slice) is a partial sum.

Numerics: the same per-expert kernels on the same rows; only the order of the final sum changes (routed + shared per
rank, then over ranks), i.e. float tolerance vs TP 1.
"""

from __future__ import annotations

import types
from typing import Any

import torch
from torch import Tensor, nn

from kvt.dist import tp


def _even(n: int, world: int, rank: int, what: str) -> slice:
    if n % world:
        raise ValueError(f"TP world {world} does not divide {what} {n}")
    per = n // world
    return slice(rank * per, (rank + 1) * per)


def expert_slice(n_experts: int, world: int, rank: int) -> slice:
    """The routed experts of ``rank``: ``n_experts / world`` contiguous experts (``world`` must divide them)."""
    return _even(n_experts, world, rank, "the routed experts")


def is_moe(module: nn.Module) -> bool:
    """A transformers MoE block this module shards: a router ``gate``, a 3-D ``experts.gate_up_proj`` and
    ``shared_experts``."""
    experts = getattr(module, "experts", None)
    return (hasattr(module, "gate") and hasattr(module, "shared_experts")
            and getattr(getattr(experts, "gate_up_proj", None), "ndim", 0) == 3)


def input_hook(mod: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict] | None:
    """Forward pre-hook: Megatron's f on a block's input (first positional or ``hidden_states`` / ``x``); nothing
    without grad."""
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
    """The MoE block's forward on an expert-parallel rank (module doc): the original block's order of operations
    (router, routed experts, + shared experts on the block input), local experts only, then ONE all-reduce."""
    residuals = hidden_states
    orig_shape = hidden_states.shape
    _, weights, index = self.gate(hidden_states)
    own: slice = self._kvt_ep
    local = (index >= own.start) & (index < own.stop)
    index = torch.where(local, index - own.start, torch.full_like(index, own.stop - own.start))
    weights = weights.masked_fill(~local, 0.0)
    out = self.experts(hidden_states.view(-1, hidden_states.shape[-1]), index, weights).view(*orig_shape)
    out = out + self.shared_experts(residuals)
    return tp.reduce_from(out)


def moe_cuts(moe: nn.Module, prefix: str, rank: int, world: int) -> dict[str, tuple[int, slice]]:
    """(dim, slice) per tensor name (``prefix`` = the block's model path) that :func:`shard_moe` narrows: every
    experts tensor whose first dim is the expert count (weights, FP8 scales, activation scales) on dim 0, the shared
    experts' gate / up rows and down columns (+ FP8 scale blocks, :func:`fp8_cut`)."""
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
    """The cuts of a (FP8) linear ``name`` keeping ``s`` of its weight's ``dim`` (0 = output rows: + the bias; 1 =
    input columns): its FP8 ``weight_scale_inv`` blocks too (:func:`fp8_cut`)."""
    cuts = {f"{name}.weight": (dim, s)}
    if dim == 0 and getattr(lin, "bias", None) is not None:
        cuts[f"{name}.bias"] = (0, s)
    if lin.weight.element_size() == 1 and getattr(lin, "weight_scale_inv", None) is not None:
        cuts[f"{name}.weight_scale_inv"] = (dim, fp8_cut(lin, dim, s, name))
    return cuts


def fp8_cut(mod: nn.Module, dim: int, s: slice, name: str) -> slice:
    """The ``weight_scale_inv`` blocks of weight slice ``s`` on ``dim`` (block size ``mod.block_size``); refuses a
    slice that does not start and end on a block edge (or the weight's end)."""
    block = getattr(mod, "block_size", None)
    if block is None:
        raise ValueError(f"{name}: per-tensor FP8 scales cannot be sharded")
    b = int(block[dim])
    n = int(mod.weight.shape[dim])
    if s.start % b or (s.stop % b and s.stop != n):
        raise ValueError(f"{name}: TP slice {s.start}:{s.stop} of dim {dim} splits a {b}-wide FP8 block")
    return slice(s.start // b, -(-s.stop // b))


def shard_moe(moe: nn.Module, prefix: str, cuts: dict[str, tuple[int, slice]]) -> None:
    """Expert-parallel ``moe`` in place (module doc) after its tensors were narrowed by ``cuts`` (from
    :func:`moe_cuts`): local expert count + the sentinel flag on the experts, local width on the shared experts, the
    EP forward and Megatron's f on the block input."""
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
    """Parameter / buffer ``name`` of ``model`` replaced by its ``s`` on ``dim`` (its own contiguous tensor; a meta
    tensor stays meta); a linear's ``in_features`` / ``out_features`` follow its weight."""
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
