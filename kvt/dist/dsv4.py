"""Tensor parallelism of DeepSeek-V4 (``kvt.models.dsv4``, ``docs/TP.md``): query heads + sinks, output groups and
lightning-indexer heads split per rank (index scores all-reduced before top-k), whole routed experts per rank (expert
parallel, FP4 packed as stored) and tensor-parallel shared experts; the one K=V head, compressors, mHC and routers
replicated (the plan's ONE replicated KV head). Streamed from the DeepSeek checkpoint names (:func:`hf_key`)."""

from __future__ import annotations

import copy
import re
import types
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from kvt.dist import tp
from kvt.dist.moe import input_hook, is_moe, linear_cuts, moe_cuts, narrow_, reduce_hook, shard_moe
from kvt.dist.shard import ShardPlan, _even, _rows, _text, kv_slice, q_slice, shard_of

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from kvt.config.schema import ModelSpec

RENAMES: tuple[tuple[re.Pattern[str], str], ...] = tuple((re.compile(a), b) for a, b in (
    (r"\.scale$", ".weight_scale_inv"),          # first: the mHC ``hc_*_scale`` leaves become ``*_hc.scale`` below
    (r"\.attn\.", ".self_attn."), (r"\.ffn\.", ".mlp."), (r"\.indexer\.compressor\.", ".compressor.indexer."),
    (r"^embed\.weight$", "embed_tokens.weight"), (r"^head\.weight$", "lm_head.weight"),
    (r"^hc_head_(fn|base|scale)$", r"hc_head.hc_\1"),
    (r"\.attn_norm\.", ".input_layernorm."), (r"\.ffn_norm\.", ".post_attention_layernorm."),
    (r"\.hc_(attn|ffn)_(fn|base|scale)$", r".\1_hc.\2"), (r"\.attn_sink$", ".sinks"),
    (r"\.indexer\.weights_proj\.", ".compressor.indexer.scorer.weights_proj."),
    (r"\.indexer\.wq_b\.", ".compressor.indexer.q_b_proj."),
    (r"\.norm\.", ".kv_norm."), (r"\.ape$", ".position_bias"), (r"\.wq_a\.", ".q_a_proj."),
    (r"\.self_attn\.wq_b\.", ".self_attn.q_b_proj."), (r"\.wkv\.", ".kv_proj."), (r"\.wgate\.", ".gate_proj."),
    (r"\.wo_a\.", ".o_a_proj."), (r"\.wo_b\.", ".o_b_proj."), (r"\.q_norm\.", ".q_a_norm."),
    (r"\.gate\.bias$", ".gate.e_score_correction_bias"),
    (r"\.(shared_experts|experts\.\d+)\.w1\.", r".\1.gate_proj."),
    (r"\.(shared_experts|experts\.\d+)\.w2\.", r".\1.down_proj."),
    (r"\.(shared_experts|experts\.\d+)\.w3\.", r".\1.up_proj."),
))
"""DeepSeek checkpoint name -> transformers name, applied in order (transformers' ``deepseek_v4`` conversion mapping
+ the FP8 ``.scale`` rename); per-expert keys come out in the ``kvt.dist.mla.EXPERT_KEY`` form and are fused there."""


def hf_key(key: str) -> str:
    """The model key of checkpoint tensor ``key`` (DeepSeek names, with or without the ``model.`` prefix)."""
    name = key.removeprefix("model.")
    for pat, rep in RENAMES:
        name = pat.sub(rep, name)
    return name if name.startswith("lm_head.") else f"model.{name}"


def shard_plan(model: nn.Module, rank: int, world: int) -> ShardPlan:
    """The :class:`ShardPlan` of a DeepSeek-V4 causal LM for ``rank``: ``n_kv = 1`` replicated, local query heads
    (whole output groups), indexer heads, experts and shared-expert columns."""
    text = _text(model.config)
    n_q, groups, hd = int(text.num_attention_heads), int(text.o_groups), int(text.head_dim)
    o_rank, n_ix, ix_dim = int(text.o_lora_rank), int(text.index_n_heads), int(text.index_head_dim)
    q, kv = q_slice(n_q, 1, world, rank), kv_slice(1, world, rank)
    g = _even(groups, world, rank, "the output groups")
    if (g.start * (n_q // groups), g.stop * (n_q // groups)) != (q.start, q.stop):
        raise ValueError(f"TP world {world}: query heads {q} are not whole output groups {g} ({n_q} heads, {groups})")
    ix = _even(n_ix, world, rank, "the indexer heads")
    cuts: dict[str, tuple[int, slice]] = {}
    for i, layer in enumerate(model.model.layers):
        base = f"model.layers.{i}"
        attn = layer.self_attn
        cuts.update(linear_cuts(attn.q_b_proj, f"{base}.self_attn.q_b_proj", 0, _rows(q, hd)))
        cuts[f"{base}.self_attn.sinks"] = (0, q)
        cuts.update(linear_cuts(attn.o_a_proj, f"{base}.self_attn.o_a_proj", 0, _rows(g, o_rank)))
        cuts.update(linear_cuts(attn.o_b_proj, f"{base}.self_attn.o_b_proj", 1, _rows(g, o_rank)))
        indexer = getattr(attn.compressor, "indexer", None)
        if indexer is not None:
            pre = f"{base}.self_attn.compressor.indexer"
            cuts.update(linear_cuts(indexer.q_b_proj, f"{pre}.q_b_proj", 0, _rows(ix, ix_dim)))
            cuts.update(linear_cuts(indexer.scorer.weights_proj, f"{pre}.scorer.weights_proj", 0, ix))
        if not is_moe(layer.mlp):
            raise ValueError(f"{base}: {type(layer.mlp).__name__} is not a routed MoE block")
        cuts.update(moe_cuts(layer.mlp, f"{base}.mlp", rank, world))
    return ShardPlan(rank=rank, world=world, n_q=n_q, n_kv=1, head_dim=hd, q=q, kv=kv, cuts=cuts)


def ep_forward(self: nn.Module, hidden_states: Tensor, input_ids: Tensor | None = None) -> Tensor:
    """The V4 MoE block's forward on an expert-parallel rank (hash or top-k routing, replicated): local experts only
    (foreign ones get the sentinel, weight 0) + this rank's shared-expert columns, then ONE all-reduce."""
    b, s, h = hidden_states.shape
    _, weights, index = self.gate(hidden_states, input_ids) if self.is_hash else self.gate(hidden_states)
    own: slice = self._kvt_ep
    local = (index >= own.start) & (index < own.stop)
    index = torch.where(local, index - own.start, torch.full_like(index, own.stop - own.start))
    weights = weights.masked_fill(~local, 0.0)
    out = self.experts(hidden_states.view(-1, h), index, weights).view(b, s, h) + self.shared_experts(hidden_states)
    return tp.reduce_from(out)


def shard_model(model: nn.Module, *, rank: int | None = None, world: int | None = None) -> ShardPlan | None:
    """Shard ``model`` (real or meta) in place over ``world`` ranks and return its plan (also ``model._kvt_tp``);
    world 1 returns None."""
    rank = tp.rank if rank is None else rank
    world = tp.world if world is None else world
    if world == 1:
        return None
    if shard_of(model) is not None:
        raise ValueError("model is already sharded")
    plan = shard_plan(model, rank, world)
    for name, (dim, s) in plan.cuts.items():
        narrow_(model, name, dim, s)
    groups = int(_text(model.config).o_groups) // world
    local_cfg = copy.copy(model.model.layers[0].self_attn.config)    # the attention reshapes into config.o_groups
    local_cfg.o_groups = groups
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        attn.num_heads = attn.num_key_value_groups = plan.n_q_local
        attn.config = local_cfg
        attn.o_a_proj.n_groups = groups
        attn.register_forward_pre_hook(input_hook, with_kwargs=True)
        attn.o_b_proj.register_forward_hook(reduce_hook)
        indexer = getattr(attn.compressor, "indexer", None)
        if indexer is not None:
            indexer.num_heads = int(indexer.scorer.weights_proj.weight.shape[0])
            indexer.scorer.register_forward_hook(reduce_hook)           # index scores: the sum over every head
        shard_moe(layer.mlp, f"model.layers.{i}.mlp", plan.cuts)
        layer.mlp.forward = types.MethodType(ep_forward, layer.mlp)
    model._kvt_tp = plan
    return plan


def load_sharded(spec: ModelSpec, cfg: PretrainedConfig, *, device: torch.device | str,
                 dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    """This rank's shard of ``spec`` on ``device`` (``kvt.dist.mla.load_sharded``: only this rank's slices and experts
    are read, FP8 / FP4 as stored); eval mode, frozen."""
    from kvt.dist.mla import load_sharded as load

    return load(spec, cfg, device=device, dtype=dtype, shard=shard_model, rename=hf_key, attn="eager")


__all__ = ["RENAMES", "ep_forward", "hf_key", "load_sharded", "shard_model", "shard_plan"]
