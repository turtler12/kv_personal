"""Gemma4Adapter: Gemma-4 text decoders (``gemma4_text``: Gemma-4-E2B, Gemma-4-31B), loaded text-only as
``Gemma4ForCausalLM`` from the multimodal ``Gemma4ForConditionalGeneration`` checkpoint (vision / audio towers never
built: the weights stream into a meta-device text model with the spec's ``weight_key_remap`` / ``skip_modules``), bf16.

**Architecture** (HF transformers 5.20 ``modeling_gemma4``). Layers are ``sliding_attention`` (window W: a query at
position q sees keys q - W + 1 .. q) or ``full_attention`` (``layer_types``; the 31B: 50 sliding, W 1024, 16 KV heads
x 256, and 10 full, 4 KV heads x 512; the E2B: 28 sliding, W 512, and 7 full, 1 KV head x 256 / 512). Keys are
``RoPE(k_norm(k_proj h))``, values ``v_norm(v_proj h)`` (``v_norm`` = RMS norm WITHOUT a scale); attention scaling 1.0.
Full layers of an ``attention_k_eq_v`` model (the 31B) have no ``v_proj``: value = ``v_norm(raw)`` and key =
``RoPE(k_norm(raw))`` of the SAME raw ``k_proj`` output, so value = ``v_norm(content / k_norm.weight)`` with content =
the RoPE-free key (exact up to rounding: ``content / w = raw / rms(raw)``, whose v_norm is itself). RoPE per layer
type: sliding = default RoPE, theta 1e4, over the whole head; full = HF ``proportional``, theta 1e6, partial factor
0.25 (:func:`kvt.models.rope.layer_type_rope_spec`). ``num_kv_shared_layers`` (E2B: 20): layers >= n - 20 own no K/V
and reuse the last earlier layer of their type's (``shared_kv_states``, per forward); only the first n - 20 layers have
cache entries. Logits are soft-capped: ``30 * tanh(lm_head(h) / 30)``.

**Slots** (one entry per token, every position: captures and maps see the whole sequence). On the KV-owning sliding
layers ``k_sw`` (RoPE-free key, the ``k_norm`` output with RoPE stripped in float32 at each column's token position,
rounded once to the cache dtype) and ``v_sw`` (the value); on the KV-owning full layers ``k_g`` (RoPE-free key) and,
only on a model WITHOUT ``attention_k_eq_v`` (the E2B), ``v_g`` (its value); on a k_eq_v model the full-layer value is
DERIVED from ``k_g`` in :meth:`Gemma4Adapter.from_slots` (never mapped). Feature slot ``h`` (``mapped=False``,
``trainable=False``, every layer incl. the KV-shared ones, width hidden_size): the attention input = the
``input_layernorm`` output, recorded by a pre-hook on each ``self_attn`` of every cache this adapter creates while
``record_inputs`` is True (evals turn it off on decoders). ``to_slots`` of a rebuilt (``from_slots``) cache has no
``h``.

**Routes** (explicit): kind ``gemma4`` (:attr:`Gemma4Adapter.ROUTES`, a same-kind pair) = every receiver slot reads
the source's ``h`` (every source layer); kind ``gemma4_kv`` (:class:`Gemma4KvAdapter`, a SOURCE through
:data:`kvt.models.base.CROSS_ROUTES`; the gemma-4-e2b toml, user decision 2026-10-22: KV features only) = every
receiver slot reads the source's ``k_src`` + ``v_src`` (:data:`SRC_K`: own K / V of both layer types, zero-padded to
one width) on its KV-owning layers 0 .. n - num_kv_shared_layers - 1 (the KV-shared layers duplicate them). That group
is a prefix of the source's layers, which ``reldepth_ridge.reldepth_bands`` bands like a whole source: nu = own-KV
layers nearest t * (S - 1) / (T - 1) (E2B: S = 15, nu <= 15). A ``gemma4_kv`` model records no ``h`` (no ``h`` slot).

**Caches.** Own cache layer classes (:func:`_layer_classes`), so the mask never comes from HF's cache bookkeeping:
attention runs ``GEMMA_IMPL`` (:func:`_attention`), which takes the keys a layer returns as the latest positions
ending at the last query (true for every cache here: unpadded, lower-right aligned) and applies causal + sliding-band
masking itself (blockwise for long sliding feeds, flash / lower-right causal otherwise). ``new_cache`` keeps every
position on every layer while ``record_inputs`` is True (``to_slots`` / the mapped source need all of them) and only
the last W - 1 positions on sliding layers otherwise (a decoder's prefix: HF's own sliding cache keeps W - 1).
``from_slots`` keeps only that tail on sliding layers (the earlier positions are never attended again); full layers
keep everything. ``frozen=True``: layers return ``cat(prefix, new)`` and store nothing (stage 2). No padded batches
(``left_padded_batches = False``), no packing (stage 2 runs one example per forward).

**Decoding**: by default the engine's PAGED path (:class:`kvt.models.gemma4_decode.Gemma4PagedState`: full layers
in growing pages, sliding layers in a fixed ring of pages per slot, Triton split-KV steps with the sliding window,
CUDA-graph capturable). ``paged_decode = False`` on an adapter falls back to :class:`Gemma4DecodeState`, the
fixed-capacity path: per slot a ring of W columns per sliding layer and ``capacity`` columns per full layer; one-token
eager steps under per-row masks, equal-length fills lower-right causal on the gathered window.

**Tensor parallelism** (``docs/TP.md``): :func:`load_text_model` on ``kvt.dist.shard.tp_placement()`` streams this
rank's heads into a meta model cut by :func:`shard_gemma4_model` (query heads, sliding and full KV heads, MLP width;
o_proj / down_proj row-parallel; embeddings, norms, per-layer-input modules, rotary and head replicated). The plan
(:class:`Gemma4ShardPlan`) gives each slot its own head geometry (``slot_plan``): ``k_sw`` / ``v_sw`` over the sliding
KV heads, ``k_g`` / ``v_g`` over the full-layer KV heads, ``h`` replicated.

**Not here:** capabilities (attention probes / mass / per-layer capture), packed feeds.
"""

from __future__ import annotations

import copy
import functools
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import torch
from torch import Tensor, nn

from kvt.dist.shard import ShardPlan, shard_of
from kvt.models.base import (
    CROSS_ROUTES,
    AdapterKind,
    CacheSpec,
    Capability,
    DecodeState,
    ForwardOut,
    ModelAdapter,
    NativeCache,
    Placement,
    Slot,
    Slots,
    is_shifted,
    mark_shifted,
    sdpa_first,
    shifted_feed,
)
from kvt.models.rope import RotaryCodec, layer_type_rope_spec

if TYPE_CHECKING:
    from transformers import PretrainedConfig, PreTrainedTokenizerBase

    from kvt.config.schema import ModelSpec

log = logging.getLogger(__name__)

MODEL_TYPE = "gemma4_text"
SLIDING, FULL = "sliding_attention", "full_attention"
FEATURE = "h"
"""The source feature slot (module doc)."""
FEATURES_ATTR = "_kvt_gemma4_h"
GEMMA_IMPL = "kvt_gemma4"
"""The attention every Gemma4Adapter model runs (:func:`_attention`)."""
VALUE_RENORM = True
"""Derived k_eq_v values: ``v_norm(content / k_norm.weight)`` (True) rather than the bare quotient. Natively the same
up to rounding; on a mapped key it keeps the value at the unit RMS per head the receiver's own ``v_norm`` always
gives (module doc)."""

SRC_K, SRC_V = "k_src", "v_src"
"""A KV-feature source's (:class:`Gemma4KvAdapter`) features: its RoPE-free key / value on EVERY KV-owning layer of
both types, each zero-padded to the widest type's KV width (E2B: 512 = the full layers' 1 x 512; sliding 1 x 256 +
256 zeros), so the 15 own-KV layers of the E2B form ONE feature group and nu counts own-KV layers (module doc)."""

H_ROUTES: dict[str, tuple[str, ...]] = {"k_sw": (FEATURE,), "v_sw": (FEATURE,), "k_g": (FEATURE,), "v_g": (FEATURE,)}
KV_ROUTES: dict[str, tuple[str, ...]] = {s: (SRC_K, SRC_V) for s in ("k_sw", "v_sw", "k_g", "v_g")}


# ------------------------------------------------------------------------------------------------- geometry
def text_config(hf_config: PretrainedConfig) -> PretrainedConfig:
    """The decoder (text) config of a plain or multimodal config."""
    get = getattr(hf_config, "get_text_config", None)
    return get(decoder=True) if get is not None else hf_config


@dataclass(frozen=True)
class Layout:
    """Layer structure of a ``gemma4_text`` config: ``types`` per layer, ``own`` = the KV-owning layers (0 ..
    n - num_kv_shared_layers - 1), ``sliding`` / ``full`` = the KV-owning layers of each type, ``window`` = the sliding
    window W, query heads, the KV heads x head dim of each type, ``k_eq_v`` (full layers derive V from K), hidden
    width and the soft cap of the logits (None: none)."""

    n_layers: int
    types: tuple[str, ...]
    own: tuple[int, ...]
    sliding: tuple[int, ...]
    full: tuple[int, ...]
    window: int
    n_q: int
    kv_sw: int
    hd_sw: int
    kv_g: int
    hd_g: int
    k_eq_v: bool
    hidden: int

    def is_sliding(self, layer: int) -> bool:
        return self.types[layer] == SLIDING


def layout(text: PretrainedConfig) -> Layout:
    """The :class:`Layout` of a ``gemma4_text`` config; other model types, MoE blocks, bidirectional text attention
    and layer types other than sliding / full are refused. Per-layer geometry is the config's own
    ``per_layer_config[layer]`` (what the attention modules are built from)."""
    mt = getattr(text, "model_type", None)
    if mt != MODEL_TYPE:
        raise ValueError(f"Gemma4Adapter: model_type {mt!r} is not {MODEL_TYPE!r}")
    if getattr(text, "enable_moe_block", False):
        raise ValueError("Gemma4Adapter: MoE Gemma-4 blocks are not supported (dense models only)")
    if getattr(text, "use_bidirectional_attention", None) == "all":
        raise ValueError("Gemma4Adapter: use_bidirectional_attention='all' (non-causal text) is not supported")
    n = int(text.num_hidden_layers)
    types = tuple(str(t) for t in text.layer_types)
    if len(types) != n or set(types) - {SLIDING, FULL}:
        raise ValueError(f"Gemma4Adapter: layer_types {sorted(set(types))} (x{len(types)}): need {SLIDING} / {FULL}")
    first = n - int(getattr(text, "num_kv_shared_layers", 0) or 0)
    if not 0 < first <= n:
        raise ValueError(f"Gemma4Adapter: num_kv_shared_layers leaves {first} KV-owning layers")
    own = tuple(range(first))
    for t in (SLIDING, FULL):
        if not any(types[i] == t for i in own):
            raise ValueError(f"Gemma4Adapter: no KV-owning {t} layer")
    geo: dict[str, set[tuple[int, int]]] = {SLIDING: set(), FULL: set()}
    plc = text.per_layer_config
    for i in range(n):
        c = plc[i]
        geo[types[i]].add((int(c.num_key_value_heads), int(c.head_dim)))
    if any(len(g) != 1 for g in geo.values()):
        raise ValueError(f"Gemma4Adapter: KV geometry varies inside a layer type: {geo}")
    (kv_sw, hd_sw), (kv_g, hd_g) = next(iter(geo[SLIDING])), next(iter(geo[FULL]))
    n_q = int(text.num_attention_heads)
    if n_q % kv_sw or n_q % kv_g:
        raise ValueError(f"Gemma4Adapter: {n_q} query heads not a multiple of the KV heads {kv_sw} / {kv_g}")
    return Layout(n_layers=n, types=types, own=own, sliding=tuple(i for i in own if types[i] == SLIDING),
                  full=tuple(i for i in own if types[i] == FULL), window=int(text.sliding_window), n_q=n_q,
                  kv_sw=kv_sw, hd_sw=hd_sw, kv_g=kv_g, hd_g=hd_g, k_eq_v=bool(text.attention_k_eq_v),
                  hidden=int(text.hidden_size))


def geometry(lay: Layout) -> dict[str, int]:
    """``ModelSpec.geometry`` of a layout (asserted at load)."""
    return {"layers": lay.n_layers, "kv_layers": len(lay.own), "sliding_layers": len(lay.sliding),
            "kv_heads": lay.kv_sw, "head_dim": lay.hd_sw, "global_kv_heads": lay.kv_g, "global_head_dim": lay.hd_g,
            "sliding_window": lay.window}


def _rotary(text: PretrainedConfig) -> nn.Module:
    """The model's own ``Gemma4TextRotaryEmbedding`` of ``text`` on the CPU (one frequency set per layer type)."""
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

    return Gemma4TextRotaryEmbedding(config=text)


def _shared_kv_key(name: str, lay: Layout) -> bool:
    """A checkpoint tensor of a KV-shared layer's (absent) K/V projections or norms, which HF ignores on load."""
    parts = name.split(".")
    if len(parts) < 5 or parts[:2] != ["model", "layers"] or parts[3] != "self_attn":
        return False
    return int(parts[2]) >= len(lay.own) and parts[4] in ("k_proj", "v_proj", "k_norm", "v_norm")


# ------------------------------------------------------------------------------------------------- tensor parallel
@dataclass(frozen=True)
class Gemma4ShardPlan(ShardPlan):
    """One rank's head shard of a Gemma-4 model. The inherited fields are the SLIDING layers' geometry (``n_kv`` /
    ``kv`` / ``head_dim``); ``n_kv_g`` / ``kv_g`` / ``head_dim_g`` the full layers' (query heads ``q`` are the same
    contiguous block on both types)."""

    n_kv_g: int = 0
    head_dim_g: int = 0
    kv_g: slice = slice(0, 0)

    def slot_plan(self, name: str) -> ShardPlan | None:
        """The head geometry of slot ``name`` as a plain :class:`ShardPlan` (``k_sw`` / ``v_sw``: sliding KV heads,
        ``k_g`` / ``v_g``: full-layer KV heads); None for the replicated feature ``h``."""
        if name in ("k_sw", "v_sw"):
            return ShardPlan(rank=self.rank, world=self.world, n_q=self.n_q, n_kv=self.n_kv, head_dim=self.head_dim,
                             q=self.q, kv=self.kv)
        if name in ("k_g", "v_g"):
            return ShardPlan(rank=self.rank, world=self.world, n_q=self.n_q, n_kv=self.n_kv_g,
                             head_dim=self.head_dim_g, q=self.q, kv=self.kv_g)
        if name in (FEATURE, SRC_K, SRC_V):     # source features: a source is never head-sharded
            return None
        raise KeyError(f"Gemma4ShardPlan: unknown slot {name!r}")


def gemma4_shard_plan(model: nn.Module, rank: int, world: int) -> Gemma4ShardPlan:
    """The cuts of a ``Gemma4ForCausalLM`` (real or meta) for ``rank`` of ``world``: per layer q_proj rows by the
    rank's query heads, k_proj / v_proj rows (where the layer owns them) by its KV heads of the layer's type, o_proj
    columns by its query heads, the dense MLP's width (gate / up rows, down columns)."""
    from kvt.dist.shard import _even, _rows, kv_slice, q_slice

    lay = layout(model.config)
    q, kv = q_slice(lay.n_q, lay.kv_sw, world, rank), kv_slice(lay.kv_sw, world, rank)
    q_g, kv_g = q_slice(lay.n_q, lay.kv_g, world, rank), kv_slice(lay.kv_g, world, rank)
    if q != q_g:
        raise AssertionError(f"query heads {q} != {q_g} across layer types")
    cuts: dict[str, tuple[int, slice]] = {}
    for i, layer in enumerate(model.model.layers):
        base = f"model.layers.{i}"
        attn = layer.self_attn
        full = lay.types[i] == FULL
        hd, heads = (lay.hd_g, kv_g) if full else (lay.hd_sw, kv)
        cuts[f"{base}.self_attn.q_proj.weight"] = (0, _rows(q, hd))
        for proj in ("k_proj", "v_proj"):
            if getattr(attn, proj, None) is not None:
                cuts[f"{base}.self_attn.{proj}.weight"] = (0, _rows(heads, hd))
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if getattr(getattr(attn, proj, None), "bias", None) is not None:
                raise ValueError("Gemma4ShardPlan: attention biases are not supported")
        cuts[f"{base}.self_attn.o_proj.weight"] = (1, _rows(q, hd))
        inter = _even(int(layer.mlp.gate_proj.out_features), world, rank, "the MLP width")
        cuts[f"{base}.mlp.gate_proj.weight"] = (0, inter)
        cuts[f"{base}.mlp.up_proj.weight"] = (0, inter)
        cuts[f"{base}.mlp.down_proj.weight"] = (1, inter)
    return Gemma4ShardPlan(rank=rank, world=world, n_q=lay.n_q, n_kv=lay.kv_sw, head_dim=lay.hd_sw, q=q, kv=kv,
                           cuts=cuts, n_kv_g=lay.kv_g, head_dim_g=lay.hd_g, kv_g=kv_g)


def shard_gemma4_model(model: nn.Module, *, rank: int | None = None, world: int | None = None
                       ) -> Gemma4ShardPlan | None:
    """Head-shard ``model`` in place (real or meta tensors) over ``world`` ranks (default: the ``tp`` group) and
    return its plan (also ``model._kvt_tp``); world 1 leaves it untouched (None). Column slices of q / k / v and the
    MLP gate / up (+ the attention's local ``num_key_value_groups``), :class:`~kvt.dist.shard.RowParallelLinear` for
    o_proj / down_proj, Megatron's f as a pre-hook on each attention and MLP (``kvt.dist.shard`` primitives)."""
    from kvt.dist import tp
    from kvt.dist.shard import RowParallelLinear, _input_hook, _rows, _slice_linear

    rank = tp.rank if rank is None else rank
    world = tp.world if world is None else world
    if world == 1:
        return None
    if shard_of(model) is not None:
        raise ValueError("model is already sharded")
    plan = gemma4_shard_plan(model, rank, world)
    lay = layout(model.config)
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        full = lay.types[i] == FULL
        hd, heads = (lay.hd_g, plan.kv_g) if full else (lay.hd_sw, plan.kv)
        _slice_linear(attn.q_proj, _rows(plan.q, hd))
        for proj in ("k_proj", "v_proj"):
            if getattr(attn, proj, None) is not None:
                _slice_linear(getattr(attn, proj), _rows(heads, hd))
        attn.o_proj = RowParallelLinear.from_linear(attn.o_proj, _rows(plan.q, hd))
        attn.num_key_value_groups = plan.n_q_local // (heads.stop - heads.start)
        attn.register_forward_pre_hook(_input_hook, with_kwargs=True)
        mlp = layer.mlp
        inter = plan.cuts[f"model.layers.{i}.mlp.down_proj.weight"][1]
        _slice_linear(mlp.gate_proj, inter)
        _slice_linear(mlp.up_proj, inter)
        mlp.down_proj = RowParallelLinear.from_linear(mlp.down_proj, inter)
        mlp.intermediate_size = inter.stop - inter.start
        mlp.register_forward_pre_hook(_input_hook, with_kwargs=True)
    model._kvt_tp = plan
    return plan


# ------------------------------------------------------------------------------------------------- loading
def _build(text: PretrainedConfig, dtype: torch.dtype) -> nn.Module:
    """``Gemma4ForCausalLM`` of ``text`` (call under ``torch.device("meta")`` for a weightless build)."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_config(text, dtype=dtype, attn_implementation="sdpa")
    if type(model).__name__ != "Gemma4ForCausalLM":
        raise TypeError(f"Gemma4Adapter: {type(model).__name__} built for {MODEL_TYPE}, expected Gemma4ForCausalLM")
    return model


def device_map(text: PretrainedConfig, placement: Placement, dtype: torch.dtype = torch.bfloat16) -> dict[str, str]:
    """The byte-balanced contiguous device map of a Gemma-4 text model (``kvt.models.placement.balanced_map``): the
    embeddings, the per-layer-input embedding / projection / norm (E2B) and the rotary module on the first device,
    the final norm and the (tied) head on the last, layers by parameter bytes. (``placement.device_map`` refuses the
    per-layer-input modules: no placement rule for them there.)"""
    from kvt.models.placement import balanced_map

    with torch.device("meta"):
        m = _build(text, dtype)
    seen: set[int] = set()

    def nbytes(mod: nn.Module) -> float:
        total = 0.0
        for p in mod.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel() * 2.0
        return total

    first = [n for n, _ in m.model.named_children() if n not in ("layers", "norm")]
    first_bytes = sum(nbytes(m.model.get_submodule(n)) for n in first)
    layers = [nbytes(layer) for layer in m.model.layers]
    last_bytes = nbytes(m.model.norm) + nbytes(m.lm_head)
    return balanced_map(layers, placement.devices, first_share=placement.first_share, first_bytes=first_bytes,
                        last_bytes=last_bytes, layers_prefix="model.layers",
                        first_modules=[f"model.{n}" for n in first], last_modules=["model.norm", "lm_head"])


def _load_streamed(spec: ModelSpec, text: PretrainedConfig, dmap: dict[str, str], dtype: torch.dtype, *,
                   shard: bool) -> nn.Module:
    """Meta-device text model (head-sharded first when ``shard``), every checkpoint tensor streamed to its device as
    the rank's slice (remap / skip of the spec; the KV-shared layers' K/V weights and a tied head's copy dropped), then
    the non-persistent buffers rebuilt (rotary frequencies, embedding scales), the head tied and, multi-device,
    accelerate's dispatch hooks."""
    from kvt.models.fp8_dequant import CheckpointIndex, checkpoint_dir, stream_state_dict
    from kvt.models.gqa import _set_tensor, _weights_cache
    from kvt.models.placement import module_device

    lay = layout(text)
    with torch.device("meta"):
        model = _build(text, dtype)
    plan = shard_gemma4_model(model) if shard else None
    tied = bool(getattr(text, "tie_word_embeddings", False))
    expected = set(model.state_dict())          # parameters + persistent buffers (layer_scalar)
    if tied:
        expected.discard("lm_head.weight")
    index = CheckpointIndex.of(checkpoint_dir(spec.hf_id, spec.revision, cache_dir=_weights_cache(spec)))
    loaded: set[str] = set()
    for name, t in stream_state_dict(index, dict(spec.weight_key_remap), tuple(spec.skip_modules),
                                     device_of=lambda n: module_device(dmap, n), dtype=dtype,
                                     cut_of=None if plan is None else plan.cuts.get):
        if name not in expected:
            if (tied and name == "lm_head.weight") or _shared_kv_key(name, lay):
                continue
            raise KeyError(f"{spec.name}: checkpoint tensor -> {name} has no model parameter")
        _set_tensor(model, name, t)
        loaded.add(name)
    missing = expected - loaded
    scalars = {n for n in missing if n.endswith(".layer_scalar")}
    if scalars and len(scalars) == lay.n_layers:     # an older checkpoint without them: HF's init (ones)
        log.warning("%s: no layer_scalar in the checkpoint; using ones (HF init)", spec.name)
        for n in scalars:
            _set_tensor(model, n, torch.ones(1, dtype=dtype, device=module_device(dmap, n)))
        missing -= scalars
    if missing:
        raise KeyError(f"{spec.name}: {len(missing)} model tensors not in the checkpoint, e.g. {sorted(missing)[:5]}")
    dev0 = torch.device(module_device(dmap, "model.embed_tokens"))
    model.model.rotary_emb = type(model.model.rotary_emb)(config=model.config).to(dev0)   # float32 inv_freq
    for mod in model.modules():
        if hasattr(mod, "scalar_embed_scale"):   # Gemma4TextScaledWordEmbedding: non-persistent scale buffer
            mod.embed_scale = torch.tensor(float(mod.scalar_embed_scale), dtype=dtype, device=mod.weight.device)
    if tied:
        model.lm_head.weight = model.model.embed_tokens.weight
    leftover = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    if leftover:
        raise RuntimeError(f"{spec.name}: tensors left on the meta device: {leftover[:5]}")
    if len(set(dmap.values())) > 1:
        from accelerate import dispatch_model

        dispatch_model(model, device_map=dmap, skip_keys=model._skip_keys_device_placement)
    return model


def load_text_model(spec: ModelSpec, placement: Placement, *, dtype: torch.dtype = torch.bfloat16
                    ) -> tuple[nn.Module, dict[str, str]]:
    """The frozen ``Gemma4ForCausalLM`` of ``spec`` over ``placement`` and its device map: always streamed
    (:func:`_load_streamed`; a multimodal checkpoint needs ``weight_key_remap``, e.g. ``model.language_model.`` ->
    ``model.``, and ``skip_modules`` for its towers). ``kvt.dist.shard.tp_placement()``: this rank's head shard on
    ``tp.device()`` (world 1: the whole model there)."""
    from kvt.dist import tp
    from kvt.dist.shard import is_tp_placement
    from kvt.models import registry

    if spec.weights != "bf16":
        raise ValueError(f"{spec.name}: Gemma4Adapter loads bf16 weights, not {spec.weights}")
    cfg = registry.hf_config(spec)
    text = text_config(cfg)
    registry.adapter_class(spec.adapter).cache_spec_for(spec, cfg)   # model type, rope, geometry checks before loading
    if text is not cfg and not spec.weight_key_remap:
        raise ValueError(f"{spec.name}: a multimodal checkpoint needs weight_key_remap (text model only)")
    sharded = is_tp_placement(placement) and tp.world > 1
    if is_tp_placement(placement):
        placement = Placement(devices=(str(tp.device()),))
    dmap = device_map(text, placement, dtype)
    model = _load_streamed(spec, text, dmap, dtype, shard=sharded)
    model.eval()
    model.requires_grad_(False)
    return model, dmap


# ------------------------------------------------------------------------------------------------- output head
class SoftcapHead(nn.Module):
    """The model's ``lm_head`` followed by Gemma's final-logit soft cap, ``cap * tanh(logits / cap)`` in the logits'
    dtype (HF ``Gemma4ForCausalLM.forward``'s ops, in its order). Installed AS ``model.lm_head`` (the model config's
    ``final_logit_softcapping`` then set to None), so the forward, ``get_output_embeddings()`` and stage 2's
    ``output_head`` (which rebuilds teacher logits from the head's input) all see the capped logits. ``weight`` is the
    wrapped linear's (tied: the embedding)."""

    def __init__(self, linear: nn.Module, cap: float) -> None:
        super().__init__()
        self.linear = linear
        self.cap = float(cap)

    @property
    def weight(self) -> Tensor:
        return self.linear.weight

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "weight":                 # tie_weights / re-ties set the wrapped linear's weight
            setattr(self.linear, name, value)
            return
        super().__setattr__(name, value)

    def forward(self, x: Tensor) -> Tensor:
        logits = self.linear(x)
        return torch.tanh(logits / self.cap) * self.cap


def install_softcap(model: nn.Module) -> float | None:
    """Move the config's ``final_logit_softcapping`` into a :class:`SoftcapHead` (idempotent); returns the cap."""
    if isinstance(model.lm_head, SoftcapHead):
        return model.lm_head.cap
    cap = getattr(model.config, "final_logit_softcapping", None)
    if cap is None:
        return None
    model.lm_head = SoftcapHead(model.lm_head, float(cap))
    model.config.final_logit_softcapping = None
    return float(cap)


# ------------------------------------------------------------------------------------------------- attention
def _attention(module: nn.Module, query: Tensor, key: Tensor, value: Tensor, attention_mask: Tensor | None,
               dropout: float = 0.0, scaling: float | None = None, sliding_window: int | None = None,
               **kw: Any) -> tuple[Tensor, None]:
    """``GEMMA_IMPL``. An explicit ``attention_mask`` (the decode state's per-row boolean masks) is used as given.
    Without one, the keys are the latest positions ending at the last query (every cache of this adapter): lower-right
    causal (``kvt.models.gqa`` ``_causal_attention``: flash / no mask tensor on CUDA), plus the band
    ``q - k < sliding_window`` on sliding layers whose keys reach further back than the window (:func:`_banded`).
    Returns [B, Q, H, D]."""
    from kvt.models.gqa import _causal_attention

    if attention_mask is not None:
        return _causal_attention(module, query, key, value, attention_mask.to(query.device), dropout=dropout,
                                 scaling=scaling, packed=False, **kw)
    if sliding_window is None or key.shape[2] <= int(sliding_window):   # the band never binds: max distance K - 1
        return _causal_attention(module, query, key, value, None, dropout=dropout, scaling=scaling, packed=False,
                                 **kw)
    return _banded(module, query, key, value, int(sliding_window), dropout, scaling, kw)


def _banded(module: nn.Module, query: Tensor, key: Tensor, value: Tensor, window: int, dropout: float,
            scaling: float | None, kw: dict[str, Any]) -> tuple[Tensor, None]:
    """Sliding-window attention of Q queries on K >= Q lower-right-aligned keys, ``window`` queries at a time: each
    block attends only to its keys ``[q0 - window + 1, q1]`` under the boolean causal-band mask (memory O(Q * 2W),
    not O(Q * K)). Exact: every query sees the same keys as with one whole mask."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    q, k = query.shape[2], key.shape[2]
    off = k - q
    dev = query.device
    outs = []
    for a in range(0, q, window):
        b = min(q, a + window)
        k0, k1 = max(0, off + a - window + 1), off + b
        qi = torch.arange(off + a, off + b, device=dev)[:, None]
        kj = torch.arange(k0, k1, device=dev)[None]
        mask = ((kj <= qi) & (qi - kj < window))[None, None]
        out, _ = sdpa_attention_forward(module, query[:, :, a:b], key[:, :, k0:k1], value[:, :, k0:k1], mask,
                                        dropout=dropout, scaling=scaling, **kw)
        outs.append(out)
    return torch.cat(outs, dim=1), None


def _register() -> None:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if GEMMA_IMPL not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(GEMMA_IMPL, _attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(GEMMA_IMPL, sdpa_mask)   # never used: every forward passes its masks


def _no_masks(full: Tensor | None = None, sliding: Tensor | None = None) -> dict[str, Tensor | None]:
    """The per-layer-type mask dict Gemma4TextModel takes instead of building masks from the cache."""
    return {FULL: full, SLIDING: sliding}


# ------------------------------------------------------------------------------------------------- caches
@functools.cache
def _layer_classes() -> tuple[type, type, type]:
    """(full-history, sliding-tail, frozen) cache layers, built lazily (transformers imported on first use). Each
    reports the TOKEN count it has seen as ``get_seq_length`` (the model's layer 0 is a sliding layer)."""
    from transformers.cache_utils import DynamicLayer

    class FullLayer(DynamicLayer):
        """Every position (a full layer, or a sliding layer of a cache whose slots are read). ``tap``: the last
        update's new keys / values are kept in ``new`` (streamed captures)."""

        tap = False
        new: tuple[Tensor, Tensor] | None = None

        @classmethod
        def filled(cls, keys: Tensor, values: Tensor) -> FullLayer:
            layer = cls()
            layer.lazy_initialization(keys, values)
            layer.keys, layer.values = keys, values
            return layer

        def update(self, key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
            if not self.is_initialized:
                self.lazy_initialization(key_states, value_states)
                self.keys, self.values = key_states, value_states
            else:
                self.keys = torch.cat([self.keys, key_states], dim=-2)
                self.values = torch.cat([self.values, value_states], dim=-2)
            self.new = (key_states, value_states) if self.tap else None
            return self.keys, self.values

        def get_seq_length(self, *args: Any, **kwargs: Any) -> int:
            return int(self.keys.shape[-2]) if self.is_initialized else 0

    class TailLayer(FullLayer):
        """A sliding layer keeping the last ``keep`` (= W - 1) positions; ``update`` returns the kept tail + the new
        columns (what this forward's queries attend to), as HF's ``DynamicSlidingWindowLayer``."""

        def __init__(self, keep: int) -> None:
            super().__init__()
            self.keep, self.length = int(keep), 0

        @classmethod
        def filled_tail(cls, keep: int, keys: Tensor, values: Tensor, length: int) -> TailLayer:
            layer = cls(keep)
            layer.lazy_initialization(keys, values)
            layer.keys, layer.values, layer.length = keys[..., -keep:, :], values[..., -keep:, :], int(length)
            return layer

        def update(self, key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
            if not self.is_initialized:
                self.lazy_initialization(key_states, value_states)
                k, v = key_states, value_states
            else:
                k, v = torch.cat([self.keys, key_states], dim=-2), torch.cat([self.values, value_states], dim=-2)
            self.length += int(key_states.shape[-2])
            self.keys, self.values = k[..., -self.keep:, :], v[..., -self.keep:, :]
            self.new = (key_states, value_states) if self.tap else None
            return k, v

        def get_seq_length(self, *args: Any, **kwargs: Any) -> int:
            return self.length

    class FrozenLayer(DynamicLayer):
        """A FIXED prefix (stage 2): ``update`` returns ``cat(prefix, new)`` and stores nothing; ``length`` = the
        prefix's tokens (a sliding layer holds only their tail)."""

        def __init__(self, keys: Tensor, values: Tensor, length: int) -> None:
            super().__init__()
            self.lazy_initialization(keys, values)
            self.keys, self.values, self.length = keys, values, int(length)

        def update(self, key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
            return torch.cat([self.keys, key_states], dim=-2), torch.cat([self.values, value_states], dim=-2)

        def get_seq_length(self, *args: Any, **kwargs: Any) -> int:
            return self.length

    return FullLayer, TailLayer, FrozenLayer


def _cache_of(layers: list[Any]) -> NativeCache:
    from transformers.cache_utils import Cache

    return Cache(layers=layers)


class Features:
    """The feature ``h`` a cache has seen, per layer in column order (module doc)."""

    def __init__(self, n_layers: int) -> None:
        self.parts: dict[int, list[Tensor]] = {i: [] for i in range(n_layers)}

    def add(self, layer: int, t: Tensor) -> None:
        self.parts[layer].append(t)

    def columns(self, layer: int) -> int:
        return sum(int(t.shape[1]) for t in self.parts[layer])

    def get(self, layer: int) -> Tensor:
        ps = self.parts[layer]
        if len(ps) > 1:
            ps[:] = [torch.cat(ps, dim=1)]
        return ps[0]

    def take(self, layer: int) -> Tensor | None:
        """The recorded columns of ``layer``, cleared (a streamed capture's piece)."""
        ps = self.parts[layer]
        if not ps:
            return None
        out = torch.cat(ps, dim=1) if len(ps) > 1 else ps[0]
        ps.clear()
        return out

    def repeat(self, n: int) -> None:
        for ps in self.parts.values():
            if ps:
                ps[:] = [torch.cat(ps, dim=1).repeat_interleave(n, dim=0)]


# ------------------------------------------------------------------------------------------------- adapter
class Gemma4Adapter(ModelAdapter):
    capabilities: ClassVar[Capability] = Capability.NONE
    engine: ClassVar[Literal["ring", "padded"]] = "padded"
    paged_decode: ClassVar[bool] = True
    """new_decode_state takes pool_pages (``kvt.engine.padded``; module doc, Decoding); False (tests: set it on the
    instance) = the fixed path."""
    kind: ClassVar[AdapterKind] = "gemma4"
    left_padded_batches: ClassVar[bool] = False
    ROUTES: ClassVar[Mapping[str, tuple[str, ...]]] = H_ROUTES
    """Every receiver slot reads the source's feature ``h`` (module doc)."""
    H_FEATURE: ClassVar[bool] = True
    """The adapter has the feature slot ``h`` and records it (module doc)."""
    KV_FEATURES: ClassVar[bool] = False
    """The adapter has the zero-padded own-K/V feature slots ``k_src`` / ``v_src`` (:class:`Gemma4KvAdapter`)."""
    SLOT_SCHEME: ClassVar[str] = "gemma4-fp32strip-hfeat-v1"
    """``k_sw`` / ``k_g`` = the cached key with its layer type's RoPE stripped in float32 at its token position,
    rounded once; ``v_sw`` / ``v_g`` = the cached value; ``h`` = the attention input (input_layernorm output). A k_eq_v
    receiver's full-layer value is derived from ``k_g`` (``VALUE_RENORM``)."""

    def __init__(self, spec: ModelSpec, model: nn.Module, tok: PreTrainedTokenizerBase, cache: CacheSpec,
                 placement: Placement, layer_devices: Sequence[str | torch.device], *, prefill_chunk: int | None,
                 train: bool) -> None:
        self.spec, self.model, self.tok, self.cache, self.placement = spec, model, tok, cache, placement
        self.layer_devices = tuple(torch.device(d) for d in layer_devices)
        self.prefill_chunk = prefill_chunk
        self.train_mode = train
        self.lay = layout(model.config)
        if self.lay.n_layers != cache.n_layers or len(self.layer_devices) != cache.n_layers:
            raise ValueError(f"{spec.name}: {self.lay.n_layers} layers, cache spec {cache.n_layers}, "
                             f"{len(self.layer_devices)} devices")
        self.tp = shard_of(model)   # the head shard of a tensor-parallel model (None: whole model)
        k_sw, k_g = cache.slot("k_sw"), cache.slot("k_g")
        self.codec_sw, self.codec_g = RotaryCodec(k_sw.rope, k_sw.head_dim), RotaryCodec(k_g.rope, k_g.head_dim)
        self.dtype = model.model.embed_tokens.weight.dtype
        self.softcap = model.lm_head.cap if isinstance(model.lm_head, SoftcapHead) else None
        # record h on every cache this adapter makes (to_slots needs it: stage-1 capture, the mapped arm's source);
        # kvt.evals.run turns it off on decoders (their caches then keep only the sliding tail, no h)
        self.record_inputs = True
        self._rec: Features | None = None
        for i, layer in enumerate(self._layers()):
            layer.self_attn.register_forward_pre_hook(self._recorder(i), with_kwargs=True)

    # ---------------------------------------------------------------------------------------------- geometry / load
    @classmethod
    def cache_spec_for(cls, spec: ModelSpec, hf_config: PretrainedConfig) -> CacheSpec:
        text = text_config(hf_config)
        lay = layout(text)
        want = {"k_sw": "half", "v_sw": "none", "k_g": "half"}
        if not lay.k_eq_v:
            want["v_g"] = "none"
        if cls.KV_FEATURES:
            want |= {SRC_K: "none", SRC_V: "none"}
        if cls.H_FEATURE:
            want[FEATURE] = "none"
        if dict(spec.rope) != want:
            raise ValueError(f"{spec.name}: Gemma-4 rope must be {want}, got {dict(spec.rope)}")
        got = geometry(lay)
        if dict(spec.geometry) != got:
            raise ValueError(f"{spec.name}: geometry {dict(spec.geometry)} != checkpoint {got}")
        rot = _rotary(text)
        rope_sw = layer_type_rope_spec("half", text, SLIDING, rotary=rot, rotary_dim=lay.hd_sw)
        rope_g = layer_type_rope_spec("half", text, FULL, rotary=rot, rotary_dim=lay.hd_g)
        slots = [Slot("k_sw", lay.kv_sw * lay.hd_sw, lay.kv_sw, rope_sw, lay.sliding),
                 Slot("v_sw", lay.kv_sw * lay.hd_sw, lay.kv_sw, None, lay.sliding),
                 Slot("k_g", lay.kv_g * lay.hd_g, lay.kv_g, rope_g, lay.full)]
        if not lay.k_eq_v:
            slots.append(Slot("v_g", lay.kv_g * lay.hd_g, lay.kv_g, None, lay.full))
        if cls.KV_FEATURES:
            wide = max(lay.kv_sw * lay.hd_sw, lay.kv_g * lay.hd_g)
            slots += [Slot(n, wide, 1, None, lay.own, trainable=False, mapped=False) for n in (SRC_K, SRC_V)]
        if cls.H_FEATURE:
            slots.append(Slot(FEATURE, lay.hidden, 1, None, tuple(range(lay.n_layers)), trainable=False,
                              mapped=False))
        return CacheSpec(n_layers=lay.n_layers, slots=tuple(slots))

    @classmethod
    def load(cls, spec: ModelSpec, placement: Placement, *, train: bool = False,
             prefill_chunk: int | None = None) -> Gemma4Adapter:
        """bf16 text model over ``placement`` (:func:`load_text_model`; ``tp_placement()`` = this rank's head shard),
        ``train`` = autograd-capable forwards, then the RoPE self-check (``rope_provenance``)."""
        model, dmap = load_text_model(spec, placement)
        return cls.from_model(spec, model, dmap, placement, train=train, prefill_chunk=prefill_chunk)

    @classmethod
    def from_model(cls, spec: ModelSpec, model: nn.Module, dmap: dict[str, str], placement: Placement, *,
                   train: bool = False, prefill_chunk: int | None = None) -> Gemma4Adapter:
        """Bind a loaded ``Gemma4ForCausalLM`` (any dtype; frozen here; head-sharded or whole) to its spec, tokenizer
        and devices: attention ``GEMMA_IMPL``, the soft cap moved into the head (:func:`install_softcap`), the
        CacheSpec of the local heads when sharded, then the RoPE self-check (raises on failure)."""
        from kvt.dist.shard_deltanet import local_cache
        from kvt.models import registry
        from kvt.models.placement import layer_devices

        model.eval()
        model.requires_grad_(False)
        _register()
        model.config._attn_implementation = GEMMA_IMPL
        install_softcap(model)
        cache = local_cache(cls.cache_spec_for(spec, model.config), shard_of(model))
        a = cls(spec, model, registry.load_tokenizer(spec), cache, placement, layer_devices(dmap, cache.n_layers),
                prefill_chunk=prefill_chunk, train=train)
        a.rope_provenance = a.rope_selfcheck()
        return a

    def live_rope(self, slot: str) -> tuple[Tensor, float, str]:
        """(inv_freq, attention_scaling, rope type) of the live rotary module for ``slot``'s layer type (the RoPE
        self-check's static part, :func:`kvt.models.rope.rope_selfcheck`)."""
        t = SLIDING if slot.endswith("_sw") else FULL
        rot = self.model.model.rotary_emb
        return getattr(rot, f"{t}_inv_freq"), float(getattr(rot, f"{t}_attention_scaling")), str(rot.rope_type[t])

    # ---------------------------------------------------------------------------------------------- forward
    def _layers(self) -> nn.ModuleList:
        return self.model.model.layers

    def _recorder(self, layer: int) -> Callable[..., None]:
        def hook(_m: nn.Module, args: tuple, kwargs: dict) -> None:
            if self._rec is not None:
                h = args[0] if args else kwargs["hidden_states"]
                self._rec.add(layer, h.detach())
        return hook

    def _new_cache(self, *, history: bool, tap: bool, features: bool) -> NativeCache:
        """Growable cache: sliding layers keep every position (``history``) or the last W - 1; ``tap`` = layers keep
        their last update's new columns; ``features`` = forwards on it record ``h``."""
        full_cls, tail_cls, _ = _layer_classes()
        layers = []
        for i in self.lay.own:
            layer = tail_cls(self.lay.window - 1) if self.lay.is_sliding(i) and not history else full_cls()
            layer.tap = tap
            layers.append(layer)
        cache = _cache_of(layers)
        if features and self.H_FEATURE:
            setattr(cache, FEATURES_ATTR, Features(self.lay.n_layers))
        return cache

    def new_cache(self, batch: int = 1) -> NativeCache:
        """Base-class contract: every position kept (and ``h`` recorded) while ``record_inputs``, else the sliding
        tail only (module doc)."""
        return self._new_cache(history=self.record_inputs, tap=False, features=self.record_inputs)

    def forward(self, ids: Tensor, cache: NativeCache, *, position_ids: Tensor, attention_mask: Tensor | None = None,
                logits_to_keep: int | slice = 1, hidden_layers: Sequence[int] = ()) -> ForwardOut:
        """One forward on ``cache`` (extended in place; a frozen prefix is never extended); logits soft-capped, in the
        model dtype. Unpadded rows only: a 2-D ``attention_mask`` with a zero is refused (an all-ones one is
        ignored). A position-shifted feed marks the cache. A train-mode adapter keeps autograd."""
        dev = self.input_device
        pos = position_ids if position_ids.ndim == 2 else position_ids[None]
        if attention_mask is not None and not bool(attention_mask.bool().all()):
            raise ValueError("Gemma4Adapter: padded batches are not supported (left_padded_batches = False)")
        if not is_shifted(cache) and shifted_feed(int(cache.get_seq_length()), pos, None):
            mark_shifted(cache)
        rec = getattr(cache, FEATURES_ATTR, None)
        hidden: dict[int, Tensor] = {}

        def keep(i: int) -> Callable[..., None]:
            def hook(_m: nn.Module, _args: tuple, out: Any) -> None:
                hidden[i] = out[0] if isinstance(out, tuple) else out
            return hook

        handles = [self._layers()[i].register_forward_hook(keep(i)) for i in set(hidden_layers)]
        self._rec = rec           # caches made while record_inputs (and capture caches) carry a recorder
        try:
            with (nullcontext() if self.train_mode else torch.no_grad()), sdpa_first():
                out = self.model(input_ids=ids.to(dev), past_key_values=cache, position_ids=pos.to(dev),
                                 attention_mask=_no_masks(), use_cache=True, logits_to_keep=logits_to_keep)
        finally:
            self._rec = None
            for h in handles:
                h.remove()
        return ForwardOut(logits=out.logits, cache=cache, hidden=tuple(hidden[i] for i in hidden_layers))

    def clone_cache(self, cache: NativeCache, n: int = 1) -> NativeCache:
        """Base-class contract; the recorded ``h`` is repeated too."""
        out = copy.deepcopy(cache)
        if n > 1:
            out.batch_repeat_interleave(n)
            rec = getattr(out, FEATURES_ATTR, None)
            if rec is not None:
                rec.repeat(n)
        return out

    # ---------------------------------------------------------------------------------------------- slots
    def _flat(self, x: Tensor) -> Tensor:
        """[B, H, T, D] -> [B, T, H * D]."""
        b, h, t, d = x.shape
        return x.transpose(1, 2).reshape(b, t, h * d)

    def _heads(self, x: Tensor, slot: str, dtype: torch.dtype) -> Tensor:
        """[B, T, H * D] slot tensor -> [B, H, T, D] in ``dtype``."""
        s = self.cache.slot(slot)
        b, t, w = x.shape
        if w != s.width:
            raise ValueError(f"slot {slot}: width {w} != {s.heads} x {s.head_dim}")
        return x.to(dtype).reshape(b, t, s.heads, s.head_dim).transpose(1, 2)

    def _layer_slots(self, layer: int, k: Tensor, v: Tensor, pos: Tensor, out: Slots) -> None:
        """Write layer ``layer``'s K / V columns (cache layout [B, H, m, D], token positions ``pos`` [B or 1, m]) into
        ``out``: key stripped in float32, rounded once to the cache dtype."""
        sliding = self.lay.is_sliding(layer)
        codec = self.codec_sw if sliding else self.codec_g
        ks = codec.strip(k.float(), pos.to(k.device)).to(k.dtype)
        if sliding:
            out["k_sw"][layer], out["v_sw"][layer] = self._flat(ks), self._flat(v)
        else:
            out["k_g"][layer] = self._flat(ks)
            if "v_g" in out:
                out["v_g"][layer] = self._flat(v)
        if SRC_K in out:              # the KV features, zero-padded to the common width (SRC_K)
            wide = self.cache.slot(SRC_K).width
            for name, x in ((SRC_K, ks), (SRC_V, v)):
                f = self._flat(x)
                pad = wide - int(f.shape[-1])
                out[name][layer] = torch.nn.functional.pad(f, (0, pad)) if pad else f

    def to_slots(self, cache: NativeCache, *, stride: int = 1, positions: Tensor | None = None) -> Slots:
        """Base-class contract. Every slot of a cache that kept every position; a layer that kept only the sliding
        tail (a decoder's or a rebuilt cache) gives the stride columns inside its tail only. ``h`` where recorded
        (None per layer otherwise). ``positions`` required for a marked cache."""
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        total = int(cache.get_seq_length())
        if total == 0:
            raise ValueError("the cache holds no tokens")
        b0 = int(cache.layers[0].keys.shape[0])
        if positions is None:
            if is_shifted(cache):
                raise ValueError("this cache was fed at positions other than its columns: pass positions [B, T] to "
                                 "to_slots (DECISIONS #24 B2)")
            pos = torch.arange(total)[None]
        else:
            pos = torch.as_tensor(positions).long()
            if pos.ndim != 2 or pos.shape[1] != total or pos.shape[0] not in (1, b0):
                raise ValueError(f"positions must be [B, T] = [{b0}, {total}] (or [1, {total}]), got "
                                 f"{tuple(pos.shape)}")
        cols = torch.arange(0, total, stride)
        n = self.cache.n_layers
        out: Slots = {s: [None] * n for s in self.cache.slot_names}
        for i in self.lay.own:
            layer = cache.layers[i]
            k, v = layer.keys, layer.values
            off = total - int(k.shape[2])
            sel = cols[cols >= off]
            if off or stride > 1:
                local = (sel - off).to(k.device)
                k, v = k.index_select(2, local), v.index_select(2, local)
            self._layer_slots(i, k, v, pos[:, sel], out)
        rec = getattr(cache, FEATURES_ATTR, None)
        if rec is not None and FEATURE in out:
            for i in range(n):
                if rec.columns(i) == total:
                    h = rec.get(i)
                    out[FEATURE][i] = h[:, ::stride].contiguous() if stride > 1 else h
        return out

    def capture_slots(self, ids: Tensor, *, stride: int = 1, chunk: int | None = None) -> Slots:
        """Base-class contract: the pieces of :meth:`capture_chunks` joined (``chunk`` rounded down to a multiple of
        ``stride``; None = ``prefill_chunk`` or the whole sequence)."""
        total = int(ids.shape[1])
        c = int(chunk or self.prefill_chunk or total)
        c = max(stride, c // stride * stride)
        pieces = list(self.capture_chunks(ids, stride=stride, chunk=c))
        return {s: [None if pieces[0][s][i] is None else torch.cat([p[s][i] for p in pieces], dim=1)
                    for i in range(self.cache.n_layers)] for s in pieces[0]}

    def capture_chunks(self, ids: Tensor, *, stride: int, chunk: int) -> Iterator[Slots]:
        """Base-class contract, streamed: each ``chunk``-token forward on a growing cache (sliding layers keep their
        tail only, every layer taps its new columns) yields the slots of its own columns and its ``h``."""
        if chunk % stride:
            raise ValueError(f"chunk {chunk} must be a multiple of stride {stride}")
        b, total = int(ids.shape[0]), int(ids.shape[1])
        cache = self._new_cache(history=False, tap=True, features=True)
        rec: Features | None = getattr(cache, FEATURES_ATTR, None)
        n = self.cache.n_layers
        for a in range(0, total, chunk):
            e = min(total, a + chunk)
            out: Slots = {s: [None] * n for s in self.cache.slot_names}
            with torch.no_grad():
                self.forward(ids[:, a:e], cache, position_ids=torch.arange(a, e).expand(b, -1), logits_to_keep=1)
                pos = torch.arange(a, e, stride)[None]
                for i in self.lay.own:
                    layer = cache.layers[i]
                    k, v = layer.new
                    layer.new = None
                    if stride > 1:
                        k, v = k[:, :, ::stride], v[:, :, ::stride]
                    self._layer_slots(i, k, v, pos, out)
                for i in range(n) if rec is not None else ():
                    h = rec.take(i)
                    out[FEATURE][i] = None if h is None else (h[:, ::stride].contiguous() if stride > 1 else h)
            box = [out]
            del out           # never hold the piece across a yield: the next forward replaces the tapped columns
            yield box.pop()

    def capture_bytes(self) -> tuple[int, int]:
        """Base-class contract: every own layer's K and V plus ``h`` of every layer per token; one decoder layer's
        live activations per token (~3 x the widest MLP + 6 x hidden values)."""
        elem = self.dtype.itemsize
        kv = sum(s.width * len(s.layers) for s in self.cache.slots)
        inter = max(int(layer.mlp.gate_proj.out_features) for layer in self._layers())
        return elem * kv, elem * (3 * inter + 6 * self.lay.hidden)

    def slot_rows(self, slot: str, total: int) -> int:
        """Base-class contract: ``k_sw`` / ``v_sw`` the last W - 1 positions (all :meth:`from_slots` keeps of a
        sliding layer), every other slot all ``total``."""
        return min(int(total), self.lay.window - 1) if slot in ("k_sw", "v_sw") else int(total)

    def cache_bytes(self, tokens: int) -> int:
        """Base-class contract: sliding layers hold at most W positions, full layers every one (K and V each; whole-
        model heads, an upper bound under TP). The 31B at 32k: ~3.5 GB, not the ~49 GB of every slot at stride 1."""
        lay, t = self.lay, int(tokens)
        cols = len(lay.sliding) * min(t, lay.window) * lay.kv_sw * lay.hd_sw + len(lay.full) * t * lay.kv_g * lay.hd_g
        return 2 * self.dtype.itemsize * cols

    def _derived_value(self, layer: int, content: Tensor, dtype: torch.dtype) -> Tensor:
        """A k_eq_v full layer's value [B, H, T, D] in ``dtype`` from its RoPE-free key content [B, T, H * D]:
        ``v_norm(content / k_norm.weight)`` (``VALUE_RENORM``; else the bare quotient), in float32 (module doc)."""
        attn = self._layers()[layer].self_attn
        s = self.cache.slot("k_g")
        b, t, _w = content.shape
        x = content.float().reshape(b, t, s.heads, s.head_dim).transpose(1, 2)
        x = x / attn.k_norm.weight.float().to(x.device)
        if VALUE_RENORM:
            x = attn.v_norm(x)
        return x.to(dtype)

    def from_slots(self, slots: Slots, *, positions: Tensor, dtype: torch.dtype, frozen: bool) -> NativeCache:
        """Base-class contract (module doc): sliding layers keep the last W - 1 positions (RoPE re-applied there), full
        layers every position; a k_eq_v full layer's value is derived from ``k_g`` (:meth:`_derived_value`). Slots of
        a sliding layer may hold every position or only that tail. A cache at positions other than 0..T-1 is marked."""
        full_cls, tail_cls, frozen_cls = _layer_classes()
        pos = torch.as_tensor(positions).long()
        total = int(pos.shape[-1])
        tail = min(total, self.lay.window - 1)
        layers: list[Any] = []
        for i in self.lay.own:
            dev = self.layer_devices[i]
            if self.lay.is_sliding(i):
                k, v = slots["k_sw"][i][:, -tail:], slots["v_sw"][i][:, -tail:]
                p = pos[..., -tail:].to(dev)
                kh = self.codec_sw.apply(self._heads(k.to(dev), "k_sw", dtype), p)
                vh = self._heads(v.to(dev), "v_sw", dtype)
                layers.append(frozen_cls(kh, vh, total) if frozen
                              else tail_cls.filled_tail(self.lay.window - 1, kh, vh, total))
                continue
            content = slots["k_g"][i].to(dev)
            if content.shape[1] != total:
                raise ValueError(f"layer {i}: k_g holds {content.shape[1]} positions, {total} needed")
            kh = self.codec_g.apply(self._heads(content, "k_g", dtype), pos.to(dev))
            vh = (self._derived_value(i, content, dtype) if self.lay.k_eq_v
                  else self._heads(slots["v_g"][i].to(dev), "v_g", dtype))
            layers.append(frozen_cls(kh, vh, total) if frozen else full_cls.filled(kh, vh))
        cache = _cache_of(layers)
        p = pos.cpu()
        if not bool((p == torch.arange(total)).all()):
            mark_shifted(cache)
        return cache

    # ---------------------------------------------------------------------------------------------- decode / misc
    def stage2_token_bytes(self, role: str) -> int:
        """bf16 bytes stage 2 holds per PREFIX token (``kvt.train.batching.resolve_speed``): ``"source"`` = every
        capture slot (``h`` + the own K/V: the route reads ``h``, ``to_slots`` returns all), ``"receiver"`` = the
        mapped slots at every position (the map writes them all; ``from_slots`` keeps the sliding tail)."""
        if role not in ("source", "receiver"):
            raise ValueError(f"role {role!r}")
        keep = (lambda s: True) if role == "source" else (lambda s: s.mapped)
        return sum(s.width * len(s.layers) for s in self.cache.slots if keep(s)) * 2

    def prepare_decode(self) -> None:
        """Fuse the sliding layers' q / k / v once before the engine sizes its pool (paged path; base contract)."""
        if self.paged_decode:
            from kvt.models.gqa_decode import fuse_qkv

            fuse_qkv(self.model)

    def new_decode_state(self, n_slots: int, capacity: int, *, pool_pages: int | None = None) -> DecodeState:
        """The paged state (:class:`kvt.models.gemma4_decode.Gemma4PagedState`; ``pool_pages`` = its full-layer pool,
        default every slot full) or, with ``paged_decode`` off, fixed per-slot storage (:class:`Gemma4DecodeState`)."""
        if self.paged_decode:
            from kvt.models.gemma4_decode import Gemma4PagedState

            return Gemma4PagedState(self, n_slots, capacity, pool_pages=pool_pages)   # type: ignore[return-value]
        return Gemma4DecodeState(self, n_slots, capacity)

    def decode_bytes(self) -> tuple[int, int]:
        """Base-class contract: paged = per token the full layers' K + V, per slot the sliding ring sets
        (:func:`kvt.models.gemma4_decode.decode_bytes`); fixed = per token the full layers' K + V, per slot the
        sliding rings (W + 1 columns)."""
        if self.paged_decode:
            from kvt.models.gemma4_decode import decode_bytes

            return decode_bytes(self)
        item = self.dtype.itemsize
        g, sw = self.cache.slot("k_g"), self.cache.slot("k_sw")
        per_token = 2 * g.width * len(self.lay.full) * item
        per_slot = 2 * sw.width * len(self.lay.sliding) * (self.lay.window + 1) * item
        return per_token, per_slot

    def decoder_layers(self) -> list[nn.Module]:
        return list(self._layers())

    def o_proj_inputs(self, ids: Tensor, cache: NativeCache, layers: Sequence[int]) -> list[Tensor]:
        """Last-position o_proj inputs [B, H*hd] float32 on the CPU (hd = the layer type's head dim); ``cache`` is
        extended by ``ids``. Head-sharded: every rank's query heads gathered (collective)."""
        got: dict[int, Tensor] = {}

        def pre(i: int) -> Callable[..., None]:
            def hook(_m: nn.Module, args: tuple) -> None:
                got[i] = args[0][:, -1, :].detach().float()
            return hook

        handles = [self._layers()[i].self_attn.o_proj.register_forward_pre_hook(pre(i)) for i in set(layers)]
        past = int(cache.get_seq_length())
        pos = torch.arange(past, past + ids.shape[1])[None].expand(ids.shape[0], -1)
        try:
            with torch.no_grad():
                self.forward(ids, cache, position_ids=pos)
        finally:
            for h in handles:
                h.remove()
        if self.tp is not None:
            from kvt.stats.gather import gather_heads

            return [gather_heads(got[i], self.tp, -1, kv=False).cpu() for i in layers]
        return [got[i].cpu() for i in layers]


class Gemma4KvAdapter(Gemma4Adapter):
    """:class:`Gemma4Adapter` whose features for a ``gemma4`` receiver are its own K/V on its KV-owning layers
    (``k_src`` / ``v_src``, :data:`SRC_K`; :data:`KV_ROUTES`, module doc), without ``h``: a source-side kind
    (``ModelSpec.adapter = "gemma4_kv"``), routed through ``CROSS_ROUTES``. As a model of its own (natives, decoding)
    it is the plain adapter."""

    kind: ClassVar[AdapterKind] = "gemma4_kv"
    ROUTES: ClassVar[Mapping[str, tuple[str, ...]]] = KV_ROUTES
    H_FEATURE: ClassVar[bool] = False
    KV_FEATURES: ClassVar[bool] = True
    SLOT_SCHEME: ClassVar[str] = "gemma4-fp32strip-kvfeat-v1"


CROSS_ROUTES[("gemma4_kv", "gemma4")] = KV_ROUTES

KVH_ROUTES: dict[str, tuple[str, ...]] = {**KV_ROUTES, "v_sw": (FEATURE,)}
"""``gemma4_kvh``: the sliding VALUES read the source's ``h`` (all its layers), every other slot its own K/V (2026-10-23:
on E2B -> 31B the KV-mapped ``v_sw`` alone cost +3.5 nats of boundary NLL while the keys were near native)."""


class Gemma4KvhAdapter(Gemma4Adapter):
    """:class:`Gemma4Adapter` with both feature kinds (``k_src`` / ``v_src`` on the KV-owning layers and ``h`` on every
    layer) routed per target slot by :data:`KVH_ROUTES` (two feature groups): a source-side kind (``ModelSpec.adapter
    = "gemma4_kvh"``) through ``CROSS_ROUTES``. As a model of its own (natives, decoding) it is the plain adapter."""

    kind: ClassVar[AdapterKind] = "gemma4_kvh"
    ROUTES: ClassVar[Mapping[str, tuple[str, ...]]] = KVH_ROUTES
    H_FEATURE: ClassVar[bool] = True
    KV_FEATURES: ClassVar[bool] = True
    SLOT_SCHEME: ClassVar[str] = "gemma4-fp32strip-kvhfeat-v1"


CROSS_ROUTES[("gemma4_kvh", "gemma4")] = KVH_ROUTES


# ------------------------------------------------------------------------------------------------- decode state
class _Call:
    """What one decode-state forward reads and writes, shared by every layer: ``rows`` [k] its slots, ``view`` = the
    same rows as a slice (reads are views) or None (gathers). ``step``: ``lens`` [k] each row's position (= the column
    written; inactive rows write the scratch column), ``active`` [k], ``width`` = full-layer columns read, ``ring`` =
    sliding-ring columns read. ``fill``: ``start`` / ``n`` = the rows' common length and the new tokens."""

    def __init__(self) -> None:
        self.mode = "step"
        self._on: dict[torch.device, dict[str, Tensor]] = {}

    def step(self, rows: Tensor, view: slice, lens: Tensor, active: Tensor, width: int, ring: int) -> None:
        self.mode, self.rows, self.view, self.lens, self.active = "step", rows, view, lens, active
        self.width, self.ring = width, ring
        self._on = {}

    def fill(self, rows: Tensor, view: slice | None, start: int, n: int) -> None:
        self.mode, self.rows, self.view, self.start, self.n = "fill", rows, view, start, n
        self._on = {}

    def on(self, device: torch.device, name: str) -> Tensor:
        """``rows`` / ``lens`` / ``active`` on ``device`` (copied once per device and call)."""
        per = self._on.setdefault(device, {})
        if name not in per:
            per[name] = getattr(self, name).to(device)
        return per[name]

    def get(self, buf: Tensor) -> Tensor:
        """The rows of ``buf`` (dim 0 = slots) this call reads: a view for a slice, else a gather."""
        return buf[self.view] if self.view is not None else buf.index_select(0, self.on(buf.device, "rows"))


@functools.cache
def _decode_classes() -> tuple[type, type]:
    """(full-layer columns, sliding ring) decode-state cache layers, built lazily."""
    from transformers.cache_utils import CacheLayerMixin

    class _Slots(CacheLayerMixin):
        is_sliding = False

        def __init__(self, keys: Tensor, values: Tensor, call: _Call, size: int) -> None:
            super().__init__()
            self.keys, self.values, self.call, self.size = keys, values, call, int(size)
            self.dtype, self.device = keys.dtype, keys.device
            self.is_initialized = True

        def lazy_initialization(self, *args: Any, **kwargs: Any) -> None:
            return None

        def get_seq_length(self, *args: Any, **kwargs: Any) -> int:   # not read (positions are always passed)
            c = self.call
            if c.mode == "fill":
                return int(getattr(c, "start", 0))
            lens = getattr(c, "lens", None)
            return 0 if lens is None or not lens.numel() else int(lens.max())

        def get_mask_sizes(self, *args: Any, **kwargs: Any) -> tuple[int, int]:
            raise NotImplementedError("Gemma4DecodeState passes its own masks")

        def get_max_length(self) -> int:
            return self.size

    class _Columns(_Slots):
        """A full layer: column = token position (``size`` = capacity; column ``size`` = scratch)."""

        def update(self, key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
            c = self.call
            rows = c.on(self.device, "rows")
            out = []
            for buf, new in ((self.keys, key_states), (self.values, value_states)):
                if c.mode == "step":
                    lens, act = c.on(self.device, "lens"), c.on(self.device, "active")
                    buf[rows, :, torch.where(act, lens, self.size)] = new[:, :, 0].to(buf.dtype)
                    out.append(c.get(buf[:, :, :c.width]))
                else:
                    cols = torch.arange(c.start, c.start + c.n, device=self.device)
                    buf[rows[:, None], :, cols[None]] = new.transpose(1, 2).to(buf.dtype)
                    out.append(c.get(buf[:, :, :c.start + c.n]))
            return out[0], out[1]

    class _Ring(_Slots):
        """A sliding layer: position p in column ``p % W`` (``size`` = W; column W = scratch). A step writes then
        returns the ring under the per-row mask; a fill returns the window before ``start`` in position order + the new
        tokens (lower-right banded attention), then writes the last W new tokens."""

        def update(self, key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
            c, w = self.call, self.size
            rows = c.on(self.device, "rows")
            out = []
            for buf, new in ((self.keys, key_states), (self.values, value_states)):
                if c.mode == "step":
                    lens, act = c.on(self.device, "lens"), c.on(self.device, "active")
                    buf[rows, :, torch.where(act, lens % w, w)] = new[:, :, 0].to(buf.dtype)
                    out.append(c.get(buf[:, :, :c.ring]))
                    continue
                s0 = max(0, c.start - (w - 1))
                got = new.to(buf.dtype)
                if c.start > s0:
                    idx = torch.arange(s0, c.start, device=self.device) % w
                    got = torch.cat([c.get(buf).index_select(2, idx), got], dim=2)
                sel = torch.arange(max(0, c.n - w), c.n, device=self.device)
                buf[rows[:, None], :, ((c.start + sel) % w)[None]] = new[:, :, sel].transpose(1, 2).to(buf.dtype)
                out.append(got)
            return out[0], out[1]

    return _Columns, _Ring


class Gemma4DecodeState:
    """Fixed per-slot decode storage of a :class:`Gemma4Adapter` (``kvt.models.base.DecodeState``; the engine's
    fixed-capacity path, ``kvt/engine/padded.py`` ``_Fixed``): per KV-owning layer, on its device, keys / values
    [n_slots, kv heads, columns + 1, head dim] in the model dtype; sliding layers a ring of W columns, full layers
    ``capacity`` columns (the extra column = scratch for inactive rows). Every forward is the model's own on a
    transformers ``Cache`` whose layers serve these buffers; ``step`` passes per-row boolean masks per layer type
    (full: columns <= the row's position; ring: columns <= it, or all once the row has W tokens), ``fill`` none (the
    keys are lower-right aligned: :func:`_attention`). Rows of a ``fill`` share one length per forward (one forward per
    distinct prompt length). Not CUDA-graph capturable."""

    graphable = False

    def __init__(self, adapter: Gemma4Adapter, n_slots: int, capacity: int) -> None:
        if n_slots < 1 or capacity < 1:
            raise ValueError("n_slots and capacity must be >= 1")
        _register()
        self.adapter, self.model = adapter, adapter.model
        self.n_slots, self.capacity = int(n_slots), int(capacity)
        self.window = adapter.lay.window
        self._len = torch.zeros(self.n_slots, dtype=torch.long)
        self._call = _Call()
        cols_cls, ring_cls = _decode_classes()
        dt = adapter.dtype
        layers: list[Any] = []
        for i in adapter.lay.own:
            dev = adapter.layer_devices[i]
            sliding = adapter.lay.is_sliding(i)
            s = adapter.cache.slot("k_sw" if sliding else "k_g")
            size = self.window if sliding else self.capacity
            shape = (self.n_slots, s.heads, size + 1, s.head_dim)
            cls = ring_cls if sliding else cols_cls
            layers.append(cls(torch.zeros(shape, dtype=dt, device=dev), torch.zeros(shape, dtype=dt, device=dev),
                              self._call, size))
        self._layers = layers
        self._cache = _cache_of(layers)

    # ---------------------------------------------------------------------------------------------- protocol
    def lengths(self) -> Tensor:
        return self._len.clone()

    def insert(self, slot: int, prefix: NativeCache, length: int, *, row: int = 0) -> None:
        """Protocol contract: batch row ``row`` of an unpadded cache of this adapter (``new_cache`` / ``prefill`` /
        ``from_slots``) into ``slot``; ``length`` must be every token it holds (a sliding layer may hold only its
        tail, which is all the ring needs)."""
        if is_shifted(prefix):
            raise ValueError("decode-state prefixes must hold positions 0..length-1 (DECISIONS #24 B2)")
        held = int(prefix.get_seq_length())
        if length != held:
            raise ValueError(f"insert takes the whole prefix: length {length} != the {held} tokens it holds")
        if not 0 < length <= self.capacity:
            raise ValueError(f"prefix length {length} outside (0, capacity {self.capacity}]")
        w = self.window
        with torch.no_grad():
            for i, layer in zip(self.adapter.lay.own, self._layers, strict=True):
                src = prefix.layers[i]
                kept = int(src.keys.shape[2])
                if self.adapter.lay.is_sliding(i):
                    m = min(kept, w)
                    cols = (torch.arange(length - m, length) % w).to(layer.keys.device)
                    layer.keys[slot][:, cols] = src.keys[row, :, kept - m:].to(layer.keys)
                    layer.values[slot][:, cols] = src.values[row, :, kept - m:].to(layer.values)
                else:
                    if kept != length:
                        raise ValueError(f"layer {i}: a full layer holds {kept} of {length} positions")
                    layer.keys[slot, :, :length] = src.keys[row].to(layer.keys)
                    layer.values[slot, :, :length] = src.values[row].to(layer.values)
        self._len[slot] = length

    def extend(self, slot: int, ids: Tensor) -> Tensor:
        """Protocol contract: :meth:`fill` of one row at the slot's length."""
        return self.fill([slot], [ids], int(self._len[slot]))[0]

    def fill(self, slots: Sequence[int], prompts: Sequence[Tensor], start: int = 0) -> Tensor:
        """Protocol contract: one forward per distinct prompt length; ``start`` > 0 requires every slot to hold exactly
        ``start`` tokens. Returns each prompt's next-token logits [k, V] fp32."""
        prompts = [torch.as_tensor(p).long().reshape(-1).cpu() for p in prompts]
        by_len: dict[int, list[int]] = {}
        for j, p in enumerate(prompts):
            by_len.setdefault(int(p.numel()), []).append(j)
        out: list[Tensor | None] = [None] * len(prompts)
        for n, js in by_len.items():
            rows = torch.tensor([slots[j] for j in js], dtype=torch.long)
            if n < 1 or start + n > self.capacity:
                raise ValueError(f"slots {rows.tolist()}: {start} + {n} tokens outside capacity {self.capacity}")
            if start and bool((self._len[rows] != start).any()):
                raise ValueError(f"slots {rows.tolist()} hold {self._len[rows].tolist()} tokens, not start={start}")
            pos = (start + torch.arange(n))[None].expand(len(js), n)
            view = slice(int(rows[0]), int(rows[0]) + 1) if len(js) == 1 else None
            self._call.fill(rows, view, start, n)
            logits = self._run(torch.stack([prompts[j] for j in js]), pos, None, None)
            self._len[rows] = start + n
            for j, row in zip(js, logits, strict=True):
                out[j] = row
        return torch.stack(out)   # type: ignore[arg-type]

    def step(self, ids: Tensor, active: Tensor) -> Tensor:
        """Protocol contract, on the first ``w = len(ids)`` slots: one token each, logits [w, V] fp32."""
        act = torch.as_tensor(active).bool().cpu().reshape(-1)
        w = int(act.numel())
        lens = self._len[:w]
        if bool((lens[act] >= self.capacity).any()):
            raise ValueError("decode state capacity exceeded")
        width = int(lens[act].max()) + 1 if bool(act.any()) else 1
        ring = min(self.window, width)
        self._call.step(torch.arange(w), slice(0, w), lens.clone(), act, width, ring)
        full_keys, ring_keys = torch.arange(width)[None], torch.arange(ring)[None]
        mask_full = torch.where(act[:, None], full_keys <= lens[:, None], full_keys == 0)[:, None, None]
        seen = (ring_keys <= lens[:, None]) | (lens[:, None] >= self.window - 1)
        mask_ring = torch.where(act[:, None], seen, ring_keys == 0)[:, None, None]
        logits = self._run(torch.as_tensor(ids).reshape(w, 1), torch.where(act, lens, 0)[:, None], mask_full,
                           mask_ring)
        self._len[:w] += act.long()
        return logits

    def compile_step(self, forward: Any) -> None:
        """Protocol contract: not graphable (host-side lengths)."""
        raise NotImplementedError("Gemma4DecodeState steps are eager")

    def evict(self, slot: int) -> None:
        self._len[slot] = 0

    # ---------------------------------------------------------------------------------------------- forward
    def _run(self, ids: Tensor, pos: Tensor, mask_full: Tensor | None, mask_ring: Tensor | None) -> Tensor:
        """The model's forward of ``ids`` [k, T] at ``pos`` [k, T] on the call's rows -> last-position logits [k, V]
        fp32 (soft-capped). Masks: [k, 1, 1, W] boolean per layer type (steps), None = lower-right (fills)."""
        dev = self.adapter.input_device
        masks = _no_masks(None if mask_full is None else mask_full.to(dev),
                          None if mask_ring is None else mask_ring.to(dev))
        with torch.no_grad(), sdpa_first():
            out = self.model(input_ids=ids.to(dev), position_ids=pos.to(dev), past_key_values=self._cache,
                             attention_mask=masks, use_cache=True, logits_to_keep=1)
        return out.logits[:, -1].float()
