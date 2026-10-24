"""Qwen35Adapter: the Qwen3.5 hybrid (``qwen3_5_text``): blocks of Gated DeltaNet (``linear_attention``) and full
attention layers (``layer_types``; Qwen3.5-0.8B / 4B: (L, L, L, F) repeated), loaded text-only as
``Qwen3_5ForCausalLM`` from the VLM checkpoint (``model.visual.*`` / ``mtp.*`` dropped by HF), bf16.

**Slots.** Full-attention layers: ``k`` = the cached key (post ``k_norm``) with its PARTIAL RoPE (the model's rotary
module: dims 0..63 of 256, half-split, theta 1e7) stripped in float32 at each column's token position and rounded once
to the cache dtype, and ``v`` the cached value, exactly as the GQA adapter. DeltaNet layers: the per-token PRE-CONV,
PRE-ACTIVATION projections of the layer's normalized input, all bias-free and linear in it: ``q_pre`` / ``k_pre`` /
``v_pre`` = the q | k | v blocks of ``in_proj_qkv`` (head-major), ``a`` = ``in_proj_a``, ``b`` = ``in_proj_b``. A native
cache does not hold them (it keeps the last 4 pre-conv columns and the recurrent state S), so every cache of this
adapter RECORDS them (:class:`DeltaInputs`, forward hooks on the three projections): ``to_slots`` reads the recorded
columns. ``q_pre`` is consumed only by the conv state (its last 3 tokens), but is a full per-token slot for now.

**Feature slot ``h``** (``mapped=False``: never a target, the receiver rebuilds nothing from it): on every DeltaNet
layer the layer's normalized input as its projections see it (the ``input_layernorm`` output after the padding mask
= the input of ``in_proj_qkv``, recorded by the same hook), width ``hidden_size``. Every DeltaNet target reads the
source's ``h`` (:attr:`Qwen35Adapter.ROUTES`): q_pre / k_pre / v_pre / a / b are exact linear images of the source's
own h, so the source's pre-projections as features only span <= hidden_size dims (rank-deficient band Gram, LU
fallbacks), while h spans every source projection (``scratchpads/cleanup/deltanet_handoff.md`` 4.4). ``to_slots`` of a
rebuilt (``from_slots``) cache has no ``h`` (None per layer): the receiver never sees a mapped prefix's h.

**from_slots** rebuilds each DeltaNet layer independently with the receiver's own code and weights, as its prefill
computes it: conv state = the last ``linear_conv_kernel_dim`` columns of [q_pre | k_pre | v_pre]; ``conv1d`` + SiLU
(``causal_conv1d_fn``), split, ``beta = sigmoid(b)``, ``g = -exp(A_log) * softplus(a + dt_bias)``, q / k repeated to the
value heads, and the chunked gated delta rule from S = 0 with in-kernel L2 norm (``torch_chunk_gated_delta_rule``:
flash-linear-attention's kernel when installed, else the torch reference) -> S float32; without a gradient over
``prefill_chunk`` positions at a time, S carried between them (:meth:`Qwen35Adapter.fold`). Attention layers re-apply
RoPE (cast to the cache dtype first, then rotate). Cache positions come from the attention layers. A long mapped eval
prefix built from the source's capture in ranges (``kvt.maps.bridge.mapped_prefix`` with ``source_chunk``) takes
:meth:`Qwen35Adapter.from_slot_stream` instead: the same build range by range (each DeltaNet layer folds a range into
its running S and keeps its last conv columns, attention K / V are written into the cache), so the mapped slots of the
whole prefix are never held.

**Frozen prefix** (``frozen=True``, stage 2): attention layers are the GQA ``FrozenPrefixLayer`` (return
``cat(prefix, new)``, store nothing); DeltaNet layers are :class:`FrozenLinearLayer`: forwards on top read the prefix
conv state and S (``initial_state``) but never write them, so the grad-carrying prefix is immutable and recompute
sees identical state; the conv state of the prefix is the raw slot columns (no separate rounding). The loss reaches
the slots through the continuation's DeltaNet layers (conv over the prefix's last columns, chunk kernel from the
grad-carrying S) and through :meth:`fold` (checkpointed per layer: only its inputs are kept for backward). Gated
delta rule calls that need a gradient run the fast kernel only where its backward works
(:mod:`kvt.models.gated_delta`: fla's chunk backward on Hopper needs Triton >= 3.7.1 or tilelang; its one-token
recurrent kernel has none), else transformers' torch reference. No ``pack``: stage 2 runs one example per forward
(``PairObjective.packable`` is False for this adapter). Attention runs the GQA ``CAUSAL_IMPL`` (a continuation on a
cache attends lower-right causally without a materialised mask; flash on CUDA).

**Padding.** Left padding only: a padded column's DeltaNet inputs are zero (HF multiplies the layer input by the 2-D
mask), so S never sees it. ``from_slots`` zeroes the DeltaNet slot columns of left pads (columns before a row's last
position-0 column) to reproduce that. Right padding would decay S and is not supported.

**Tensor parallelism** (``docs/TP.md``): :func:`load_text_model` on ``kvt.dist.shard.tp_placement()`` loads the
whole checkpoint on the CPU, keeps this rank's heads (:func:`kvt.dist.shard_deltanet.shard_hybrid_model`: attention
by head as GQA, DeltaNet by value head with the key heads of their groups) and moves it to ``tp.device()``. The adapter
of a sharded model is LOCAL: ``tp`` = its :class:`~kvt.dist.shard_deltanet.HybridShardPlan`, ``n_kv`` and every
head-sharded CacheSpec slot count this rank's heads (``k`` / ``v`` its KV heads, ``q_pre`` / ``k_pre`` its key heads,
``v_pre`` / ``a`` / ``b`` its value heads; ``h`` replicated), so ``to_slots`` / ``from_slots`` / ``fold``, the frozen
prefix and the decode state work on local heads, unchanged (gathering them: ``shard_deltanet.gather_slots``).
``o_proj_inputs`` gathers the query heads. At world 1 the load is today's.

**Not here (phase 1):** no capabilities (attention probes / mass / per-layer capture). Memory: the recorded DeltaNet inputs
cost (conv_dim + 2 Hv + hidden) values per token per DeltaNet layer (4B: 10816 x 24 bf16 = 519 KB / token) on every
natively filled cache.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kvt.dist.shard import shard_of
from kvt.models import gated_delta
from kvt.models.base import (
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
from kvt.models.rope import RotaryCodec, rope_spec

if TYPE_CHECKING:
    from transformers import PretrainedConfig, PreTrainedTokenizerBase

    from kvt.config.schema import ModelSpec

MODEL_TYPE = "qwen3_5_text"
LINEAR, FULL = "linear_attention", "full_attention"
DELTA_SLOTS = ("q_pre", "k_pre", "v_pre", "a", "b")
FEATURE = "h"
"""The DeltaNet feature slot (source side only; module doc)."""
PROJ = ("in_proj_qkv", "in_proj_a", "in_proj_b")
INPUTS_ATTR = "_kvt_delta_inputs"


def text_config(hf_config: PretrainedConfig) -> PretrainedConfig:
    get = getattr(hf_config, "get_text_config", None)
    return get(decoder=True) if get is not None else hf_config


def layer_ids(text: PretrainedConfig) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(full-attention layers, DeltaNet layers) of a ``qwen3_5_text`` config; other layer types are refused."""
    if getattr(text, "model_type", None) != MODEL_TYPE:
        raise ValueError(f"Qwen35Adapter: model_type {getattr(text, 'model_type', None)!r} is not {MODEL_TYPE!r}")
    types = list(text.layer_types)
    if len(types) != int(text.num_hidden_layers) or set(types) - {LINEAR, FULL}:
        raise ValueError(f"Qwen35Adapter: layer_types {sorted(set(types))} (x{len(types)}): need {LINEAR} / {FULL}")
    return (tuple(i for i, t in enumerate(types) if t == FULL), tuple(i for i, t in enumerate(types) if t == LINEAR))


def _rotary(text: PretrainedConfig) -> tuple[PretrainedConfig, nn.Module]:
    """(config, rotary module) for :func:`rope_spec`: the text config WITHOUT its mrope keys and the model's own
    ``Qwen3_5TextRotaryEmbedding`` of it. Text positions put one position in all three mrope rows, where the
    interleaved mrope recomposition selects between equal rows, i.e. it IS 1-D RoPE (the self-check verifies it on
    the live module)."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    cfg = copy.deepcopy(text)
    cfg.rope_parameters = {k: v for k, v in dict(text.rope_parameters).items() if not k.startswith("mrope")}
    return cfg, Qwen3_5TextRotaryEmbedding(config=cfg)


def load_text_model(spec: ModelSpec, placement: Placement, *, dtype: torch.dtype = torch.bfloat16
                    ) -> tuple[nn.Module, dict[str, str]]:
    """The frozen ``Qwen3_5ForCausalLM`` of ``spec`` (text only: HF drops ``model.visual.*`` / ``mtp.*``) over
    ``placement`` in ``dtype`` and its device map. ``kvt.dist.shard.tp_placement()``: in a tensor-parallel group of
    world > 1 the checkpoint loads on the CPU, is cut to this rank's heads
    (:func:`kvt.dist.shard_deltanet.shard_hybrid_model`; a world the heads do not split over is refused before any
    weight is read) and moves to ``tp.device()``; at world 1 the whole model loads there. Host memory: every rank
    holds the WHOLE bf16 model on the CPU while it cuts (world x the model; 4 x 8 GB for the 4B): fine for the 0.8B /
    4B, but a much larger Qwen3.5 should stream into a meta model through ``HybridShardPlan.take`` instead (as
    ``kvt.models.gqa`` does for GQA)."""
    from transformers import Qwen3_5ForCausalLM

    from kvt import paths
    from kvt.dist import tp
    from kvt.dist.shard import is_tp_placement
    from kvt.dist.shard_deltanet import shard_hybrid_model, world_error
    from kvt.models import registry
    from kvt.models.placement import device_map

    if spec.weights != "bf16" or spec.skip_modules or spec.weight_key_remap:
        raise ValueError(f"{spec.name}: Qwen35Adapter loads bf16 weights whole (HF drops visual / mtp)")
    cfg = registry.hf_config(spec)
    Qwen35Adapter.cache_spec_for(spec, cfg)
    sharded = is_tp_placement(placement) and tp.world > 1
    if is_tp_placement(placement):
        placement = Placement(devices=(str(tp.device()),))
    if sharded:
        why = world_error(cfg, tp.world)
        if why is not None:
            raise ValueError(f"{spec.name}: {why}")
    devices = tuple(placement.devices)
    dmap = device_map(spec, placement, cfg)
    model = Qwen3_5ForCausalLM.from_pretrained(
        spec.hf_id, revision=spec.revision, cache_dir=str(paths.weights_cache(spec.hf_cache)),
        config=text_config(cfg), dtype=dtype, attn_implementation="sdpa",
        device_map={"": "cpu"} if sharded else dmap if len(devices) > 1 else {"": devices[0]})
    if sharded:
        shard_hybrid_model(model)
        model = model.to(devices[0])
    model.eval()
    model.requires_grad_(False)
    return model, dmap


def _pad_keep(positions: Tensor, t: int) -> Tensor | None:
    """[B, T] bool, False on left-pad columns (before a row's last position-0 column), or None when nothing is
    padded (``positions`` [T] or [B, T]; pads clamped to 0 as everywhere in this interface)."""
    pos = torch.as_tensor(positions).long()
    if pos.ndim == 1:
        return None
    idx = torch.arange(t, device=pos.device)
    last0 = torch.where(pos == 0, idx, -1).max(dim=-1).values
    keep = idx[None] >= last0[:, None].clamp(min=0)
    return None if bool(keep.all()) else keep


# ------------------------------------------------------------------------------------------------- caches
class DeltaInputs:
    """The per-token DeltaNet inputs a cache has seen, per DeltaNet layer in cache-column order: ``in_proj_qkv``
    [B, T, conv_dim] and ``in_proj_a`` / ``in_proj_b`` [B, T, Hv] outputs, and their input ``h`` [B, T, hidden] (the
    feature slot; empty on a rebuilt cache). A frozen cache's inputs never grow."""

    def __init__(self, layers: Sequence[int], *, frozen: bool = False) -> None:
        self.parts: dict[str, dict[int, list[Tensor]]] = {p: {i: [] for i in layers} for p in (*PROJ, FEATURE)}
        self.frozen = frozen

    def columns(self, proj: str, layer: int) -> int:
        """Recorded columns of ``proj`` on ``layer`` (0 when nothing was recorded)."""
        return sum(int(t.shape[1]) for t in self.parts[proj][layer])

    def add(self, proj: str, layer: int, t: Tensor) -> None:
        self.parts[proj][layer].append(t)

    def get(self, proj: str, layer: int) -> Tensor:
        ps = self.parts[proj][layer]
        if not ps:
            raise ValueError(f"the cache holds no DeltaNet inputs of layer {layer}")
        if len(ps) > 1:
            ps[:] = [torch.cat(ps, dim=1)]
        return ps[0]

    def repeat(self, n: int) -> None:
        """Every batch row ``n`` times (row-major), as ``clone_cache``."""
        for per in self.parts.values():
            for ps in per.values():
                if ps:
                    ps[:] = [torch.cat(ps, dim=1).repeat_interleave(n, dim=0)]


def _frozen_linear_class() -> type:
    """:class:`FrozenLinearLayer`, built lazily (transformers is imported on first use)."""
    if _CLASSES:
        return _CLASSES["linear"]
    from transformers.cache_utils import LinearAttentionLayer

    class FrozenLinearLayer(LinearAttentionLayer):
        """A FIXED DeltaNet prefix: ``conv_states[0]`` = the prefix's last kernel columns, ``recurrent_states[0]`` =
        its S. ``update_conv_state`` returns ``cat(prefix columns, new)`` (the left context of the causal conv) and
        ``update_recurrent_state`` returns its input: nothing is stored, so a forward leaves the prefix unchanged.
        ``record_past`` routes one-token feeds through the same non in-place conv path."""

        def __init__(self, cols: Tensor, state: Tensor) -> None:
            super().__init__()
            self.conv_states[0], self.recurrent_states[0] = cols, state
            self.is_conv_states_initialized[0] = self.is_recurrent_states_initialized[0] = True
            self.has_previous_state[0] = True
            self.conv_kernel_size[0] = int(cols.shape[-1])
            self.dtype, self.device = cols.dtype, cols.device
            self.record_past = True

        def update_conv_state(self, conv_states: Tensor, state_idx: int = 0, **kwargs: Any) -> Tensor:
            return torch.cat([self.conv_states[state_idx], conv_states], dim=-1)

        def update_recurrent_state(self, recurrent_states: Tensor, state_idx: int = 0, **kwargs: Any) -> Tensor:
            return recurrent_states

    _CLASSES["linear"] = FrozenLinearLayer
    return FrozenLinearLayer


_CLASSES: dict[str, type] = {}


# ------------------------------------------------------------------------------------------------- adapter
class Qwen35Adapter(ModelAdapter):
    capabilities: ClassVar[Capability] = Capability.NONE
    engine: ClassVar[Literal["ring", "padded"]] = "padded"
    kind: ClassVar[AdapterKind] = "qwen3_5"
    ROUTES: ClassVar[dict[str, tuple[str, ...]]] = {"k": ("k",), "v": ("v",), **{s: (FEATURE,) for s in DELTA_SLOTS}}
    """Type-matched routing: attention k / v from the source's attention k / v; every DeltaNet target from the
    source's DeltaNet feature slot ``h`` (module doc)."""
    SLOT_SCHEME: ClassVar[str] = "qwen3_5-fp32strip-preconv-hfeat-v2"
    token_features: ClassVar[bool] = True       # CPU-exactness-tested (the block joins k / v / h); GPU smoke pending
    """``k`` = the cached key with its partial RoPE stripped in float32 at its token position, rounded once; ``v`` =
    the cached value; DeltaNet targets = the per-token pre-conv ``in_proj_qkv`` blocks and ``in_proj_a`` / ``_b``, read
    from the DeltaNet feature ``h`` = the projections' input (v1: the DeltaNet targets read the source's own
    pre-projections, rank <= hidden_size)."""

    def __init__(self, spec: ModelSpec, model: nn.Module, tok: PreTrainedTokenizerBase, cache: CacheSpec,
                 placement: Placement, layer_devices: Sequence[str | torch.device], *, prefill_chunk: int | None,
                 train: bool) -> None:
        self.spec, self.model, self.tok, self.cache, self.placement = spec, model, tok, cache, placement
        self.layer_devices = tuple(torch.device(d) for d in layer_devices)
        self.prefill_chunk = prefill_chunk
        self.train_mode = train
        self.attn_layers, self.delta_layers = layer_ids(model.config)
        self.tp = shard_of(model)   # the head shard of a tensor-parallel model (None: whole model)
        k = cache.slot("k")
        self.n_kv, self.head_dim = k.heads, k.head_dim
        self.codec = RotaryCodec(k.rope, self.head_dim)
        self.dtype = model.model.embed_tokens.weight.dtype
        self._rec: DeltaInputs | None = None
        # record every forward's DeltaNet inputs (to_slots needs them: stage-1 capture, the mapped arm's source). An eval
        # decoder never reads them, and at 28k tokens a 27B's recording is ~28 GB beside 54 GB of weights (OOM on an
        # 80 GB H100), so kvt.evals.run turns it off on decoders
        self.record_inputs = True
        gated_delta.install()
        for i in self.delta_layers:
            la = self._layers()[i].linear_attn
            for p in PROJ:
                getattr(la, p).register_forward_hook(self._recorder(p, i))

    # ---------------------------------------------------------------------------------------------- geometry / load
    @classmethod
    def cache_spec_for(cls, spec: ModelSpec, hf_config: PretrainedConfig) -> CacheSpec:
        text = text_config(hf_config)
        attn, delta = layer_ids(text)
        want = {"k": "half", "v": "none", **{s: "none" for s in (*DELTA_SLOTS, FEATURE)}}
        if dict(spec.rope) != want:
            raise ValueError(f"{spec.name}: Qwen3.5 rope must be {want}, got {dict(spec.rope)}")
        n_kv, hd = int(text.num_key_value_heads), int(text.head_dim)
        hk, hv = int(text.linear_num_key_heads), int(text.linear_num_value_heads)
        dk, dv = int(text.linear_key_head_dim), int(text.linear_value_head_dim)
        if hv % hk:
            raise ValueError(f"{spec.name}: value heads {hv} not a multiple of key heads {hk}")
        got = {"layers": int(text.num_hidden_layers), "attention_layers": len(attn), "kv_heads": n_kv, "head_dim": hd,
               "linear_k_heads": hk, "linear_v_heads": hv, "linear_k_dim": dk, "linear_v_dim": dv}
        if dict(spec.geometry) != got:
            raise ValueError(f"{spec.name}: geometry {dict(spec.geometry)} != checkpoint {got}")
        rcfg, rot = _rotary(text)
        rope = rope_spec("half", rcfg, rotary=rot,
                         rotary_dim=int(hd * float(text.rope_parameters.get("partial_rotary_factor", 1.0))))
        return CacheSpec(n_layers=got["layers"], slots=(
            Slot("k", n_kv * hd, n_kv, rope, attn), Slot("v", n_kv * hd, n_kv, None, attn),
            Slot("q_pre", hk * dk, hk, None, delta), Slot("k_pre", hk * dk, hk, None, delta),
            Slot("v_pre", hv * dv, hv, None, delta), Slot("a", hv, hv, None, delta), Slot("b", hv, hv, None, delta),
            Slot(FEATURE, int(text.hidden_size), 1, None, delta, trainable=False, mapped=False)))

    @classmethod
    def load(cls, spec: ModelSpec, placement: Placement, *, train: bool = False,
             prefill_chunk: int | None = None) -> Qwen35Adapter:
        """bf16 text model over ``placement`` (:func:`load_text_model`: frozen weights; ``tp_placement()`` = this
        rank's head shard), ``train`` = autograd-capable forwards, then the RoPE self-check (``rope_provenance``)."""
        model, dmap = load_text_model(spec, placement)
        return cls.from_model(spec, model, dmap, placement, train=train, prefill_chunk=prefill_chunk)

    @classmethod
    def from_model(cls, spec: ModelSpec, model: nn.Module, dmap: dict[str, str], placement: Placement, *,
                   train: bool = False, prefill_chunk: int | None = None) -> Qwen35Adapter:
        """Bind a loaded ``Qwen3_5ForCausalLM`` (any dtype; frozen here; head-sharded or whole) to its spec, tokenizer
        and devices, then run the RoPE self-check (raises on failure). An sdpa model runs the GQA ``CAUSAL_IMPL`` from
        here on (exact). A sharded model (``shard_of``) gets the CacheSpec of its local heads (module doc)."""
        from kvt.dist.shard_deltanet import local_cache
        from kvt.models import registry
        from kvt.models.gqa import ATTN_IMPL, CAUSAL_IMPL, _register_gqa
        from kvt.models.placement import layer_devices

        model.eval()
        model.requires_grad_(False)
        _register_gqa()
        if model.config._attn_implementation == ATTN_IMPL:
            model.config._attn_implementation = CAUSAL_IMPL
        cache = local_cache(cls.cache_spec_for(spec, model.config), shard_of(model))
        a = cls(spec, model, registry.load_tokenizer(spec), cache, placement, layer_devices(dmap, cache.n_layers),
                prefill_chunk=prefill_chunk, train=train)
        a.rope_provenance = a.rope_selfcheck()
        return a

    # ---------------------------------------------------------------------------------------------- forward
    def _layers(self) -> nn.ModuleList:
        return self.model.model.layers

    def _recorder(self, proj: str, layer: int) -> Callable[..., None]:
        def hook(_m: nn.Module, args: tuple, out: Tensor) -> None:
            if self._rec is not None:
                self._rec.add(proj, layer, out)
                if proj == PROJ[0]:
                    self._rec.add(FEATURE, layer, args[0])
        return hook

    @staticmethod
    def _inputs(cache: NativeCache) -> DeltaInputs:
        rec = getattr(cache, INPUTS_ATTR, None)
        if rec is None:
            raise ValueError("not a Qwen35Adapter cache (use new_cache / from_slots): it records no DeltaNet inputs")
        return rec

    def new_cache(self, batch: int = 1) -> NativeCache:
        from transformers import DynamicCache

        cache = DynamicCache(config=self.model.config)
        setattr(cache, INPUTS_ATTR, DeltaInputs(self.delta_layers))
        return cache

    def forward(self, ids: Tensor, cache: NativeCache, *, position_ids: Tensor, attention_mask: Tensor | None = None,
                logits_to_keep: int | slice = 1, hidden_layers: Sequence[int] = ()) -> ForwardOut:
        """One forward on ``cache`` (extended in place, its DeltaNet inputs recorded; a frozen prefix is never
        extended). A left-padded or position-shifted feed marks the cache; attention runs ``sdpa_first``."""
        dev = self.input_device
        pos = position_ids if position_ids.ndim == 2 else position_ids[None]
        rec = self._inputs(cache)
        if not is_shifted(cache) and shifted_feed(int(cache.get_seq_length()), pos, attention_mask):
            mark_shifted(cache)
        hidden: dict[int, Tensor] = {}

        def keep(i: int) -> Callable[..., None]:
            def hook(_m: nn.Module, _args: tuple, out: Any) -> None:
                hidden[i] = out[0] if isinstance(out, tuple) else out
            return hook

        handles = [self._layers()[i].register_forward_hook(keep(i)) for i in set(hidden_layers)]
        self._rec = None if rec.frozen or not self.record_inputs else rec
        try:
            with (nullcontext() if self.train_mode else torch.no_grad()), sdpa_first():
                out = self.model(input_ids=ids.to(dev), past_key_values=cache, position_ids=pos.to(dev),
                                 attention_mask=None if attention_mask is None else attention_mask.to(dev),
                                 use_cache=True, logits_to_keep=logits_to_keep)
        finally:
            self._rec = None
            for h in handles:
                h.remove()
        return ForwardOut(logits=out.logits, cache=cache, hidden=tuple(hidden[i] for i in hidden_layers))

    def clone_cache(self, cache: NativeCache, n: int = 1) -> NativeCache:
        """Base-class contract; the DeltaNet states and recorded inputs are repeated too."""
        out = copy.deepcopy(cache)
        if n > 1:
            for i, layer in enumerate(out.layers):
                if i in self.delta_layers:
                    layer.conv_states[0] = layer.conv_states[0].repeat_interleave(n, dim=0)
                    layer.recurrent_states[0] = layer.recurrent_states[0].repeat_interleave(n, dim=0)
                else:
                    layer.keys = layer.keys.repeat_interleave(n, dim=0)
                    layer.values = layer.values.repeat_interleave(n, dim=0)
            self._inputs(out).repeat(n)
        return out

    # ---------------------------------------------------------------------------------------------- slots
    def to_slots(self, cache: NativeCache, *, stride: int = 1, positions: Tensor | None = None) -> Slots:
        """Base-class contract: attention ``k`` / ``v`` from the cache (strip in float32 at ``positions``, required
        for a marked cache), DeltaNet slots from the recorded inputs; None on the other layer type."""
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        rec = self._inputs(cache)
        first = cache.layers[self.attn_layers[0]]
        if not first.is_initialized:
            raise ValueError("the cache holds no tokens")
        b0, t0 = int(first.keys.shape[0]), int(first.keys.shape[2])
        if positions is None:
            if is_shifted(cache):
                raise ValueError("this cache is left-padded or was fed at positions other than its columns: pass "
                                 "positions [B, T] to to_slots (DECISIONS #24 B2)")
            pos = torch.arange(0, t0, stride)[None]
        else:
            pos = torch.as_tensor(positions).long()
            if pos.ndim != 2 or pos.shape[1] != t0 or pos.shape[0] not in (1, b0):
                raise ValueError(f"positions must be [B, T] = [{b0}, {t0}] (or [1, {t0}]), got {tuple(pos.shape)}")
            pos = pos[:, ::stride]
        return self._columns(cache, rec, 0, stride, pos)

    def _columns(self, cache: NativeCache, rec: DeltaInputs, start: int, stride: int, pos: Tensor) -> Slots:
        """Slots of cache columns start, start + stride, ... (token positions ``pos`` [B or 1, T']): attention from the
        cache, DeltaNet from ``rec``, which holds exactly the columns from ``start`` on (all of them: ``to_slots``; one
        forward's: :meth:`capture_chunks`)."""
        t0 = int(cache.layers[self.attn_layers[0]].keys.shape[2])
        n = self.cache.n_layers
        out: Slots = {s: [None] * n for s in self.cache.slot_names}
        for i in self.attn_layers:
            k, v = cache.layers[i].keys, cache.layers[i].values
            b, h, _t, d = k.shape
            ks = self.codec.strip(k[:, :, start::stride].float(), pos.to(k.device)).to(k.dtype)
            m = ks.shape[2]
            out["k"][i] = ks.transpose(1, 2).reshape(b, m, h * d)
            out["v"][i] = v[:, :, start::stride].transpose(1, 2).reshape(b, m, h * d)
        kd = self.cache.slot("k_pre").width
        for i in self.delta_layers:
            qkv = rec.get("in_proj_qkv", i)
            if qkv.shape[1] != t0 - start:
                raise ValueError(f"layer {i}: {qkv.shape[1]} recorded DeltaNet columns, the cache holds {t0 - start} "
                                 f"from column {start}")
            qkv = qkv[:, ::stride].contiguous() if stride > 1 else qkv   # a copy: the full recording can go
            out["q_pre"][i], out["k_pre"][i], out["v_pre"][i] = qkv[..., :kd], qkv[..., kd:2 * kd], qkv[..., 2 * kd:]
            out["a"][i] = rec.get("in_proj_a", i)[:, ::stride]
            out["b"][i] = rec.get("in_proj_b", i)[:, ::stride]
            if rec.columns(FEATURE, i) == t0 - start:          # else a rebuilt cache (module doc): no h
                hf = rec.get(FEATURE, i)
                out[FEATURE][i] = hf[:, ::stride].contiguous() if stride > 1 else hf
        return out

    def capture_chunks(self, ids: Tensor, *, stride: int, chunk: int) -> Iterator[Slots]:
        """Base-class contract, streamed (as ``GqaAdapter``): each ``chunk``-token forward on the growing cache yields
        the slots of its own columns (the forwards of :meth:`capture_slots` with that ``chunk``, the same strip) and
        its recorded DeltaNet inputs leave the cache, so neither the doc's slots nor its recording are ever held whole.
        (The base default captured the whole doc and sliced it: at 32k a TP2 rank of 4B -> 27B held 48 GiB of both
        models' whole-doc slots through the held-out pass, OOM on a 141 GB H200 2026-10-24.)"""
        if stride < 1 or chunk % stride:
            raise ValueError(f"chunk {chunk} must be a multiple of stride {stride} >= 1")
        b, total = int(ids.shape[0]), int(ids.shape[1])
        cache = self.new_cache(b)
        rec = self._inputs(cache)
        for a in range(0, total, chunk):
            e = min(total, a + chunk)
            with torch.no_grad():
                self.forward(ids[:, a:e], cache, position_ids=torch.arange(a, e).expand(b, -1), logits_to_keep=1)
                box = [self._columns(cache, rec, a, stride, torch.arange(a, e, stride)[None])]
            for per in rec.parts.values():      # this forward's recording now lives only in the piece
                for parts in per.values():
                    parts.clear()
            yield box.pop()     # never hold the piece across a yield: its memory frees with its use

    def fold(self, layer: int, qkv: Tensor, a: Tensor, b: Tensor) -> Tensor:
        """S [B, Hv, dk, dv] float32 of DeltaNet ``layer`` after the tokens whose pre-conv inputs are ``qkv``
        [B, T, conv_dim], ``a`` / ``b`` [B, T, Hv]: the layer's prefill from S = 0 (``Qwen3_5GatedDeltaNet.forward``
        without a cache: its conv1d + SiLU, gates, head repeat and chunked gated delta rule with in-kernel L2 norm;
        differentiable: :func:`kvt.models.gated_delta.final_state`).

        Without a gradient (eval prefixes, held-out passes) the positions are folded ``prefill_chunk`` at a time, the
        state carried from range to range (each range's conv reads the previous ``linear_conv_kernel_dim - 1`` columns),
        so the kernel's per-token intermediates never exceed the receiver's own prefill forward's; equal to one pass up
        to float noise (a speed knob). (One pass over a ~258k-token mapped MRCR prefix OOMed a TP4 27B rank in the torch
        reference, 2026-10-24.) ``prefill_chunk`` None, or a fold carrying a gradient (stage 2, checkpointed per layer
        by :meth:`_fold_saving`, whose recompute would keep every range's graph anyway): one pass, as before."""
        if torch.is_grad_enabled() and any(x.requires_grad for x in (qkv, a, b)):
            return self._fold_range(layer, qkv, a, b, 0, None)
        return self._fold_ranges(layer, qkv, a, b, 0, None)

    def _fold_ranges(self, layer: int, qkv: Tensor, a: Tensor, b: Tensor, skip: int, state: Tensor | None) -> Tensor:
        """S after ``state`` (None: S = 0) and the tokens of ``a`` / ``b`` [B, t, Hv], whose pre-conv inputs are
        ``qkv[:, skip:]`` (its first ``skip`` columns: earlier tokens, the conv's left context), folded
        ``prefill_chunk`` positions at a time (:meth:`fold`; None: one range), each range's conv reading the previous
        ``linear_conv_kernel_dim - 1`` columns."""
        t = int(a.shape[1])
        step = self.prefill_chunk or t
        halo = int(self.model.config.linear_conv_kernel_dim) - 1
        for s in range(0, t, step):
            e, lo = min(t, s + step), max(0, skip + s - halo)
            state = self._fold_range(layer, qkv[:, lo:skip + e], a[:, s:e], b[:, s:e], skip + s - lo, state)
        return state

    def _fold_range(self, layer: int, qkv: Tensor, a: Tensor, b: Tensor, skip: int, state: Tensor | None) -> Tensor:
        """:meth:`fold` of one range from ``state``: ``qkv`` holds ``skip`` earlier columns first (the conv's left
        context, dropped after the conv), ``a`` / ``b`` the range's own."""
        from transformers.models.qwen3_5.modeling_qwen3_5 import causal_conv1d_fn

        la = self._layers()[layer].linear_attn
        x = causal_conv1d_fn(qkv.transpose(1, 2), la.conv1d.weight.squeeze(1), la.conv1d.bias,
                             activation=la.activation).transpose(1, 2)[:, skip:]
        bsz, t, _ = x.shape
        q, k, v = torch.split(x, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
        q = q.reshape(bsz, t, -1, la.head_k_dim)
        k = k.reshape(bsz, t, -1, la.head_k_dim)
        v = v.reshape(bsz, t, -1, la.head_v_dim)
        beta = b.sigmoid()
        g = -la.A_log.float().exp() * F.softplus(a.float() + la.dt_bias)
        rep = la.num_v_heads // la.num_k_heads
        if rep > 1:
            q, k = q.repeat_interleave(rep, dim=2), k.repeat_interleave(rep, dim=2)
        return gated_delta.final_state(q, k, v, g, beta, state)

    fold_checkpoint: ClassVar[bool] = True
    """Under autograd, :meth:`from_slots` runs each layer's :meth:`fold` under non-reentrant activation checkpointing
    (:meth:`_fold_saving`). Exact (the same forward reruns in backward; the kernel choice is made from the inputs,
    ``gated_delta``); tests flip it to compare."""

    def _fold_saving(self, layer: int, qkv: Tensor, a: Tensor, b: Tensor) -> Tensor:
        """:meth:`fold`, checkpointed when it carries a gradient (:attr:`fold_checkpoint`): only its inputs (the
        mapped slot columns, held by the cache anyway) are kept for backward, and one layer's fold graph is rebuilt at
        a time there. Without it a grad-carrying prefix keeps every DeltaNet layer's conv output, head-repeated q / k,
        gates and chunk kernel buffers for the WHOLE prefix until backward (~15 KB / token / layer on a TP4 27B shard:
        ~23 GB at a 31.6k prefix over 48 layers; stage-2 OOM on the v4 multichat rows, 2026-10-24)."""
        if self.fold_checkpoint and torch.is_grad_enabled() and any(x.requires_grad for x in (qkv, a, b)):
            from torch.utils.checkpoint import checkpoint

            return checkpoint(self.fold, layer, qkv, a, b, use_reentrant=False)
        return self.fold(layer, qkv, a, b)

    def warm_kernels(self, max_tokens: int) -> list[int]:
        """Stage 2 (``kvt.methods.kl_distill``), before the first step: :func:`kvt.models.gated_delta.warm` on every
        device holding a DeltaNet layer, at this rank's value heads and up to ``max_tokens`` tokens, so fla's
        length-bucketed autotunes run while memory is free, never in a backward at peak. Speed-only."""
        heads, dk, dv = self.cache.slot("a").heads, self.cache.slot("q_pre").head_dim, self.cache.slot("v_pre").head_dim
        done: list[int] = []
        for dev in dict.fromkeys(self.layer_devices[i] for i in self.delta_layers):
            done = gated_delta.warm(dev, heads=heads, dk=dk, dv=dv, max_tokens=max_tokens, dtype=self.dtype)
        return done

    def stage2_prefix_bytes(self) -> int:
        """Bytes per PREFIX token on top of the slot terms of ``batching.Footprint.prefix``: one DeltaNet layer's fold
        rebuilt in backward (:meth:`_fold_saving`; one at a time) = its conv output, head-repeated and L2-normed q / k,
        v, gates, the chunk kernel's per-token buffers (w, u, the 64-wide A blocks, the per-chunk fp32 states) and the
        gradients of the same, at this rank's heads."""
        heads, dk, dv = self.cache.slot("a").heads, self.cache.slot("q_pre").head_dim, self.cache.slot("v_pre").head_dim
        conv = sum(self.cache.slot(s).width for s in ("q_pre", "k_pre", "v_pre"))
        item = self.dtype.itemsize
        fwd = (conv + 4 * heads * dk + 2 * heads * (dk + dv) + heads * dv) * item + heads * (64 * 4 + 8) \
            + heads * dk * dv * 4 // 64
        return 2 * fwd

    def from_slots(self, slots: Slots, *, positions: Tensor, dtype: torch.dtype, frozen: bool) -> NativeCache:
        """Base-class contract (module doc); a cache built at positions other than 0..T-1 per row is marked."""
        from transformers.cache_utils import Cache, DynamicCache

        from kvt.models.gqa import _cache_layer_classes

        n = self.cache.n_layers
        if any(len(slots[s.name]) != n for s in self.cache.slots if s.mapped):
            raise ValueError(f"slots must hold {n} layers per mapped slot")
        pos = torch.as_tensor(positions).long()
        rec = DeltaInputs(self.delta_layers, frozen=frozen)
        attn: dict[int, tuple[Tensor, Tensor]] = {}
        delta: dict[int, tuple[Tensor, Tensor]] = {}
        for i in self.attn_layers:
            dev = self.layer_devices[i]
            k, v = (self._heads(slots[s][i], dtype).to(dev) for s in ("k", "v"))
            attn[i] = (self.codec.apply(k, pos.to(dev)), v)
        for i in self.delta_layers:
            dev = self.layer_devices[i]
            q, k, v, a, b = (slots[s][i].to(device=dev, dtype=dtype) for s in DELTA_SLOTS)
            keep = _pad_keep(pos.to(dev), int(q.shape[1]))
            if keep is not None:
                q, k, v, a, b = (x * keep[..., None].to(x.dtype) for x in (q, k, v, a, b))
            qkv = torch.cat([q, k, v], dim=-1)
            for p, x in zip(PROJ, (qkv, a, b), strict=True):
                rec.add(p, i, x)
            delta[i] = (qkv.transpose(1, 2), self._fold_saving(i, qkv, a, b))
        kernel = int(self.model.config.linear_conv_kernel_dim)
        if frozen:
            prefix, linear = _cache_layer_classes(), _frozen_linear_class()
            layers: list[Any] = []
            for i in range(n):
                if i in attn:
                    layers.append(prefix())
                    layers[-1].lazy_initialization(*attn[i])
                    layers[-1].keys, layers[-1].values = attn[i]
                else:
                    cols = delta[i][0][..., -kernel:]     # slice BEFORE the pad: a zero pad clones its input, and
                    cols = F.pad(cols, (kernel - cols.shape[-1], 0))   # a view of a whole-prefix clone kept it alive
                    layers.append(linear(cols, delta[i][1]))
            cache = Cache(layers=layers)
        else:
            cache = DynamicCache(config=self.model.config)
            for i, (k, v) in attn.items():
                cache.layers[i].lazy_initialization(k, v)
                cache.layers[i].keys, cache.layers[i].values = k, v
            for i, (cols, state) in delta.items():
                cache.update_conv_state(cols, i, conv_kernel_size=kernel)
                cache.update_recurrent_state(state, i)
        setattr(cache, INPUTS_ATTR, rec)
        p = pos.cpu()
        if not bool((p == torch.arange(p.shape[-1])).all()):
            mark_shifted(cache)
        return cache

    def from_slot_stream(self, parts: Iterable[Slots], *, length: int, dtype: torch.dtype) -> NativeCache:
        """:meth:`from_slots` (``frozen=False``) of the mapped slots of consecutive position ranges ``parts`` (each
        range: every mapped slot of every layer, [B, m, w], the ranges together positions 0..``length``-1) without
        ever joining them, so a long mapped prefix (``kvt.maps.bridge.mapped_prefix`` with ``source_chunk``) holds
        one range of mapped slots beside the cache: each range's attention ``k`` / ``v`` get their RoPE and are
        written into the cache's [B, n_kv, ``length``, hd] tensors (allocated once); each DeltaNet layer folds the
        range into its running state S (:meth:`_fold_ranges`: ``prefill_chunk`` positions at a time, the conv
        reading the previous kernel - 1 columns, carried across ranges) and keeps only its last kernel pre-conv
        columns (the conv state); then the range's slots are dropped (the caller's generator must not keep them).
        Equal to :meth:`from_slots` of the joined slots up to the float noise of other fold ranges. No grad only
        (eval prefixes; stage 2's grad-carrying prefixes take :meth:`from_slots`). The cache records no DeltaNet
        inputs (``to_slots`` of it is refused; a decode state never reads them)."""
        from transformers import DynamicCache

        if torch.is_grad_enabled():
            raise ValueError("from_slot_stream builds without grad (a grad-carrying prefix: from_slots)")
        kernel = int(self.model.config.linear_conv_kernel_dim)
        keys: dict[int, Tensor] = {}
        vals: dict[int, Tensor] = {}
        cols: dict[int, Tensor] = {}            # per DeltaNet layer: its last <= kernel pre-conv columns
        state: dict[int, Tensor] = {}
        start = 0
        for part in parts:
            if any(len(part[s.name]) != self.cache.n_layers for s in self.cache.slots if s.mapped):
                raise ValueError(f"every range must hold {self.cache.n_layers} layers per mapped slot")
            m = int(part["k"][self.attn_layers[0]].shape[1])
            if start + m > length:
                raise ValueError(f"the ranges hold more than the {length} positions")
            for i in self.attn_layers:
                dev = self.layer_devices[i]
                k, v = (self._heads(part[s][i], dtype).to(dev) for s in ("k", "v"))
                part["k"][i] = part["v"][i] = None
                if i not in keys:
                    keys[i] = k.new_empty(k.shape[0], k.shape[1], length, k.shape[3])
                    vals[i] = v.new_empty(v.shape[0], v.shape[1], length, v.shape[3])
                keys[i][:, :, start:start + m] = self.codec.apply(k, torch.arange(start, start + m, device=dev))
                vals[i][:, :, start:start + m] = v
                del k, v
            for i in self.delta_layers:
                dev = self.layer_devices[i]
                q, k, v, a, b = (part[s][i].to(device=dev, dtype=dtype) for s in DELTA_SLOTS)
                for s in DELTA_SLOTS:
                    part[s][i] = None
                qkv, skip = torch.cat([q, k, v], dim=-1), 0
                del q, k, v
                if i in cols:                    # the previous range's last columns: the conv's left context
                    qkv, skip = torch.cat([cols[i], qkv], dim=1), int(cols[i].shape[1])
                state[i] = self._fold_ranges(i, qkv, a, b, skip, state.get(i))
                cols[i] = qkv[:, -kernel:].clone()   # a copy: the range's columns can go
                del qkv, a, b
            del part
            start += m
        if start != length:
            raise ValueError(f"the ranges hold {start} positions, not {length}")
        cache = DynamicCache(config=self.model.config)
        for i, k in keys.items():
            cache.layers[i].lazy_initialization(k, vals[i])
            cache.layers[i].keys, cache.layers[i].values = k, vals[i]
        for i, c in cols.items():
            cache.update_conv_state(c.transpose(1, 2), i, conv_kernel_size=kernel)
            cache.update_recurrent_state(state[i], i)
        setattr(cache, INPUTS_ATTR, DeltaInputs(self.delta_layers))
        return cache

    def _heads(self, x: Tensor, dtype: torch.dtype) -> Tensor:
        """[B, T, n_kv * hd] slot tensor -> [B, n_kv, T, hd] in ``dtype``."""
        b, t, w = x.shape
        if w != self.n_kv * self.head_dim:
            raise ValueError(f"slot width {w} != {self.n_kv} x {self.head_dim}")
        return x.to(dtype).reshape(b, t, self.n_kv, self.head_dim).transpose(1, 2)

    # ---------------------------------------------------------------------------------------------- decode / misc
    def stage2_token_bytes(self, role: str) -> int:
        """bf16 bytes stage 2 holds per PREFIX token in this model's slots (``kvt.train.batching.resolve_speed``):
        ``"source"`` = the feature slots the routes read (``h`` on DeltaNet layers, ``k`` / ``v`` on attention layers),
        ``"receiver"`` = the mapped slots (the per-token pre-projections, ``a`` / ``b`` and ``k`` / ``v``; ``h`` is never
        mapped). ``cache.bytes_per_token`` counts every capture slot (552 KB/token on the 4B vs 429 KB mapped)."""
        if role not in ("source", "receiver"):
            raise ValueError(f"role {role!r}")
        keep = (lambda s: not s.mapped or s.name in ("k", "v")) if role == "source" else (lambda s: s.mapped)
        return sum(s.width * len(s.layers) for s in self.cache.slots if keep(s)) * 2

    def stage2_act_bytes(self) -> int:
        """Estimated bytes a frozen receiver forward saves per CONTINUATION token for its input gradient (no
        recompute): per layer the bf16 inputs of its linears / norms / activation (~8 hidden + 3 intermediate
        widths), plus the chunked delta rule's fp32 per-chunk states (64-token chunks) on the DeltaNet layers. The
        generic proxy ``ACT_SLOTS * bytes_per_token`` (32 x 552 KB = 17.7 MB/token here) assumes a KV-only cache."""
        text = self.model.config
        text = getattr(text, "text_config", None) or text
        per_layer = (8 * int(text.hidden_size) + 3 * int(text.intermediate_size)) * 2
        state = int(text.linear_num_value_heads) * int(text.linear_key_head_dim) * int(text.linear_value_head_dim) * 4
        return int(text.num_hidden_layers) * per_layer + len(self.delta_layers) * state // 64

    def new_decode_state(self, n_slots: int, capacity: int) -> DecodeState:
        """Fixed per-slot attention KV + DeltaNet conv / S storage (:mod:`kvt.models.qwen3_5_decode`)."""
        from kvt.models.qwen3_5_decode import Qwen35DecodeState

        return Qwen35DecodeState(self, n_slots, capacity)

    def decode_bytes(self) -> tuple[int, int]:
        """Base-class contract: the decode state's attention K / V per token and DeltaNet conv state + S per slot (the
        capture slots, which ``cache.bytes_per_token`` counts, are not stored there)."""
        from kvt.models.qwen3_5_decode import decode_bytes

        return decode_bytes(self)

    def decoder_layers(self) -> list[nn.Module]:
        return list(self._layers())

    def o_proj_inputs(self, ids: Tensor, cache: NativeCache, layers: Sequence[int]) -> list[Tensor]:
        """Last-position o_proj inputs [B, H*hd] float32 on the CPU of full-attention ``layers`` (DeltaNet layers have
        no o_proj: refused); ``cache`` is extended by ``ids``. Head-sharded: every rank's query heads gathered (all
        heads, on every rank; collective)."""
        bad = sorted(set(layers) - set(self.attn_layers))
        if bad:
            raise ValueError(f"o_proj_inputs: layers {bad} are DeltaNet layers (attention layers: {self.attn_layers})")
        got: dict[int, Tensor] = {}

        def pre(i: int) -> Callable[..., None]:
            def hook(_m: nn.Module, args: tuple) -> None:
                got[i] = args[0][:, -1, :].detach().float().cpu()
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

            return [gather_heads(got[i], self.tp, -1, kv=False) for i in layers]
        return [got[i] for i in layers]
