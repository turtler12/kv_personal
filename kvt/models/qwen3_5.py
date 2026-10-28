"""Qwen35Adapter: the Qwen3.5 hybrid (Gated DeltaNet + full attention layers), loaded text-only from the VLM checkpoint.

Attention slots ``k`` / ``v`` as GQA (partial RoPE stripped in fp32). DeltaNet slots are the recorded per-token
pre-conv projections (``q_pre`` / ``k_pre`` / ``v_pre`` / ``a`` / ``b``) plus the unmapped feature ``h`` (their input);
``from_slots`` rebuilds conv state and S with the receiver's own code. Left padding only; under TP the adapter is LOCAL.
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
    """(config, rotary module) for :func:`rope_spec`: the text config without mrope keys and its own rotary module
    (for text positions mrope IS 1-D RoPE; the self-check verifies it)."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    cfg = copy.deepcopy(text)
    cfg.rope_parameters = {k: v for k, v in dict(text.rope_parameters).items() if not k.startswith("mrope")}
    return cfg, Qwen3_5TextRotaryEmbedding(config=cfg)


def load_text_model(spec: ModelSpec, placement: Placement, *, dtype: torch.dtype = torch.bfloat16
                    ) -> tuple[nn.Module, dict[str, str]]:
    """The frozen text-only ``Qwen3_5ForCausalLM`` of ``spec`` over ``placement`` and its device map. Under TP each
    rank loads the whole model on CPU, cuts its heads, then moves to ``tp.device()`` (host memory: world x model)."""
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
    """[B, T] bool, False on left-pad columns (before a row's last position-0 column); None when nothing is padded."""
    pos = torch.as_tensor(positions).long()
    if pos.ndim == 1:
        return None
    idx = torch.arange(t, device=pos.device)
    last0 = torch.where(pos == 0, idx, -1).max(dim=-1).values
    keep = idx[None] >= last0[:, None].clamp(min=0)
    return None if bool(keep.all()) else keep


# -- caches
class DeltaInputs:
    """Per-token DeltaNet inputs a cache has seen, per DeltaNet layer in column order (``h`` empty on a rebuilt cache).
    A frozen cache's inputs never grow."""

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
        """A FIXED DeltaNet prefix: conv / recurrent state updates return prefix + new but store nothing, so a forward
        leaves the prefix unchanged."""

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


# -- adapter
class Qwen35Adapter(ModelAdapter):
    capabilities: ClassVar[Capability] = Capability.NONE
    engine: ClassVar[Literal["ring", "padded"]] = "padded"
    kind: ClassVar[AdapterKind] = "qwen3_5"
    ROUTES: ClassVar[dict[str, tuple[str, ...]]] = {"k": ("k",), "v": ("v",), **{s: (FEATURE,) for s in DELTA_SLOTS}}
    """Type-matched routing: attention k / v from the source's attention k / v; every DeltaNet target from the
    source's DeltaNet feature slot ``h`` (module doc)."""
    SLOT_SCHEME: ClassVar[str] = "qwen3_5-fp32strip-preconv-hfeat-v2"
    token_features: ClassVar[bool] = True       # CPU-exactness-tested; GPU smoke pending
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
        # record every forward's DeltaNet inputs for to_slots; eval decoders turn it off (memory: OOM on large models)
        self.record_inputs = True
        gated_delta.install()
        for i in self.delta_layers:
            la = self._layers()[i].linear_attn
            for p in PROJ:
                getattr(la, p).register_forward_hook(self._recorder(p, i))

    # -- geometry / load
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
        """bf16 text model over ``placement`` (``train`` = autograd-capable forwards), then the RoPE self-check."""
        model, dmap = load_text_model(spec, placement)
        return cls.from_model(spec, model, dmap, placement, train=train, prefill_chunk=prefill_chunk)

    @classmethod
    def from_model(cls, spec: ModelSpec, model: nn.Module, dmap: dict[str, str], placement: Placement, *,
                   train: bool = False, prefill_chunk: int | None = None) -> Qwen35Adapter:
        """Bind a loaded ``Qwen3_5ForCausalLM`` (whole or head-sharded) to its spec, tokenizer and devices, then run the
        RoPE self-check. An sdpa model runs the GQA ``CAUSAL_IMPL`` from here on."""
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

    # -- forward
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
        """One forward on ``cache`` (extended in place, DeltaNet inputs recorded; a frozen prefix never is). A
        left-padded or position-shifted feed marks the cache."""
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
        """The DeltaNet states and recorded inputs are repeated too."""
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

    # -- slots
    def to_slots(self, cache: NativeCache, *, stride: int = 1, positions: Tensor | None = None) -> Slots:
        """Attention ``k`` / ``v`` from the cache (``positions`` required for a marked cache), DeltaNet slots from the
        recorded inputs; None on the other layer type."""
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
        """Slots of cache columns start, start + stride, ... at positions ``pos``: attention from the cache, DeltaNet
        from ``rec`` (which holds exactly the columns from ``start`` on)."""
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
            qkv = qkv[:, ::stride].contiguous() if stride > 1 else qkv   # copy: the full recording can be freed
            out["q_pre"][i], out["k_pre"][i], out["v_pre"][i] = qkv[..., :kd], qkv[..., kd:2 * kd], qkv[..., 2 * kd:]
            out["a"][i] = rec.get("in_proj_a", i)[:, ::stride]
            out["b"][i] = rec.get("in_proj_b", i)[:, ::stride]
            if rec.columns(FEATURE, i) == t0 - start:          # else a rebuilt cache: no h
                hf = rec.get(FEATURE, i)
                out[FEATURE][i] = hf[:, ::stride].contiguous() if stride > 1 else hf
        return out

    def capture_chunks(self, ids: Tensor, *, stride: int, chunk: int) -> Iterator[Slots]:
        """Streamed capture: each ``chunk``-token forward yields its own columns' slots and its recorded inputs leave
        the cache, so the doc's slots and recording are never held whole."""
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
        """S [B, Hv, dk, dv] float32 of DeltaNet ``layer`` after the tokens with pre-conv inputs ``qkv`` and gates
        ``a`` / ``b``: the layer's prefill from S = 0. Without grad, folded ``prefill_chunk`` positions at a time
        (equal to one pass up to float noise); with grad, one pass."""
        if torch.is_grad_enabled() and any(x.requires_grad for x in (qkv, a, b)):
            return self._fold_range(layer, qkv, a, b, 0, None)
        return self._fold_ranges(layer, qkv, a, b, 0, None)

    def _fold_ranges(self, layer: int, qkv: Tensor, a: Tensor, b: Tensor, skip: int, state: Tensor | None) -> Tensor:
        """S after ``state`` (None: 0) and the tokens of ``a`` / ``b``, pre-conv inputs ``qkv[:, skip:]`` (first
        ``skip`` columns = conv left context), folded ``prefill_chunk`` positions at a time."""
        t = int(a.shape[1])
        step = self.prefill_chunk or t
        halo = int(self.model.config.linear_conv_kernel_dim) - 1
        for s in range(0, t, step):
            e, lo = min(t, s + step), max(0, skip + s - halo)
            state = self._fold_range(layer, qkv[:, lo:skip + e], a[:, s:e], b[:, s:e], skip + s - lo, state)
        return state

    def _fold_range(self, layer: int, qkv: Tensor, a: Tensor, b: Tensor, skip: int, state: Tensor | None) -> Tensor:
        """:meth:`fold` of one range from ``state``; ``qkv`` starts with ``skip`` conv-context columns."""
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
        """:meth:`fold`, checkpointed when it carries a gradient: only its inputs are kept for backward, one layer's
        fold graph rebuilt at a time (else the whole prefix's fold buffers stay alive until backward)."""
        if self.fold_checkpoint and torch.is_grad_enabled() and any(x.requires_grad for x in (qkv, a, b)):
            from torch.utils.checkpoint import checkpoint

            return checkpoint(self.fold, layer, qkv, a, b, use_reentrant=False)
        return self.fold(layer, qkv, a, b)

    def warm_kernels(self, max_tokens: int) -> list[int]:
        """Pre-run fla's length-bucketed autotunes on every DeltaNet device up to ``max_tokens`` before stage 2's first
        step, so they never run in a backward at peak memory. Speed-only."""
        heads, dk, dv = self.cache.slot("a").heads, self.cache.slot("q_pre").head_dim, self.cache.slot("v_pre").head_dim
        done: list[int] = []
        for dev in dict.fromkeys(self.layer_devices[i] for i in self.delta_layers):
            done = gated_delta.warm(dev, heads=heads, dk=dk, dv=dv, max_tokens=max_tokens, dtype=self.dtype)
        return done

    def stage2_prefix_bytes(self) -> int:
        """Bytes per PREFIX token beyond ``batching.Footprint.prefix``'s slot terms: one DeltaNet layer's fold rebuilt
        in backward (activations + gradients), at this rank's heads."""
        heads, dk, dv = self.cache.slot("a").heads, self.cache.slot("q_pre").head_dim, self.cache.slot("v_pre").head_dim
        conv = sum(self.cache.slot(s).width for s in ("q_pre", "k_pre", "v_pre"))
        item = self.dtype.itemsize
        fwd = (conv + 4 * heads * dk + 2 * heads * (dk + dv) + heads * dv) * item + heads * (64 * 4 + 8) \
            + heads * dk * dv * 4 // 64
        return 2 * fwd

    def from_slots(self, slots: Slots, *, positions: Tensor, dtype: torch.dtype, frozen: bool) -> NativeCache:
        """A cache built at positions other than 0..T-1 per row is marked."""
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
                    cols = delta[i][0][..., -kernel:]     # slice BEFORE the pad: a view of a whole-prefix clone
                    cols = F.pad(cols, (kernel - cols.shape[-1], 0))   # would otherwise stay alive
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
        """:meth:`from_slots` (``frozen=False``, no grad) of mapped slots streamed as consecutive position ranges,
        never joined: attention K / V written into a preallocated cache, DeltaNet layers folded into a running S.
        Equal to :meth:`from_slots` up to float noise; records no DeltaNet inputs (``to_slots`` refused)."""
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

    # -- layout-only receivers
    def cache_rows(self, cache: NativeCache, length: int) -> Slots:
        """Base-class contract (a cache of exactly ``length`` positions), plus per DeltaNet layer ``conv`` = the last
        kernel - 1 pre-conv columns [conv dim, kernel - 1] (all a decode reads) and ``ssm`` = S [v heads, dk, dv]."""
        kernel = int(self.model.config.linear_conv_kernel_dim)
        out: Slots = {s: [None] * self.cache.n_layers for s in ("k", "v", "conv", "ssm")}
        for i in self.attn_layers:
            layer = cache.layers[i]
            if int(layer.keys.shape[2]) != length:
                raise ValueError(f"layer {i}: the cache holds {layer.keys.shape[2]} positions, not {length} (its "
                                 "DeltaNet states are as of its last position)")
            out["k"][i] = layer.keys[0].detach().cpu()
            out["v"][i] = layer.values[0].detach().cpu()
        for i in self.delta_layers:
            layer = cache.layers[i]
            conv = layer.conv_states[0][0]
            if int(conv.shape[-1]) != kernel:
                raise ValueError(f"layer {i}: conv state {tuple(conv.shape)} holds no {kernel} columns")
            out["conv"][i] = conv[:, 1:].detach().cpu().contiguous()
            out["ssm"][i] = layer.recurrent_states[0][0].detach().cpu()
        return out

    def prefix_bytes(self, tokens: int) -> int:
        """Bytes of :meth:`cache_rows` of a ``tokens``-position cache (K / V bf16, conv bf16, S float32)."""
        text = self.model.config
        conv = sum(self.cache.slot(s).width for s in ("q_pre", "k_pre", "v_pre"))
        state = int(text.linear_num_value_heads) * int(text.linear_key_head_dim) * int(text.linear_value_head_dim)
        per_layer = conv * (int(text.linear_conv_kernel_dim) - 1) * 2 + state * 4
        return 4 * self.n_kv * self.head_dim * len(self.attn_layers) * int(tokens) + per_layer * len(self.delta_layers)

    layout_folds: ClassVar[bool] = True

    @classmethod
    def layout_only(cls, spec: ModelSpec, device: str = "cpu") -> Qwen35Adapter:
        """Base-class contract (:class:`Qwen35Layout`): the DeltaNet folds' own weights (conv1d, A_log, dt_bias) are
        read from the checkpoint, nothing else; ``prefill_chunk`` = the spec's."""
        from kvt.models import registry

        cfg = registry.hf_config(spec)
        text = text_config(cfg)
        cache = cls.cache_spec_for(spec, cfg)
        a = Qwen35Layout.__new__(Qwen35Layout)
        a.spec, a.cache, a.placement = spec, cache, Placement(devices=(device,))
        a.tok = None   # type: ignore[assignment]
        a.model = _LayoutModel(text)   # type: ignore[assignment]
        a.prefill_chunk, a.train_mode, a.tp, a._rec, a.record_inputs = spec.prefill_chunk, False, None, None, False
        a.attn_layers, a.delta_layers = layer_ids(text)
        k = cache.slot("k")
        a.n_kv, a.head_dim = k.heads, k.head_dim
        a.codec = RotaryCodec(k.rope, a.head_dim)
        a.layer_devices = tuple(torch.device(device) for _ in range(cache.n_layers))
        a.rope_provenance = {}
        a._folds = _fold_weights(spec, text, a.delta_layers, torch.device(device))
        gated_delta.install()
        return a

    # -- decode / misc
    def stage2_token_bytes(self, role: str) -> int:
        """bf16 bytes stage 2 holds per PREFIX token in this model's slots: ``"source"`` = the feature slots routes
        read, ``"receiver"`` = the mapped slots (``h`` never mapped)."""
        if role not in ("source", "receiver"):
            raise ValueError(f"role {role!r}")
        keep = (lambda s: not s.mapped or s.name in ("k", "v")) if role == "source" else (lambda s: s.mapped)
        return sum(s.width * len(s.layers) for s in self.cache.slots if keep(s)) * 2

    def stage2_act_bytes(self) -> int:
        """Estimated bytes a frozen receiver forward saves per CONTINUATION token for its input gradient (linears,
        norms, activations, plus DeltaNet per-chunk fp32 states)."""
        text = self.model.config
        text = getattr(text, "text_config", None) or text
        per_layer = (8 * int(text.hidden_size) + 3 * int(text.intermediate_size)) * 2
        state = int(text.linear_num_value_heads) * int(text.linear_key_head_dim) * int(text.linear_value_head_dim) * 4
        return int(text.num_hidden_layers) * per_layer + len(self.delta_layers) * state // 64

    def new_decode_state(self, n_slots: int, capacity: int) -> DecodeState:
        """Static per-slot attention KV pages + DeltaNet conv / S storage (:mod:`kvt.models.qwen3_5_decode`)."""
        from kvt.models.qwen3_5_decode import Qwen35DecodeState

        return Qwen35DecodeState(self, n_slots, capacity)

    def decode_bytes(self) -> tuple[int, int]:
        """Attention K / V per token and DeltaNet conv state + S per slot of the decode state."""
        from kvt.models.qwen3_5_decode import decode_bytes

        return decode_bytes(self)

    def stream_bytes(self, tokens: int) -> int:
        """The streamed capture's cache: attention K / V per token and one row's DeltaNet state."""
        per_token, per_slot = self.decode_bytes()
        return per_token * int(tokens) + per_slot

    def decoder_layers(self) -> list[nn.Module]:
        return list(self._layers())

    def o_proj_inputs(self, ids: Tensor, cache: NativeCache, layers: Sequence[int]) -> list[Tensor]:
        """Last-position o_proj inputs [B, H*hd] float32 on CPU of full-attention ``layers`` (DeltaNet refused);
        ``cache`` is extended by ``ids``. Head-sharded: all ranks' query heads gathered (collective)."""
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


# -- layout-only receiver
FOLD_PARAMS = ("conv1d.weight", "conv1d.bias", "A_log", "dt_bias")


class _LayoutModel:
    """What a layout-only receiver's cache code reads of a model: its text ``config``."""

    def __init__(self, config: PretrainedConfig) -> None:
        self.config = config


def _snapshot(spec: ModelSpec) -> Any:
    """The local checkpoint directory of ``spec`` at its pinned revision."""
    from pathlib import Path

    from kvt import paths

    if Path(spec.hf_id).is_dir():
        return Path(spec.hf_id)
    org, name = spec.hf_id.split("/", 1)
    return paths.weights_cache(spec.hf_cache) / f"models--{org}--{name}" / "snapshots" / spec.revision


def _fold_weights(spec: ModelSpec, text: PretrainedConfig, layers: Sequence[int], device: torch.device
                  ) -> dict[int, Any]:
    """Per DeltaNet layer, the module-like namespace :meth:`Qwen35Adapter._fold_range` reads: conv1d, A_log, dt_bias in
    bf16 (as the bf16 load holds them) and the layer geometry, from the text model's checkpoint tensors."""
    import json
    from types import SimpleNamespace

    from safetensors import safe_open

    root = _snapshot(spec)
    index = root / "model.safetensors.index.json"
    files = json.loads(index.read_text())["weight_map"] if index.is_file() else None
    if files is None:
        with safe_open(str(root / "model.safetensors"), framework="pt", device="cpu") as f:
            files = dict.fromkeys(f.keys(), "model.safetensors")
    hk, hv = int(text.linear_num_key_heads), int(text.linear_num_value_heads)
    dk, dv = int(text.linear_key_head_dim), int(text.linear_value_head_dim)
    out: dict[int, Any] = {}
    for i in layers:
        got: dict[str, Tensor | None] = {}
        for p in FOLD_PARAMS:
            keys = [k for k in files if k.endswith(f"layers.{i}.linear_attn.{p}") and not k.startswith("mtp")
                    and "visual" not in k]
            if len(keys) > 1 or (not keys and p != "conv1d.bias"):
                raise ValueError(f"{spec.name}: checkpoint keys for layer {i} {p}: {keys}")
            got[p] = None
            if keys:
                with safe_open(str(root / files[keys[0]]), framework="pt", device="cpu") as f:
                    got[p] = f.get_tensor(keys[0]).to(device=device, dtype=torch.bfloat16)
        out[i] = SimpleNamespace(linear_attn=SimpleNamespace(
            conv1d=SimpleNamespace(weight=got["conv1d.weight"], bias=got["conv1d.bias"]), A_log=got["A_log"],
            dt_bias=got["dt_bias"], activation=text.hidden_act, key_dim=hk * dk, value_dim=hv * dv, head_k_dim=dk,
            head_v_dim=dv, num_k_heads=hk, num_v_heads=hv))
    return out


class Qwen35Layout(Qwen35Adapter):
    """A weightless Qwen3.5 receiver (:meth:`Qwen35Adapter.layout_only`): packs mapped prefixes on its device, bf16,
    folding DeltaNet states with the checkpoint's fold weights only; every forward raises."""

    weightless: ClassVar[bool] = True
    _folds: dict[int, Any]

    @property
    def dtype(self) -> torch.dtype:   # type: ignore[override]
        return torch.bfloat16

    def forward(self, *args: Any, **kwargs: Any) -> ForwardOut:
        raise RuntimeError(f"{self.spec.name}: a layout-only receiver has no weights to run")

    def _layers(self) -> Any:
        return self._folds

    def decoder_layers(self) -> list[nn.Module]:
        raise RuntimeError(f"{self.spec.name}: a layout-only receiver has no layers")
