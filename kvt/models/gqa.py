"""GqaAdapter: grouped-query-attention decoders on transformers 5.20 native classes.

Families (``FAMILIES``, keyed by the text config's ``model_type``; any other model type is a hard error):

* ``qwen3`` -- Qwen3 (``q_norm`` / ``k_norm`` before RoPE, half-split RoPE).
* ``ministral3`` -- Ministral-3 / Mistral-Medium-3.5: the TEXT model of a ``Mistral3ForConditionalGeneration``
  checkpoint, built as the native ``Ministral3ForCausalLM`` (yarn RoPE, Llama-4 query scaling
  ``1 + beta * log(1 + floor(pos / original_max))`` applied to the queries AFTER RoPE, so cached keys are plain RoPE'd
  keys). The vision tower is never built: the weights are streamed by :mod:`kvt.models.fp8_dequant` with the
  checkpoint's key-prefix remap and ``skip_modules``, FP8 tensors dequantized to bf16. The tokenizer gets the old
  ``<s> $A`` post-processor (old ``mistral3.load_tokenizer``); kvt itself always encodes with
  ``add_special_tokens=False``.
* ``ernie4_5`` / ``ernie4_5_moe`` -- ERNIE-4.5 dense / MoE (interleaved RoPE in float32).

Slots ``k`` / ``v`` (width n_kv * head_dim, head-major): ``k`` is the RoPE-free key (Qwen3: the ``k_norm`` output),
stripped in float32 at each column's token position and rounded once to the cache dtype (as the old capture and
stage-2 paths did); ``v`` the value. RoPE frequencies come from the model's own rotary class (``rope_spec``) and
``load`` ends with the RoPE self-check (``rope_provenance``). A cache whose columns may not hold positions 0..T-1 (a
left-padded or position-shifted ``forward``, or ``from_slots`` at other positions) is marked with the shared rule of
``kvt.models.base``; ``to_slots`` then needs ``positions`` and the decode state refuses it as a prefix.
``from_slots`` re-applies RoPE in the target dtype (cast first, then rotate, as the old stage-2
``DocObjective.map_layer`` and the bf16 eval bridge did), on each layer's device. ``frozen=True`` gives the old
``distill.prefix_cache``: a cache whose layers return ``cat(prefix, new)`` and never store, so the grad-carrying prefix
is immutable and activation recompute sees identical keys.

Decoding (``new_decode_state``): :class:`GqaDecodeState`, a static per-slot store (one fixed-shape buffer per layer on
that layer's device, plus one scratch column) driven by ``kvt/engine/ring.py``. Each slot keeps its own contiguous
columns ``[0, length)``; a step writes every active slot's token at its own column (inactive slots write the scratch
column, so they stay unchanged) and attends with flex decoding over each slot's LIVE key blocks only (a
``BlockMask`` with ``length // CACHE_ALIGN + 1`` blocks per slot, masked to columns ``<= length``), so a step reads
each slot's filled length, not its capacity; a prompt tail (``extend``) runs SDPA over the slot's live columns. Shapes
and buffers are fixed per state, with no host sync inside ``step``, so a single-device dense state can be captured in
a CUDA graph (``graphable``, :meth:`GqaDecodeState.compile_step`); MoE families decode eagerly (``GqaFamily.graphs``).

Capabilities: ATTENTION_OUTPUT (``attention_probe``, the HeteroFold teacher of the old ``attn_calib``),
ATTENTION_SCORES (``attention_mass``, the old ``rwridge.retrieval_attention_mass``) and ATTENTION_PROBS
(``per_layer_capture``, the old ``distill.PerLayerCapture``). Queries for the first two are recomputed from the
attention input exactly as the model computes them (``q_proj`` -> ``q_norm`` if any -> RoPE -> ministral3 query
scale), in the model dtype for the probe (old attn_calib) and in float32 for the mass (old rwridge).
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import torch
from torch import Tensor, nn

from kvt.models.base import (
    AdapterKind,
    AttnProbe,
    CacheSpec,
    Capability,
    ForwardOut,
    ModelAdapter,
    NativeCache,
    PerLayerTrace,
    Placement,
    Slot,
    Slots,
    is_shifted,
    mark_shifted,
    sdpa_first,
    shifted_feed,
)
from kvt.models.placement import on_device
from kvt.models.rope import RotaryCodec, rope_spec

if TYPE_CHECKING:
    from transformers import PretrainedConfig, PreTrainedTokenizerBase

    from kvt.config.schema import ModelSpec


# ------------------------------------------------------------------------------------------------- families
@dataclass(frozen=True)
class GqaFamily:
    """What differs between the GQA model types. ``query_scale``: Llama-4 query scaling after RoPE
    (``rope_parameters["llama_4_scaling_beta"]`` / ``original_max_position_embeddings``). ``bos_post_processor``: the
    tokenizer prepends its BOS when asked for special tokens (old Mistral3 tokenizer). ``graphs``: decode steps may be
    CUDA-graphed (False for MoE: the old code decoded expert loops eagerly)."""

    model_type: str
    query_scale: bool = False
    bos_post_processor: bool = False
    graphs: bool = True


FAMILIES: dict[str, GqaFamily] = {f.model_type: f for f in (
    GqaFamily("qwen3"),
    GqaFamily("ministral3", query_scale=True, bos_post_processor=True),
    GqaFamily("ernie4_5"),
    GqaFamily("ernie4_5_moe", graphs=False),
)}

ATTN_IMPL = "sdpa"            # the attention the models load with (as the old loaders)
CAUSAL_IMPL = "kvt_causal"    # what an sdpa model runs after ``from_model``: sdpa + lower-right causal flash on a cache
GQA_IMPL = "kvt_gqa_decode"   # decode-state attention (old reason.GQA_IMPL)
CACHE_ALIGN = 128             # decode-state columns rounded up to this = the flex KV block a step reads per slot


def text_config(hf_config: PretrainedConfig) -> PretrainedConfig:
    """The decoder (text) config of a plain or multimodal config."""
    get = getattr(hf_config, "get_text_config", None)
    return get(decoder=True) if get is not None else hf_config


def family_of(hf_config: PretrainedConfig) -> GqaFamily:
    """The GQA family of a config; an unknown ``model_type`` is a hard error."""
    mt = getattr(text_config(hf_config), "model_type", None)
    if mt not in FAMILIES:
        raise ValueError(f"GqaAdapter: unsupported model_type {mt!r} (supported: {sorted(FAMILIES)})")
    return FAMILIES[mt]


def _geometry(text: PretrainedConfig) -> tuple[int, int, int, int]:
    """(layers, query heads, kv heads, head_dim) of a text config."""
    n_q = int(text.num_attention_heads)
    n_kv = int(getattr(text, "num_key_value_heads", None) or n_q)
    hd = int(getattr(text, "head_dim", None) or text.hidden_size // n_q)
    if n_q % n_kv:
        raise ValueError(f"query heads {n_q} not a multiple of KV heads {n_kv}")
    return int(text.num_hidden_layers), n_q, n_kv, hd


def _check_full_attention(text: PretrainedConfig) -> None:
    """Slots are whole-sequence caches: sliding-window layers are refused."""
    if getattr(text, "sliding_window", None) is not None:
        raise ValueError(f"{text.model_type}: sliding_window={text.sliding_window} is not supported (full caches only)")
    kinds = set(getattr(text, "layer_types", None) or ())
    if kinds - {"full_attention"}:
        raise ValueError(f"{text.model_type}: layer types {sorted(kinds)} (full_attention only)")


# ------------------------------------------------------------------------------------------------- loading
def _weights_cache(spec: ModelSpec) -> str:
    from kvt import paths

    return str(paths.weights_cache(spec.hf_cache))


def _set_tensor(model: nn.Module, name: str, tensor: Tensor) -> None:
    """Replace parameter / buffer ``name`` of a (meta) model by ``tensor`` (shapes must agree)."""
    mod_name, _, leaf = name.rpartition(".")
    mod = model.get_submodule(mod_name)
    if leaf in mod._parameters:
        old = mod._parameters[leaf]
        if tuple(old.shape) != tuple(tensor.shape):
            raise ValueError(f"{name}: checkpoint shape {tuple(tensor.shape)} != model {tuple(old.shape)}")
        mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in mod._buffers:
        mod._buffers[leaf] = tensor
    else:
        raise KeyError(f"{name}: no such parameter")


def _load_streamed(spec: ModelSpec, text: PretrainedConfig, dmap: dict[str, str], dtype: torch.dtype) -> nn.Module:
    """Meta-device text model, then every checkpoint tensor streamed to its device (remap, skip, FP8 dequant), the
    rotary buffers computed on the embedding device, tied head re-tied, accelerate hooks when multi-device (old
    ``mistral3.load_ministral3`` / ``load_weights`` / ``_finish``)."""
    from transformers import AutoModelForCausalLM

    from kvt.models.fp8_dequant import CheckpointIndex, checkpoint_dir, stream_state_dict
    from kvt.models.placement import module_device

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(text, dtype=dtype, attn_implementation=ATTN_IMPL)
    tied = bool(getattr(text, "tie_word_embeddings", False))
    expected = {n for n, _ in model.named_parameters()}
    if tied:
        expected.discard("lm_head.weight")
    index = CheckpointIndex.of(checkpoint_dir(spec.hf_id, spec.revision, cache_dir=_weights_cache(spec)))
    loaded: set[str] = set()
    for name, t in stream_state_dict(index, dict(spec.weight_key_remap), tuple(spec.skip_modules),
                                     device_of=lambda n: module_device(dmap, n), dtype=dtype):
        if name not in expected:
            if tied and name == "lm_head.weight":   # the checkpoint's copy of a tied head is not used
                continue
            raise KeyError(f"{spec.name}: checkpoint tensor -> {name} has no model parameter")
        _set_tensor(model, name, t)
        loaded.add(name)
    missing = expected - loaded
    if missing:
        raise KeyError(f"{spec.name}: {len(missing)} model parameters not in the checkpoint, e.g. {sorted(missing)[:5]}")
    dev0 = torch.device(dmap["model.embed_tokens"])
    rotary = model.model.rotary_emb
    model.model.rotary_emb = type(rotary)(config=model.config).to(dev0)   # inv_freq stays float32
    if tied:
        model.lm_head.weight = model.model.embed_tokens.weight
    leftover = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    if leftover:
        raise RuntimeError(f"{spec.name}: tensors left on the meta device: {leftover[:5]}")
    if len(set(dmap.values())) > 1:
        from accelerate import dispatch_model

        dispatch_model(model, device_map=dmap, skip_keys=model._skip_keys_device_placement)
    return model


def _load_pretrained(spec: ModelSpec, dmap: dict[str, str], dtype: torch.dtype) -> nn.Module:
    from transformers import AutoModelForCausalLM

    devices = set(dmap.values())
    return AutoModelForCausalLM.from_pretrained(
        spec.hf_id, revision=spec.revision, cache_dir=_weights_cache(spec), dtype=dtype, attn_implementation=ATTN_IMPL,
        device_map=dmap if len(devices) > 1 else {"": next(iter(devices))})


def load_text_model(spec: ModelSpec, placement: Placement, *, dtype: torch.dtype = torch.bfloat16
                    ) -> tuple[nn.Module, dict[str, str]]:
    """The frozen text causal LM of ``spec`` over ``placement`` (eval mode, no parameter grads) and its device map.
    Checkpoints whose keys or dtypes differ from the text model (a ``weight_key_remap``, ``fp8_dequant`` weights, a
    multimodal config) are streamed; plain ones load through ``from_pretrained``."""
    from kvt.models import registry
    from kvt.models.placement import device_map

    if spec.weights == "fp8_native":
        raise ValueError(f"{spec.name}: GqaAdapter loads bf16 or fp8_dequant weights, not fp8_native")
    cfg = registry.hf_config(spec)
    text = text_config(cfg)
    GqaAdapter.cache_spec_for(spec, cfg)     # family, attention kind and geometry checks before any weight is read
    composite = text is not cfg
    if composite and not spec.weight_key_remap:
        raise ValueError(f"{spec.name}: a multimodal checkpoint needs weight_key_remap (text model only)")
    dmap = device_map(spec, placement, cfg)
    if getattr(text, "tie_word_embeddings", False) and dmap.get("lm_head") != dmap.get("model.embed_tokens"):
        raise ValueError(f"{spec.name}: a tied lm_head must sit on the embedding device ({dmap})")
    if spec.weights == "fp8_dequant" or spec.weight_key_remap or composite:
        model = _load_streamed(spec, text, dmap, dtype)
    else:
        model = _load_pretrained(spec, dmap, dtype)
    model.eval()
    model.requires_grad_(False)
    return model, dmap


def load_gqa_tokenizer(spec: ModelSpec, hf_config: PretrainedConfig) -> PreTrainedTokenizerBase:
    """The pinned tokenizer; families with ``bos_post_processor`` get the old Mistral3 ``<s> $A`` post-processor
    (BOS prepended only when special tokens are requested; kvt encodes with ``add_special_tokens=False``)."""
    from kvt.models import registry

    tok = registry.load_tokenizer(spec)
    if family_of(hf_config).bos_post_processor:
        from tokenizers.processors import TemplateProcessing

        bos, bos_id = tok.bos_token, tok.bos_token_id
        want = getattr(text_config(hf_config), "bos_token_id", None)
        if bos is None or (want is not None and bos_id != want):
            raise ValueError(f"{spec.name}: tokenizer BOS {bos!r} (id {bos_id}) != config bos_token_id {want}")
        tok._tokenizer.post_processor = TemplateProcessing(single=f"{bos} $A", pair=f"{bos} $A {bos}:1 $B:1",
                                                           special_tokens=[(bos, bos_id)])
    return tok


# ------------------------------------------------------------------------------------------------- caches
def _cache_layer_classes() -> tuple[type, type]:
    """(frozen prefix layer, decode-state layer) classes, built lazily (transformers imported on first use)."""
    if _CLASSES:
        return _CLASSES["frozen"], _CLASSES["slot"]
    from transformers.cache_utils import CacheLayerMixin, DynamicLayer

    class FrozenPrefixLayer(DynamicLayer):
        """A FIXED prefix (old ``distill._PrefixLayer``): ``update`` returns ``cat(prefix, new)`` exactly as
        DynamicLayer does but stores nothing, so a forward leaves the cache unchanged (activation recompute in
        backward sees identical keys) and the prefix is never copied into the cache."""

        def update(self, key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
            return torch.cat([self.keys, key_states], dim=-2), torch.cat([self.values, value_states], dim=-2)

    class SlotLayer(CacheLayerMixin):
        """One layer of :class:`GqaDecodeState`: static ``[slots, n_kv, columns, head_dim]`` keys / values. ``update``
        writes token q of row b at column ``cols[b, q]`` of slot ``rows[b]`` (index_put on fixed buffers) and returns
        the rows' whole columns, whose live part the caller's mask selects (``step``: a flex ``BlockMask``; ``fill``
        of one row: the first T columns). A ``fill`` of several rows sets ``shared`` = the [1, n_kv, start, D] prefix
        columns every row holds; ``update`` then returns that prefix (expanded) followed by the new keys / values,
        which is all those rows attend to, without gathering the slots."""

        is_compileable = True
        is_sliding = False

        def __init__(self, keys: Tensor, values: Tensor) -> None:
            super().__init__()
            self.keys, self.values = keys, values
            self.dtype, self.device = keys.dtype, keys.device
            self.is_initialized = True
            self.rows: slice = slice(None)
            self.b_idx: Tensor | None = None
            self.cols: Tensor | None = None
            self.shared: tuple[Tensor, Tensor] | None = None

        def lazy_initialization(self, key_states: Tensor, value_states: Tensor) -> None:  # storage is preallocated
            return None

        def update(self, key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
            ks, vs = self.keys[self.rows], self.values[self.rows]
            ks[self.b_idx, :, self.cols] = key_states.transpose(1, 2)
            vs[self.b_idx, :, self.cols] = value_states.transpose(1, 2)
            if self.shared is None:
                return ks, vs
            pk, pv = self.shared
            if pk.shape[2] == 0:
                return key_states, value_states
            b = key_states.shape[0]
            return (torch.cat([pk.expand(b, -1, -1, -1), key_states], 2),
                    torch.cat([pv.expand(b, -1, -1, -1), value_states], 2))

        def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
            return int(self.keys.shape[2]), 0

        def get_seq_length(self) -> int:
            return 0

        def get_max_length(self) -> int:
            return int(self.keys.shape[2])

    _CLASSES.update(frozen=FrozenPrefixLayer, slot=SlotLayer)
    return FrozenPrefixLayer, SlotLayer


_CLASSES: dict[str, type] = {}


def _cache_of(layers: list[Any]) -> NativeCache:
    from transformers.cache_utils import Cache

    return Cache(layers=layers)


# ------------------------------------------------------------------------------------------------- attention
def _slot_attention(module: nn.Module, query: Tensor, key: Tensor, value: Tensor, attention_mask: Any,
                    scaling: float | None = None, dropout: float = 0.0, **_: Any) -> tuple[Tensor, None]:
    """Decode-state attention: query [B, Hq, Q, D], key / value [B, Hk, C, D] (the slots' whole columns). A
    ``BlockMask`` (``step``) runs flex attention with grouped queries over the live key blocks only (fp32
    accumulation); ``extend`` passes a [1, 1, Q, T] marker (an expanded scalar: only its shape is read) and its Q
    queries attend lower-right causally to the slot's first T columns (the prefix and the tail so far) through
    ``_causal_attention``: SDPA with no mask tensor and no repeated KV heads (flash where available). Returns
    [B, Q, Hq, D] like ``sdpa_attention_forward``."""
    from torch.nn.attention.flex_attention import BlockMask, flex_attention

    if isinstance(attention_mask, BlockMask):
        inline = torch.compiler.is_compiling() or query.device.type == "cpu"   # traced into the graph, or CPU
        out = (flex_attention if inline else _compiled_flex())(query, key, value, block_mask=attention_mask,
                                                               scale=scaling, enable_gqa=True)
        return out.transpose(1, 2).contiguous(), None
    t = attention_mask.shape[-1]
    return _causal_attention(module, query, key[:, :, :t], value[:, :, :t], None, scaling=scaling)


@functools.cache
def _compiled_flex() -> Callable[..., Any]:
    """flex_attention compiled on its own, for eager (not graphed) GPU decode steps: uncompiled flex materialises every
    score."""
    from torch.nn.attention.flex_attention import flex_attention

    return torch.compile(flex_attention)


def _causal_mask(*args: Any, **kw: Any) -> Tensor | None:
    """``CAUSAL_IMPL``'s mask: None (no mask is built) when it would be the plain causal mask aligned to the last key
    (no padding, no extra mask function, a cache of exactly ``q_offset`` past columns); else sdpa's boolean mask."""
    from transformers.masking_utils import sdpa_mask

    q_off, kv_off = kw.get("q_offset", 0), kw.get("kv_offset", 0)
    if (kw.get("allow_is_causal_skip", True) and kw.get("attention_mask") is None and kw.get("local_size") is None
            and isinstance(q_off, int) and isinstance(kv_off, int)
            and q_off + kw["q_length"] == kv_off + kw["kv_length"]):
        return None
    return sdpa_mask(*args, **kw)


def _causal_attention(module: nn.Module, query: Tensor, key: Tensor, value: Tensor, attention_mask: Tensor | None,
                      dropout: float = 0.0, scaling: float | None = None, **kw: Any) -> tuple[Tensor, None]:
    """``CAUSAL_IMPL``: sdpa, except that Q > 1 queries on a cache of more keys with no mask (``_causal_mask``) run
    SDPA with a lower-right ``CausalBias``: every query sees all earlier keys, as the boolean mask said, but no mask is
    built, so CUDA dispatches to flash attention with grouped KV heads (or, off flash, to the masked-free efficient
    kernel on repeated heads). Returns [B, Q, Hq, D] like ``sdpa_attention_forward``."""
    from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward

    q, kv = query.shape[2], key.shape[2]
    causal = kw.get("is_causal", getattr(module, "is_causal", True))
    if attention_mask is not None or q == 1 or q == kv or dropout or not causal:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kw)
    from torch.backends.cuda import SDPAParams, can_use_flash_attention
    from torch.nn.attention.bias import causal_lower_right

    groups = query.shape[1] // key.shape[1]
    gqa = groups > 1 and query.is_cuda and can_use_flash_attention(SDPAParams(query, key, value, None, 0.0, False,
                                                                             True))
    if groups > 1 and not gqa:
        key, value = repeat_kv(key, groups), repeat_kv(value, groups)
    out = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=causal_lower_right(q, kv),
                                                           scale=scaling, enable_gqa=gqa)
    return out.transpose(1, 2).contiguous(), None


def _register_gqa() -> None:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if CAUSAL_IMPL not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(CAUSAL_IMPL, _causal_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(CAUSAL_IMPL, _causal_mask)
    if GQA_IMPL not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(GQA_IMPL, _slot_attention)
        # the decode state always passes its own 4-D mask; a 2-D one would still be materialised (never skipped)
        ALL_MASK_ATTENTION_FUNCTIONS.register(
            GQA_IMPL, lambda *a, **k: sdpa_mask(*a, **{**k, "allow_is_causal_skip": False}))


@contextmanager
def _attn_impl(model: nn.Module, impl: str) -> Iterator[None]:
    """Run the model's attention modules with ``impl`` inside the block (they read the shared config)."""
    cfg = model.config
    prev = cfg._attn_implementation
    cfg._attn_implementation = impl
    try:
        yield
    finally:
        cfg._attn_implementation = prev


@contextmanager
def _hooks(handles: list[Any]) -> Iterator[None]:
    """Remove the hook ``handles`` when the block ends."""
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def _attn_input(args: tuple, kwargs: dict) -> Tensor:
    """The hidden states a decoder layer passes to ``self_attn`` (by keyword in tf5; positional fallback)."""
    return args[0] if args else kwargs["hidden_states"]


# ------------------------------------------------------------------------------------------------- adapter
class GqaAdapter(ModelAdapter):
    capabilities: ClassVar[Capability] = (Capability.ATTENTION_OUTPUT | Capability.ATTENTION_SCORES
                                          | Capability.ATTENTION_PROBS)
    engine: ClassVar[Literal["ring", "padded"]] = "ring"
    kind: ClassVar[AdapterKind] = "gqa"
    ROUTES: ClassVar[Mapping[str, tuple[str, ...]]] = {"k": ("k",), "v": ("v",)}
    SLOT_SCHEME: ClassVar[str] = "gqa-fp32strip-v1"
    """``k`` = the cached key with RoPE stripped in float32 at its token position, rounded once to the cache dtype;
    ``v`` = the cached value."""

    def __init__(self, spec: ModelSpec, model: nn.Module, tok: PreTrainedTokenizerBase, cache: CacheSpec,
                 placement: Placement, layer_devices: Sequence[str | torch.device], *, prefill_chunk: int | None,
                 train: bool) -> None:
        self.spec, self.model, self.tok, self.cache, self.placement = spec, model, tok, cache, placement
        self.layer_devices = tuple(torch.device(d) for d in layer_devices)
        self.prefill_chunk = prefill_chunk
        self.train_mode = train
        self.family = family_of(model.config)
        n, self.n_heads, self.n_kv, self.head_dim = _geometry(model.config)
        if n != cache.n_layers or len(self.layer_devices) != n:
            raise ValueError(f"{spec.name}: {n} layers, cache spec {cache.n_layers}, {len(self.layer_devices)} devices")
        self.codec = RotaryCodec(cache.slot("k").rope, self.head_dim)
        self.dtype = model.model.embed_tokens.weight.dtype

    # ---------------------------------------------------------------------------------------------- geometry / load
    @classmethod
    def cache_spec_for(cls, spec: ModelSpec, hf_config: PretrainedConfig) -> CacheSpec:
        text = text_config(hf_config)
        family_of(text)
        _check_full_attention(text)
        if set(spec.rope) != {"k", "v"} or spec.rope["v"] != "none" or spec.rope["k"] not in ("half", "interleaved"):
            raise ValueError(f"{spec.name}: GQA rope must be {{k = half|interleaved, v = none}}, got {dict(spec.rope)}")
        n, _n_q, n_kv, hd = _geometry(text)
        rope = rope_spec(spec.rope["k"], text)
        got = {"layers": n, "kv_heads": n_kv, "head_dim": hd}
        if dict(spec.geometry) != got:
            raise ValueError(f"{spec.name}: geometry {dict(spec.geometry)} != checkpoint {got}")
        layers = tuple(range(n))
        return CacheSpec(n_layers=n, slots=(Slot("k", n_kv * hd, n_kv, rope, layers),
                                            Slot("v", n_kv * hd, n_kv, None, layers)))

    @classmethod
    def load(cls, spec: ModelSpec, placement: Placement, *, train: bool = False,
             prefill_chunk: int | None = None) -> GqaAdapter:
        model, dmap = load_text_model(spec, placement)
        return cls.from_model(spec, model, dmap, placement, train=train, prefill_chunk=prefill_chunk)

    @classmethod
    def from_model(cls, spec: ModelSpec, model: nn.Module, dmap: dict[str, str], placement: Placement, *,
                   train: bool = False, prefill_chunk: int | None = None) -> GqaAdapter:
        """Bind an already loaded text model (:func:`load_text_model`, any dtype) to its spec, tokenizer and devices,
        then run the RoPE self-check (raises on failure; ``rope_provenance`` = its report). An sdpa model runs
        ``CAUSAL_IMPL`` from here on (exact: the same keys per query, without a materialised mask)."""
        from kvt.models.placement import layer_devices

        cache = cls.cache_spec_for(spec, model.config)
        _register_gqa()
        if model.config._attn_implementation == ATTN_IMPL:
            model.config._attn_implementation = CAUSAL_IMPL
        a = cls(spec, model, load_gqa_tokenizer(spec, model.config), cache, placement,
                layer_devices(dmap, cache.n_layers), prefill_chunk=prefill_chunk, train=train)
        a.rope_provenance = a.rope_selfcheck()
        return a

    # ---------------------------------------------------------------------------------------------- forward
    def _grad(self) -> AbstractContextManager[Any]:
        return nullcontext() if self.train_mode else torch.no_grad()

    def _layers(self) -> nn.ModuleList:
        return self.model.model.layers

    def new_cache(self, batch: int = 1) -> NativeCache:
        from transformers import DynamicCache

        return DynamicCache(config=self.model.config)

    def forward(self, ids: Tensor, cache: NativeCache, *, position_ids: Tensor, attention_mask: Tensor | None = None,
                logits_to_keep: int | slice = 1, hidden_layers: Sequence[int] = ()) -> ForwardOut:
        """One forward on ``cache`` (extended in place; a frozen prefix is never extended). Logits come back in the
        model dtype; ``position_ids`` may be [T] or [B, T]. A train-mode adapter keeps autograd, an eval-mode one runs
        under ``no_grad``. A left-padded or position-shifted feed marks the cache (module docstring). Attention runs
        :func:`~kvt.models.base.sdpa_first`."""
        dev = self.input_device
        pos = position_ids if position_ids.ndim == 2 else position_ids[None]
        if not is_shifted(cache) and shifted_feed(int(cache.get_seq_length()), pos, attention_mask):
            mark_shifted(cache)
        hidden: dict[int, Tensor] = {}
        handles = [self._layers()[i].register_forward_hook(self._keep_output(hidden, i)) for i in set(hidden_layers)]
        with _hooks(handles), self._grad(), sdpa_first():
            out = self.model(input_ids=ids.to(dev), past_key_values=cache, position_ids=pos.to(dev),
                             attention_mask=None if attention_mask is None else attention_mask.to(dev),
                             use_cache=True, logits_to_keep=logits_to_keep)
        return ForwardOut(logits=out.logits, cache=cache, hidden=tuple(hidden[i] for i in hidden_layers))

    @staticmethod
    def _keep_output(store: dict[int, Tensor], i: int) -> Callable[..., None]:
        def hook(_m: nn.Module, _args: tuple, out: Any) -> None:
            store[i] = out[0] if isinstance(out, tuple) else out
        return hook

    # ---------------------------------------------------------------------------------------------- slots
    def _kv(self, cache: NativeCache) -> list[tuple[Tensor, Tensor]]:
        n = self.cache.n_layers
        if len(cache.layers) < n or any(not layer.is_initialized for layer in cache.layers[:n]):
            raise ValueError(f"cache holds {len(cache.layers)} layers, {n} needed (all initialized)")
        return [(layer.keys, layer.values) for layer in cache.layers[:n]]

    def to_slots(self, cache: NativeCache, *, stride: int = 1, positions: Tensor | None = None) -> Slots:
        """Base-class contract: ``positions`` [B, T] (or [1, T]) = each column's token position, required for a
        marked (left-padded / shifted) cache; the strip runs in float32 and rounds once."""
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        kv = self._kv(cache)
        b0, t0 = int(kv[0][0].shape[0]), int(kv[0][0].shape[2])
        if positions is None:
            if is_shifted(cache):
                raise ValueError("this cache is left-padded or was fed at positions other than its columns: pass "
                                 "positions [B, T] to to_slots (DECISIONS #24 B2)")
            pos = torch.arange(0, t0, stride, device=kv[0][0].device)
        else:
            pos = torch.as_tensor(positions).long()
            if pos.ndim != 2 or pos.shape[1] != t0 or pos.shape[0] not in (1, b0):
                raise ValueError(f"positions must be [B, T] = [{b0}, {t0}] (or [1, {t0}]), got {tuple(pos.shape)}")
            pos = pos[:, ::stride]
        out: Slots = {"k": [], "v": []}
        for k, v in kv:
            b, h, _t, d = k.shape
            ks, vs = k[:, :, ::stride], v[:, :, ::stride]
            ks = self.codec.strip(ks.float(), pos.to(k.device)).to(k.dtype)
            n = ks.shape[2]
            out["k"].append(ks.transpose(1, 2).reshape(b, n, h * d))
            out["v"].append(vs.transpose(1, 2).reshape(b, n, h * d))
        return out

    def _heads(self, x: Tensor, dtype: torch.dtype) -> Tensor:
        """[B, T, n_kv * hd] slot tensor -> [B, n_kv, T, hd] in ``dtype``."""
        b, t, w = x.shape
        if w != self.n_kv * self.head_dim:
            raise ValueError(f"slot width {w} != {self.n_kv} x {self.head_dim}")
        return x.to(dtype).reshape(b, t, self.n_kv, self.head_dim).transpose(1, 2)

    def from_slots(self, slots: Slots, *, positions: Tensor, dtype: torch.dtype, frozen: bool) -> NativeCache:
        """Base-class contract; a cache built at positions other than 0..T-1 per row is marked shifted (B2)."""
        n = self.cache.n_layers
        if len(slots["k"]) != n or len(slots["v"]) != n:
            raise ValueError(f"slots must hold {n} layers")
        pairs = []
        for i in range(n):
            k, v = self._heads(slots["k"][i], dtype), self._heads(slots["v"][i], dtype)
            k = self.codec.apply(k, positions.to(k.device))
            dev = self.layer_devices[i]
            pairs.append((k.to(dev), v.to(dev)))
        frozen_cls, _ = _cache_layer_classes()
        cache = _cache_of([frozen_cls() for _ in pairs]) if frozen else self.new_cache(int(pairs[0][0].shape[0]))
        for layer, (k, v) in zip(cache.layers, pairs, strict=True):
            layer.lazy_initialization(k, v)
            layer.keys, layer.values = k, v
        p = torch.as_tensor(positions).long().cpu()
        if not bool((p == torch.arange(p.shape[-1])).all()):
            mark_shifted(cache)
        return cache

    # ---------------------------------------------------------------------------------------------- decode / misc
    def new_decode_state(self, n_slots: int, capacity: int) -> GqaDecodeState:
        return GqaDecodeState(self, n_slots, capacity)

    def decoder_layers(self) -> list[nn.Module]:
        return list(self._layers())

    def o_proj_inputs(self, ids: Tensor, cache: NativeCache, layers: Sequence[int]) -> list[Tensor]:
        """Last-position o_proj inputs [B, H*hd] float32 on the CPU (old ``arm.AttentionCapture``); ``cache`` is
        extended by ``ids`` at positions continuing from its length."""
        got: dict[int, Tensor] = {}

        def pre(i: int) -> Callable[..., None]:
            def hook(_m: nn.Module, args: tuple) -> None:
                got[i] = args[0][:, -1, :].detach().float().cpu()
            return hook

        handles = [self._layers()[i].self_attn.o_proj.register_forward_pre_hook(pre(i)) for i in set(layers)]
        past = int(cache.get_seq_length())
        pos = torch.arange(past, past + ids.shape[1])[None].expand(ids.shape[0], -1)
        with _hooks(handles), torch.no_grad():
            self.forward(ids, cache, position_ids=pos)
        return [got[i] for i in layers]

    # ---------------------------------------------------------------------------------------------- capabilities
    def queries(self, layer: int, hidden: Tensor, positions: Tensor, *, dtype: torch.dtype) -> Tensor:
        """The effective queries [B, H, Q, hd] of decoder ``layer`` for attention inputs ``hidden`` [B, Q, d_model]
        at absolute ``positions`` [Q]: ``q_proj`` -> ``q_norm`` (when the model has one) -> RoPE in ``dtype`` ->
        the ministral3 Llama-4 query scale (``scale.to(dtype)``, as the model). In the model dtype this is exactly
        the query the model attends with."""
        attn = self._layers()[layer].self_attn
        b, q_len, _ = hidden.shape
        q = attn.q_proj(hidden).view(b, q_len, -1, self.head_dim)
        norm = getattr(attn, "q_norm", None)
        if norm is not None:
            q = norm(q)
        q = q.transpose(1, 2).to(dtype)
        positions = positions.to(q.device)
        q = self.codec.apply(q, positions)
        if self.family.query_scale:
            params = self.model.config.rope_parameters
            beta = float(params.get("llama_4_scaling_beta") or 0.0)
            if beta:
                scale = 1 + beta * torch.log(1 + torch.floor(positions / params["original_max_position_embeddings"]))
                q = q * scale[None, None, :, None].to(q.dtype)
        return q

    def _capture_inputs(self, ids: Tensor, layers: Sequence[int], q_positions: Tensor, *,
                        outputs: bool) -> tuple[NativeCache, dict[int, Tensor], dict[int, Tensor]]:
        """One native forward of ``ids`` [1, T] (no grad): (cache, attention inputs at ``q_positions`` per layer,
        o_proj outputs at ``q_positions`` per layer when ``outputs``)."""
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError(f"ids must be [1, T], got {tuple(ids.shape)}")
        hid: dict[int, Tensor] = {}
        outs: dict[int, Tensor] = {}

        def pre(i: int) -> Callable[..., None]:
            def hook(_m: nn.Module, args: tuple, kwargs: dict) -> None:
                h = _attn_input(args, kwargs)
                hid[i] = h[:, q_positions.to(h.device)].detach()
            return hook

        def post(i: int) -> Callable[..., None]:
            def hook(_m: nn.Module, _args: tuple, out: Any) -> None:
                o = out[0] if isinstance(out, tuple) else out
                outs[i] = o[:, q_positions.to(o.device)].detach()
            return hook

        handles = []
        for i in set(layers):
            attn = self._layers()[i].self_attn
            handles.append(attn.register_forward_pre_hook(pre(i), with_kwargs=True))
            if outputs:
                handles.append(attn.register_forward_hook(post(i)))
        cache = self.new_cache(1)
        with _hooks(handles), torch.no_grad():
            self.forward(ids, cache, position_ids=torch.arange(ids.shape[1])[None])
        return cache, hid, outs

    def attention_probe(self, ids: Tensor, layers: Sequence[int], q_positions: Tensor) -> AttnProbe:
        """Native attention at ``q_positions`` (old ``attn_calib._native_attention_capture``): ``q`` [H, Q, hd] in the
        model dtype (the model's own query, incl. the ministral3 scale), ``k`` / ``v`` [n_kv, T, hd] the native
        cache, ``o`` [Q, d_model] the o_proj output, ``w_o`` [d_model, H*hd] float32; all on the CPU."""
        layers = tuple(int(i) for i in layers)
        qpos = torch.as_tensor(q_positions).long()
        cache, hid, outs = self._capture_inputs(ids, layers, qpos, outputs=True)
        kv = self._kv(cache)
        q, k, v, o, w_o = [], [], [], [], []
        with torch.no_grad():
            for i in layers:
                q.append(self.queries(i, hid[i], qpos, dtype=self.dtype)[0].cpu().clone())
                k.append(kv[i][0][0].cpu().clone())
                v.append(kv[i][1][0].cpu().clone())
                o.append(outs[i][0].cpu().clone())
                w_o.append(self._layers()[i].self_attn.o_proj.weight.detach().float().cpu())
        return AttnProbe(layers=layers, q_positions=qpos, q=q, k=k, v=v, o=o, w_o=w_o, scaling=self._scaling())

    def _scaling(self) -> float:
        return float(getattr(self._layers()[0].self_attn, "scaling", self.head_dim ** -0.5))

    def attention_mass(self, ids: Tensor, *, query_every: int, min_gap: int, sinks: int, stride: int,
                       query_block: int) -> Tensor:
        """Old ``rwridge.retrieval_attention_mass`` for one doc: float32 queries (RoPE re-applied in float32) at
        q = min_gap, min_gap + query_every, ...; causal softmax over keys <= q in query blocks; mass of keys
        t <= q - min_gap summed over each KV group's query heads; sinks zeroed; summed per stride window. CPU float32
        [L, n_kv, ceil(T / stride)]."""
        if min(stride, min_gap, query_every, query_block) < 1 or sinks < 0:
            raise ValueError("stride, min_gap, query_every and query_block must be positive, sinks >= 0")
        n_layers, group = self.cache.n_layers, self.n_heads // self.n_kv
        length = int(ids.shape[1])
        n_samples = -(-length // stride)
        qpos_list = list(range(min_gap, length, query_every))
        mass = torch.zeros((n_layers, self.n_kv, n_samples * stride), dtype=torch.float32)
        if not qpos_list:   # doc too short for any long-range query: all zero
            return mass.view(n_layers, self.n_kv, n_samples, stride).sum(-1)
        layers = tuple(range(n_layers))
        cache, hid, _ = self._capture_inputs(ids, layers, torch.tensor(qpos_list), outputs=False)
        scaling = self._scaling()
        with torch.no_grad():
            for li, (key, _value) in enumerate(self._kv(cache)):
                keys = key[0].float()                                            # [n_kv, T, d] RoPE'd
                dev = keys.device
                qpos = torch.as_tensor(qpos_list, device=dev, dtype=torch.long)
                query = self.queries(li, hid.pop(li).to(dev), qpos, dtype=torch.float32)[0]   # [H, nQ, d]
                arange = torch.arange(length, device=dev)
                layer_mass = torch.zeros((self.n_kv, length), dtype=torch.float32, device=dev)
                for start in range(0, len(qpos_list), query_block):
                    qb = qpos[start:start + query_block]
                    span = int(qb[-1].item()) + 1
                    keys_span = arange[:span]
                    causal = keys_span[None, :] > qb[:, None]
                    eligible = keys_span[None, :] <= (qb[:, None] - min_gap)
                    for head in range(self.n_kv):
                        qh = query[head * group:(head + 1) * group, start:start + query_block]
                        scores = torch.matmul(qh, keys[head, :span].transpose(0, 1)) * scaling
                        scores.masked_fill_(causal[None], float("-inf"))
                        probs = torch.softmax(scores, dim=-1)
                        probs.masked_fill_(~eligible[None], 0.0)
                        layer_mass[head, :span] += probs.sum(dim=(0, 1))
                mass[li, :, :length] = layer_mass.cpu()
        mass[:, :, :sinks] = 0.0
        return mass.view(n_layers, self.n_kv, n_samples, stride).sum(-1)

    def per_layer_capture(self, layers: Sequence[int], *, attn_out: bool, attn_probs: bool,
                          hidden: bool) -> AbstractContextManager[PerLayerTrace]:
        """Hooks recording, for every forward inside the block (the last forward wins per layer), the o_proj output,
        the eager attention probabilities and the decoder-layer output of ``layers`` (old ``distill.PerLayerCapture``;
        tensors keep their autograd graph). ``attn_probs`` switches the WHOLE model to eager attention inside the
        block, as the old code did (sdpa returns no probabilities)."""
        return self._per_layer_capture(tuple(layers), attn_out, attn_probs, hidden)

    @contextmanager
    def _per_layer_capture(self, layers: tuple[int, ...], attn_out: bool, attn_probs: bool,
                           hidden: bool) -> Iterator[PerLayerTrace]:
        trace = PerLayerTrace()

        def attn_hook(i: int) -> Callable[..., None]:
            def hook(_m: nn.Module, _args: tuple, out: Any) -> None:
                o, w = (out[0], out[1]) if isinstance(out, tuple) else (out, None)
                if attn_out:
                    trace.attn_out[i] = o
                if attn_probs and w is not None:
                    trace.attn_probs[i] = w
            return hook

        handles = []
        for i in layers:
            layer = self._layers()[i]
            if attn_out or attn_probs:
                handles.append(layer.self_attn.register_forward_hook(attn_hook(i)))
            if hidden:
                handles.append(layer.register_forward_hook(self._keep_output(trace.hidden, i)))
        impl = _attn_impl(self.model, "eager") if attn_probs else nullcontext()
        with _hooks(handles), impl:
            yield trace


# ------------------------------------------------------------------------------------------------- decode state
def _live_block_mask(lengths: Tensor, blocks: Tensor, cols: int) -> Any:
    """The decode step's flex mask over ``cols`` columns: slot b lists its first ``blocks[b]`` key blocks (the caller
    keeps ``blocks = lengths // CACHE_ALIGN + 1``) and attends to columns ``<= lengths[b]``. Built once per state on
    the fixed ``lengths`` / ``blocks`` buffers, which ``step`` updates in place (``.to`` covers multi-device models,
    whose hooks move the mask to each layer's device)."""
    from torch.nn.attention.flex_attention import BlockMask

    n = cols // CACHE_ALIGN
    order = torch.arange(n, dtype=torch.int32, device=lengths.device).expand(lengths.shape[0], 1, 1, n).contiguous()

    def live(b: Tensor, h: Tensor, q: Tensor, kv: Tensor) -> Tensor:
        return kv <= lengths.to(kv.device)[b]

    return BlockMask.from_kv_blocks(blocks, order, BLOCK_SIZE=CACHE_ALIGN, mask_mod=live, seq_lengths=(1, cols))


class GqaDecodeState:
    """Static decode storage of a GqaAdapter (the ``DecodeState`` protocol): per layer a ``[n_slots, n_kv, C,
    head_dim]`` key and value buffer on that layer's device, ``C`` = ``capacity + 1`` rounded up to CACHE_ALIGN (the
    last column is a scratch sink that inactive slots write into). Slot s holds positions ``[0, lengths[s])`` in
    columns ``[0, lengths[s])``. ``step`` runs the model on one token per slot; each slot attends to columns
    ``<= lengths[s]`` (its prefix and the token just written) through a fixed-shape flex ``BlockMask`` that lists only
    its live blocks. Every input lives in a fixed buffer and nothing syncs with the host, so the call is CUDA-graph
    capturable on one device (``graphable``). The caller keeps ``length + new tokens <= capacity`` per slot (writes
    past it land in the scratch column and are garbage)."""

    def __init__(self, adapter: GqaAdapter, n_slots: int, capacity: int) -> None:
        if n_slots < 1 or capacity < 1:
            raise ValueError("n_slots and capacity must be >= 1")
        _register_gqa()
        _, slot_cls = _cache_layer_classes()
        self.adapter, self.model = adapter, adapter.model
        cols = -(-(capacity + 1) // CACHE_ALIGN) * CACHE_ALIGN
        self.n_slots, self.capacity, self._scratch = int(n_slots), cols - 1, cols - 1
        dev = adapter.input_device
        self._dev = dev
        shape = (n_slots, adapter.n_kv, cols, adapter.head_dim)
        self._layers = [slot_cls(torch.zeros(shape, dtype=adapter.dtype, device=d),
                                 torch.zeros(shape, dtype=adapter.dtype, device=d)) for d in adapter.layer_devices]
        self._cache = _cache_of(self._layers)
        self._len = torch.zeros(n_slots, dtype=torch.long, device=dev)
        self._causal = torch.ones(1, 1, 1, 1, dtype=torch.bool, device=dev)   # extend's shape marker (_slot_attention)
        self._starts: dict[int, int] = {}   # slot -> length, known on the host since its last insert / evict / extend
        self._ids = torch.zeros(n_slots, 1, dtype=torch.long, device=dev)
        self._pos = torch.zeros(n_slots, 1, dtype=torch.long, device=dev)
        self._blocks = torch.ones(n_slots, 1, 1, dtype=torch.int32, device=dev)
        self._block_mask = _live_block_mask(self._len, self._blocks, cols)
        self._step_idx = {d: (torch.arange(n_slots, device=d)[:, None], torch.zeros(n_slots, 1, dtype=torch.long,
                                                                                   device=d))
                          for d in set(adapter.layer_devices)}
        devices = set(adapter.layer_devices)
        self.graphable = (len(devices) == 1 and next(iter(devices)).type == "cuda" and adapter.family.graphs
                          and bool(getattr(self.model, "_can_compile_fullgraph", False)))
        self._step_forward: Callable[..., Any] | None = None

    def compile_step(self, forward: Callable[..., Any]) -> None:
        """Protocol contract: ``step`` calls ``forward`` (a compiled ``model.forward``) instead of the module, with the
        K/V buffers and every step input buffer marked as static addresses so CUDA graphs capture them."""
        if not self.graphable:
            raise NotImplementedError("this decode state is not CUDA-graph capturable (multi-device, CPU or MoE)")
        static = [t for layer in self._layers for t in (layer.keys, layer.values)]
        static += [self._ids, self._pos, self._len, *(t for t in self._block_mask.as_tuple() if isinstance(t, Tensor)),
                   *(t for pair in self._step_idx.values() for t in pair)]
        for t in static:
            torch._dynamo.mark_static_address(t)
        self._step_forward = forward

    def lengths(self) -> Tensor:
        return self._len.clone()

    def _check_slot(self, slot: int) -> None:
        if not 0 <= slot < self.n_slots:
            raise IndexError(f"slot {slot} not in [0, {self.n_slots})")

    def insert(self, slot: int, prefix: NativeCache, length: int, *, row: int = 0) -> None:
        self._check_slot(slot)
        if not 0 <= length <= self.capacity:
            raise ValueError(f"prefix of {length} tokens does not fit capacity {self.capacity}")
        if is_shifted(prefix):
            raise ValueError("decode-state prefixes must hold positions 0..length-1 in columns 0..length-1; this cache "
                             "is left-padded or was built at other positions (DECISIONS #24 B2)")
        src = self.adapter._kv(prefix)
        with torch.no_grad():
            for layer, (k, v) in zip(self._layers, src, strict=True):
                if k.shape[2] < length or k.shape[1] != layer.keys.shape[1] or k.shape[3] != layer.keys.shape[3]:
                    raise ValueError(f"prefix layer {tuple(k.shape)} cannot fill {length} positions of "
                                     f"{tuple(layer.keys.shape)}")
                layer.keys[slot, :, :length].copy_(k[row, :, :length])
                layer.values[slot, :, :length].copy_(v[row, :, :length])
            self._len[slot].fill_(length)   # a view fill: no host sync
        self._starts[slot] = length

    def _run(self, ids: Tensor, pos: Tensor, mask: Any, forward: Callable[..., Any] | None = None) -> Tensor:
        with torch.no_grad(), _attn_impl(self.model, GQA_IMPL):
            out = (forward or self.model)(input_ids=ids, past_key_values=self._cache, position_ids=pos,
                                          attention_mask=mask, use_cache=True, logits_to_keep=1)
        return out.logits[:, -1].float()

    def extend(self, slot: int, ids: Tensor) -> Tensor:
        """Protocol contract: :meth:`fill` of one row on top of the slot's current length (known on the host after an
        ``insert`` / ``evict`` / ``fill`` of the slot, so nothing syncs between the engine's asynchronous steps)."""
        start = self._starts.get(slot)
        return self.fill([slot], [ids], int(self._len[slot]) if start is None else start)[0]

    def fill(self, slots: Sequence[int], prompts: Sequence[Tensor], start: int = 0) -> Tensor:
        """Write each prompt [n_b] into its slot at columns ``start..start + n_b - 1`` in ONE right-padded forward and
        return each prompt's next-token logits [k, V] fp32. Every slot holds the same first ``start`` columns (0: a
        fresh prompt; else one document prefix ``insert``-ed into each). Token q of row b sits at position and column
        ``start + q`` of slot ``slots[b]`` (pad tokens write the scratch column) and attends lower-right causally to
        the prefix and its own earlier tokens: one row reads its slot's columns, several rows read the prefix of the
        first slot plus the batch's new keys (``SlotLayer.shared``), so a right pad is never seen by a real token.
        A forward costs about the same host launch time for one short prompt as for many (the engine batches
        refills)."""
        for s in slots:
            self._check_slot(s)
        lens = [int(p.numel()) for p in prompts]
        k, width, dev = len(slots), max(lens), self._dev
        if start + width > self.capacity:
            raise ValueError(f"slots {list(slots)}: {start} + {width} tokens exceed capacity {self.capacity}")
        ids = torch.nn.utils.rnn.pad_sequence([on_device(p.reshape(-1), dev) for p in prompts],
                                              batch_first=True)
        n = on_device(torch.tensor(lens), dev)
        q = torch.arange(width, device=dev)[None]
        cols = torch.where(q < n[:, None], start + q, self._scratch)
        idx = on_device(torch.tensor(list(slots)), dev)
        s0 = slots[0]
        for layer in self._layers:
            d = layer.device
            if k == 1:
                layer.rows, layer.b_idx = slice(s0, s0 + 1), torch.zeros(1, width, dtype=torch.long, device=d)
            else:
                layer.rows, layer.b_idx = slice(None), idx[:, None].expand(k, width).to(d)
                layer.shared = (layer.keys[s0:s0 + 1, :, :start], layer.values[s0:s0 + 1, :, :start])
            layer.cols = cols.to(d)
        try:
            with torch.no_grad(), _attn_impl(self.model, GQA_IMPL):
                h = self.model.get_decoder()(input_ids=ids, position_ids=(start + q).expand(k, width),
                                             past_key_values=self._cache, use_cache=True,
                                             attention_mask=self._causal.expand(k, 1, width, start + width)
                                             ).last_hidden_state
                last = h[torch.arange(k, device=h.device), (n - 1).to(h.device)]
                logits = self.model.get_output_embeddings()(last).float()
        finally:
            for layer in self._layers:
                layer.shared = None
        self._len[idx] = n + start
        self._starts.update((s, start + m) for s, m in zip(slots, lens, strict=True))
        return logits

    def step(self, ids: Tensor, active: Tensor) -> Tensor:
        active = active.to(self._dev, torch.bool).reshape(self.n_slots)
        write = torch.where(active & (self._len < self._scratch), self._len, torch.full_like(self._len, self._scratch))
        for _b, cols in self._step_idx.values():
            cols.copy_(write[:, None])
        self._ids.copy_(ids.reshape(self.n_slots, 1))
        self._pos.copy_(self._len[:, None])
        self._blocks.copy_((self._len // CACHE_ALIGN + 1)[:, None, None])
        for layer in self._layers:
            b, cols = self._step_idx[layer.device]
            layer.rows, layer.b_idx, layer.cols = slice(None), b, cols
        logits = self._run(self._ids, self._pos, self._block_mask, self._step_forward)
        self._len.add_(active.long())
        self._starts.clear()   # the active slots grew on the device
        return logits

    def evict(self, slot: int) -> None:
        self._check_slot(slot)
        self._len[slot].fill_(0)
        self._starts[slot] = 0
