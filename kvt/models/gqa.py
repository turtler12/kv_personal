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

Decoding (``new_decode_state``): :class:`kvt.models.gqa_decode.GqaDecodeState`, a paged KV pool per layer (slots list
their pages; document prefixes are shared by reference) with a split-KV Triton decode kernel over each slot's live
tokens (:mod:`kvt.models.paged`); its steps are CUDA-graph capturable on one device, MoE families decode eagerly
(``GqaFamily.graphs``).

Tensor parallelism (``docs/TP.md``): ``load_text_model`` on ``kvt.dist.shard.tp_placement()`` loads only this rank's
heads on ``tp.device()`` (:func:`kvt.dist.shard.shard_gqa_model`; streamed checkpoints are cut tensor by tensor into a
sharded meta model, plain ones load on the CPU, are cut, then moved). The adapter of a sharded model is LOCAL: ``n_heads``
/ ``n_kv`` and the CacheSpec slot widths count this rank's heads, so the RoPE codec, ``to_slots`` / ``from_slots`` and
the captures all work on local heads (gathering them is the caller's job). At world 1 the load is today's.

Capabilities: ATTENTION_OUTPUT (``attention_probe``, the HeteroFold teacher of the old ``attn_calib``),
ATTENTION_SCORES (``attention_mass``, the old ``rwridge.retrieval_attention_mass``) and ATTENTION_PROBS
(``per_layer_capture``, the old ``distill.PerLayerCapture``). Queries for the first two are recomputed from the
attention input exactly as the model computes them (``q_proj`` -> ``q_norm`` if any -> RoPE -> ministral3 query
scale), in the model dtype for the probe (old attn_calib) and in float32 for the mass (old rwridge).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import torch
from torch import Tensor, nn

from kvt.dist.shard import shard_of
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
    from kvt.models.gqa_decode import GqaDecodeState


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
PROBS_IMPL = "kvt_probs"      # per_layer_capture(attn_probs): eager probabilities on traced layers, CAUSAL_IMPL else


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


def _load_streamed(spec: ModelSpec, text: PretrainedConfig, dmap: dict[str, str], dtype: torch.dtype, *,
                   shard: bool = False) -> nn.Module:
    """Meta-device text model, then every checkpoint tensor streamed to its device (remap, skip, FP8 dequant), the
    rotary buffers computed on the embedding device, tied head re-tied, accelerate hooks when multi-device (old
    ``mistral3.load_ministral3`` / ``load_weights`` / ``_finish``). ``shard``: the meta model is head-sharded over the
    ``tp`` group first and each tensor is cut to this rank's slice as it arrives."""
    from transformers import AutoModelForCausalLM

    from kvt.dist.shard import shard_gqa_model
    from kvt.models.fp8_dequant import CheckpointIndex, checkpoint_dir, stream_state_dict
    from kvt.models.placement import module_device

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(text, dtype=dtype, attn_implementation=ATTN_IMPL)
    plan = shard_gqa_model(model) if shard else None
    tied = bool(getattr(text, "tie_word_embeddings", False))
    expected = {n for n, _ in model.named_parameters()}
    if tied:
        expected.discard("lm_head.weight")
    index = CheckpointIndex.of(checkpoint_dir(spec.hf_id, spec.revision, cache_dir=_weights_cache(spec)))
    loaded: set[str] = set()
    for name, t in stream_state_dict(index, dict(spec.weight_key_remap), tuple(spec.skip_modules),
                                     device_of=lambda n: module_device(dmap, n), dtype=dtype,
                                     cut_of=None if plan is None else plan.cuts.get):   # read as this rank's slice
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


def _load_sharded(spec: ModelSpec, text: PretrainedConfig, dmap: dict[str, str], dtype: torch.dtype, *,
                  streamed: bool) -> nn.Module:
    """This rank's head shard (module doc): streamed checkpoints cut tensor by tensor, plain ones loaded on the CPU
    through ``from_pretrained`` (its key conversions included), cut, then moved to the rank's device."""
    from kvt.dist.shard import shard_gqa_model

    if streamed:
        return _load_streamed(spec, text, dmap, dtype, shard=True)
    model = _load_pretrained(spec, {"": "cpu"}, dtype)
    shard_gqa_model(model)
    return model.to(next(iter(dmap.values())))


def load_text_model(spec: ModelSpec, placement: Placement, *, dtype: torch.dtype = torch.bfloat16
                    ) -> tuple[nn.Module, dict[str, str]]:
    """The frozen text causal LM of ``spec`` over ``placement`` (eval mode, no parameter grads) and its device map.
    Checkpoints whose keys or dtypes differ from the text model (a ``weight_key_remap``, ``fp8_dequant`` weights, a
    multimodal config) are streamed; plain ones load through ``from_pretrained``. ``kvt.dist.shard.tp_placement()``
    loads this rank's head shard on ``tp.device()`` (module doc; at world 1 the whole model there)."""
    from kvt.dist import tp
    from kvt.dist.shard import is_tp_placement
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
    sharded = is_tp_placement(placement)
    if sharded:
        placement = Placement(devices=(str(tp.device()),))
    dmap = device_map(spec, placement, cfg)
    if getattr(text, "tie_word_embeddings", False) and dmap.get("lm_head") != dmap.get("model.embed_tokens"):
        raise ValueError(f"{spec.name}: a tied lm_head must sit on the embedding device ({dmap})")
    streamed = bool(spec.weights == "fp8_dequant" or spec.weight_key_remap or composite)
    if sharded and tp.world > 1:
        model = _load_sharded(spec, text, dmap, dtype, streamed=streamed)
    elif streamed:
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
def _cache_layer_classes() -> type:
    """The frozen prefix layer class (and the packed one), built lazily (transformers imported on first use)."""
    if _CLASSES:
        return _CLASSES["frozen"]
    from transformers.cache_utils import DynamicLayer

    class FrozenPrefixLayer(DynamicLayer):
        """A FIXED prefix (old ``distill._PrefixLayer``): ``update`` returns ``cat(prefix, new)`` exactly as
        DynamicLayer does but stores nothing, so a forward leaves the cache unchanged (activation recompute in
        backward sees identical keys) and the prefix is never copied into the cache."""

        def update(self, key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
            return torch.cat([self.keys, key_states], dim=-2), torch.cat([self.values, value_states], dim=-2)

    class PackedPrefixLayer(FrozenPrefixLayer):
        """The fixed prefixes of several packed examples (``keys`` / ``values`` = their columns one after another,
        ``prefix`` = their lengths): ``update`` splits the new keys / values by ``cont`` (each example's query count)
        and returns ``[prefix_1, new_1, prefix_2, new_2, ...]``, the key layout of :meth:`GqaAdapter.pack`. Stores
        nothing."""

        def __init__(self, keys: Tensor, values: Tensor, prefix: Sequence[int], cont: Sequence[int]) -> None:
            super().__init__()
            self.lazy_initialization(keys, values)
            self.keys, self.values, self.prefix, self.cont = keys, values, list(prefix), list(cont)

        def update(self, key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
            def interleave(old: Tensor, new: Tensor) -> Tensor:
                pieces = zip(old.split(self.prefix, dim=-2), new.split(self.cont, dim=-2), strict=True)
                return torch.cat([t for pair in pieces for t in pair], dim=-2)

            return interleave(self.keys, key_states), interleave(self.values, value_states)

    _CLASSES.update(frozen=FrozenPrefixLayer, packed=PackedPrefixLayer)
    return FrozenPrefixLayer


_CLASSES: dict[str, type] = {}


def _cache_of(layers: list[Any]) -> NativeCache:
    from transformers.cache_utils import Cache

    return Cache(layers=layers)


# ------------------------------------------------------------------------------------------------- attention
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


@dataclass(frozen=True)
class _Packing:
    """Segments of a packed feed (:meth:`GqaAdapter.pack`): per example its query and key counts, and their offsets
    (``cu_*`` int32 on the device, for flash varlen)."""

    q_lens: tuple[int, ...]
    k_lens: tuple[int, ...]
    cu_q: Tensor
    cu_k: Tensor


_PACKING: list[_Packing] = []


def _packed_attention(module: nn.Module, query: Tensor, key: Tensor, value: Tensor, pk: _Packing,
                      scaling: float | None) -> tuple[Tensor, None]:
    """Each packed segment's queries attend lower-right causally to that segment's keys only (exactly the example run
    alone): flash varlen with grouped KV heads on CUDA (its causal mask is aligned to each segment's last key), else
    one :func:`_causal_attention` per segment. Returns [1, Q, Hq, D]."""
    from torch.backends.cuda import SDPAParams, can_use_flash_attention

    from kvt.models.kernels import decide

    if query.shape[0] != 1 or query.shape[2] != sum(pk.q_lens) or key.shape[2] != sum(pk.k_lens):
        raise ValueError(f"packed attention: query {tuple(query.shape)} / key {tuple(key.shape)} do not match the "
                         f"packing ({sum(pk.q_lens)} queries, {sum(pk.k_lens)} keys)")
    if (query.is_cuda and can_use_flash_attention(SDPAParams(query, key, value, None, 0.0, False, True))
            and decide("flash varlen", query.device, _check_varlen)):
        return _flash_varlen(query, key, value, pk, scaling), None
    outs, a, b = [], 0, 0
    for nq, nk in zip(pk.q_lens, pk.k_lens, strict=True):
        outs.append(_causal_attention(module, query[:, :, a:a + nq], key[:, :, b:b + nk], value[:, :, b:b + nk], None,
                                      scaling=scaling, packed=False)[0])
        a, b = a + nq, b + nk
    return torch.cat(outs, dim=1), None


def _flash_varlen(query: Tensor, key: Tensor, value: Tensor, pk: _Packing, scaling: float | None) -> Tensor:
    """Flash varlen over the packed segments: query [1, Hq, Q, D], key / value [1, Hkv, K, D] -> [1, Q, Hq, D]."""
    dev = query.device
    return torch.ops.aten._flash_attention_forward(
        query[0].transpose(0, 1), key[0].transpose(0, 1).contiguous(), value[0].transpose(0, 1).contiguous(),
        pk.cu_q.to(dev), pk.cu_k.to(dev), max(pk.q_lens), max(pk.k_lens), 0.0, True, False, scale=scaling)[0][None]


def _check_varlen(dev: torch.device) -> str | None:
    """``kvt.models.kernels`` check: flash varlen on two GQA segments (5 queries on 12 keys, 9 on 9) forward and
    backward vs each segment's lower-right causal attention in fp32."""
    from torch.nn.attention.bias import causal_lower_right

    from kvt.models.kernels import close

    gen = torch.Generator().manual_seed(0)
    q_lens, k_lens = (5, 9), (12, 9)
    pk = _Packing(q_lens, k_lens, torch.tensor([0, 5, 14], dtype=torch.int32, device=dev),
                  torch.tensor([0, 12, 21], dtype=torch.int32, device=dev))
    q, k, v = (torch.randn(1, h, n, 128, generator=gen).to(dev, torch.bfloat16).requires_grad_()
               for h, n in ((8, sum(q_lens)), (2, sum(k_lens)), (2, sum(k_lens))))
    with torch.inference_mode(False), torch.enable_grad():
        out = _flash_varlen(q, k, v, pk, None)
        out.float().square().sum().backward()
    refs, a, b = [], 0, 0
    for nq, nk in zip(q_lens, k_lens, strict=True):
        qs, ks, vs = (x.detach()[:, :, i:i + n].float() for x, i, n in ((q, a, nq), (k, b, nk), (v, b, nk)))
        refs.append(torch.nn.functional.scaled_dot_product_attention(
            qs, ks, vs, attn_mask=causal_lower_right(nq, nk), enable_gqa=True).transpose(1, 2))
        a, b = a + nq, b + nk
    bad = close(out.detach(), torch.cat(refs, dim=1), 2e-2)
    if bad is None and not all(bool(torch.isfinite(x.grad).all()) for x in (q, k, v)):
        bad = "non-finite gradient"
    return bad


def _causal_attention(module: nn.Module, query: Tensor, key: Tensor, value: Tensor, attention_mask: Tensor | None,
                      dropout: float = 0.0, scaling: float | None = None, **kw: Any) -> tuple[Tensor, None]:
    """``CAUSAL_IMPL``: sdpa, except that Q > 1 queries on a cache of more keys with no mask (``_causal_mask``) run
    SDPA with a lower-right ``CausalBias``: every query sees all earlier keys, as the boolean mask said, but no mask is
    built, so CUDA dispatches to flash attention with grouped KV heads (or, off flash, to the masked-free efficient
    kernel on repeated heads). Returns [B, Q, Hq, D] like ``sdpa_attention_forward``."""
    from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward

    if _PACKING and kw.pop("packed", True):
        if attention_mask is not None or dropout:
            raise ValueError("a packed feed takes no attention mask and no dropout")
        return _packed_attention(module, query, key, value, _PACKING[-1], scaling)
    kw.pop("packed", None)
    q, kv = query.shape[2], key.shape[2]
    causal = kw.get("is_causal", getattr(module, "is_causal", True))
    groups = query.shape[1] // key.shape[1]
    if q == 1 and groups > 1 and not dropout and attention_mask is not None and attention_mask.shape[1] == attention_mask.shape[2] == 1:
        # one-token decode feed (e.g. the hybrid decode state's masked steps): the query heads of one KV head become
        # that head's query rows (head h = kv * groups + g, as repeat_kv orders them), so the keys are never repeated
        # (repeat_kv copied [B, Hq, W, D] twice per layer and step); the same keys and mask per query: exact.
        b, hq, _, d = query.shape
        hk = key.shape[1]
        mask = attention_mask[..., :key.shape[2]].expand(b, 1, groups, key.shape[2])
        out = torch.nn.functional.scaled_dot_product_attention(query.reshape(b, hk, groups, d), key, value,
                                                               attn_mask=mask, scale=scaling)
        return out.reshape(b, hq, 1, d).transpose(1, 2).contiguous(), None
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


_PROBS_LAYERS: list[frozenset[int]] = []   # the traced layers of the active per_layer_capture(attn_probs) (a stack)


def _eager_probs(module: nn.Module, query: Tensor, key: Tensor, value: Tensor, attention_mask: Tensor | None,
                 scaling: float) -> tuple[Tensor, Tensor]:
    """HF ``eager_attention_forward`` (repeated KV heads, fp32 softmax cast back to the query dtype, ``probs @ v``)
    with the mask ``CAUSAL_IMPL`` leaves out built here: ``attention_mask`` None = lower-right causal (every query
    sees the keys up to its own position, a cache of K - Q earlier keys included); a boolean sdpa mask (True =
    attend) or an additive float mask otherwise. Masked scores are the dtype's minimum (as HF's eager mask), so their
    probability is exactly 0. Returns ([B, Q, Hq, D], probs [B, Hq, Q, K])."""
    from transformers.integrations.sdpa_attention import repeat_kv

    groups = query.shape[1] // key.shape[1]
    key, value = repeat_kv(key, groups), repeat_kv(value, groups)
    q, k = query.shape[2], key.shape[2]
    scores = torch.matmul(query, key.transpose(2, 3)).mul_(scaling)    # matmul saves its inputs: in place is safe
    neg = torch.finfo(scores.dtype).min
    if attention_mask is None:
        cols = torch.arange(k, device=scores.device)
        rows = torch.arange(k - q, k, device=scores.device)
        scores.masked_fill_(cols[None, :] > rows[:, None], neg)
    elif attention_mask.dtype == torch.bool:
        scores.masked_fill_(~attention_mask[..., :k], neg)
    else:
        scores = scores + attention_mask[..., :k]
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    return torch.matmul(probs, value).transpose(1, 2).contiguous(), probs


def _probs_attention(module: nn.Module, query: Tensor, key: Tensor, value: Tensor, attention_mask: Tensor | None,
                     dropout: float = 0.0, scaling: float | None = None, **kw: Any) -> tuple[Tensor, Tensor | None]:
    """``PROBS_IMPL``: the layers of the innermost active capture (``_PROBS_LAYERS``) run :func:`_eager_probs` and
    return their probabilities; every other layer runs ``CAUSAL_IMPL`` (flash where it can). Exact per layer: the
    same keys per query either way (the old capture ran the WHOLE model eager: [Q, K] fp32 scores and saved
    probabilities on every layer)."""
    if _PROBS_LAYERS and getattr(module, "layer_idx", None) in _PROBS_LAYERS[-1]:
        if _PACKING or dropout:
            raise ValueError("attention probabilities are captured one unpacked example at a time, without dropout")
        return _eager_probs(module, query, key, value, attention_mask,
                            module.scaling if scaling is None else scaling)  # type: ignore[arg-type]
    return _causal_attention(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kw)


def _register_gqa() -> None:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if CAUSAL_IMPL not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(CAUSAL_IMPL, _causal_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(CAUSAL_IMPL, _causal_mask)
    if PROBS_IMPL not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(PROBS_IMPL, _probs_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(PROBS_IMPL, _causal_mask)
    if GQA_IMPL not in ALL_ATTENTION_FUNCTIONS:
        from kvt.models.gqa_decode import slot_attention

        ALL_ATTENTION_FUNCTIONS.register(GQA_IMPL, slot_attention)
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


def _local_cache(cache: CacheSpec, n_kv: int) -> CacheSpec:
    """``cache`` with every slot narrowed to ``n_kv`` heads (a tensor-parallel rank's slots)."""
    return replace(cache, slots=tuple(replace(s, width=n_kv * s.head_dim, heads=n_kv) for s in cache.slots))


# ------------------------------------------------------------------------------------------------- adapter
class GqaAdapter(ModelAdapter):
    capabilities: ClassVar[Capability] = (Capability.ATTENTION_OUTPUT | Capability.ATTENTION_SCORES
                                          | Capability.ATTENTION_PROBS)
    engine: ClassVar[Literal["ring", "padded"]] = "ring"
    paged_decode: ClassVar[bool] = True   # new_decode_state takes pool_pages (kvt.engine.padded)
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
        self.tp = shard_of(model)   # the head shard of a tensor-parallel model (None: whole model)
        if self.tp is not None:
            self.n_heads, self.n_kv = self.tp.n_q_local, self.tp.n_kv_local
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
        ``CAUSAL_IMPL`` from here on (exact: the same keys per query, without a materialised mask), with its
        element-wise ops fused on CUDA (:func:`kvt.models.fuse.fuse_elementwise`)."""
        from kvt.models.fuse import fuse_elementwise
        from kvt.models.placement import layer_devices

        cache = cls.cache_spec_for(spec, model.config)
        plan = shard_of(model)
        if plan is not None:   # tensor parallel: this rank's KV heads
            cache = _local_cache(cache, plan.n_kv_local)
        _register_gqa()
        if model.config._attn_implementation == ATTN_IMPL:
            model.config._attn_implementation = CAUSAL_IMPL
        fuse_elementwise(model)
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
        return self._strip(kv, 0, stride, pos)

    def _strip(self, kv: list[tuple[Tensor, Tensor]], start: int, stride: int, pos: Tensor) -> Slots:
        """Slots of cache columns start, start + stride, ... (token positions ``pos``): RoPE stripped in float32,
        rounded once to the cache dtype."""
        out: Slots = {"k": [], "v": []}
        for k, v in kv:
            b, h, _t, d = k.shape
            ks, vs = k[:, :, start::stride], v[:, :, start::stride]
            ks = self.codec.strip(ks.float(), pos.to(k.device)).to(k.dtype)
            n = ks.shape[2]
            out["k"].append(ks.transpose(1, 2).reshape(b, n, h * d))
            out["v"].append(vs.transpose(1, 2).reshape(b, n, h * d))
        return out

    def capture_chunks(self, ids: Tensor, *, stride: int, chunk: int) -> Iterator[Slots]:
        """Base-class contract, streamed: each ``chunk``-token forward on the growing cache yields the slots of its
        own columns (the same forwards and strip as :meth:`capture_slots` with that ``chunk``)."""
        b, total = int(ids.shape[0]), int(ids.shape[1])
        cache = self.new_cache(b)
        for a in range(0, total, chunk):
            e = min(total, a + chunk)
            with torch.no_grad():
                self.forward(ids[:, a:e], cache, position_ids=torch.arange(a, e).expand(b, -1), logits_to_keep=1)
                kv = self._kv(cache)
                box = [self._strip(kv, a, stride, torch.arange(a, e, stride, device=kv[0][0].device))]
            del kv            # never hold the old cache tensors (or the piece) across a yield: the next forward
            yield box.pop()   # replaces them

    def capture_bytes(self) -> tuple[int, int]:
        """Base-class contract: K and V of every layer, and one decoder layer's live activations per token (hidden
        states, attention projections and MLP intermediates: about 3 x intermediate + 6 x hidden values; measured
        82 / 41 KB per token for Qwen3 8B / 1.7B against this estimate's 123 / 61)."""
        cfg = text_config(self.model.config)
        elem = self.dtype.itemsize
        return (elem * 2 * self.n_kv * self.head_dim * self.cache.n_layers,
                elem * (3 * int(cfg.intermediate_size) + 6 * int(cfg.hidden_size)))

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
        frozen_cls = _cache_layer_classes()
        cache = _cache_of([frozen_cls() for _ in pairs]) if frozen else self.new_cache(int(pairs[0][0].shape[0]))
        for layer, (k, v) in zip(cache.layers, pairs, strict=True):
            layer.lazy_initialization(k, v)
            layer.keys, layer.values = k, v
        p = torch.as_tensor(positions).long().cpu()
        if not bool((p == torch.arange(p.shape[-1])).all()):
            mark_shifted(cache)
        return cache

    # ---------------------------------------------------------------------------------------------- packed feeds
    @contextmanager
    def pack(self, q_lens: Sequence[int], k_lens: Sequence[int]) -> Iterator[None]:
        """Forwards inside the block take a PACKED feed of several examples (B = 1): example i's ``q_lens[i]`` query
        tokens follow the earlier examples' (each at its own ``position_ids``), and its keys are its own
        ``k_lens[i]`` columns, laid out ``[keys_1, keys_2, ...]`` (a fresh cache: prefill of each example; a
        :meth:`pack_prefix` cache: each prefix followed by its new tokens). Every query attends lower-right causally
        to its own example's keys only, so each example's outputs are those of its own forward (flash varlen on CUDA,
        one attention call per example elsewhere). No attention mask, recompute or chunked prefill inside."""
        dev = self.input_device

        def offsets(lens: Sequence[int]) -> Tensor:
            return on_device(torch.tensor([0, *torch.tensor(list(lens)).cumsum(0).tolist()], dtype=torch.int32), dev)

        _PACKING.append(_Packing(tuple(q_lens), tuple(k_lens), offsets(q_lens), offsets(k_lens)))
        try:
            yield
        finally:
            _PACKING.pop()

    def pack_prefix(self, cache: NativeCache, prefix: Sequence[int], cont: Sequence[int]) -> NativeCache:
        """A frozen cache over the packed prefixes in ``cache`` (``from_slots`` of their columns one after another,
        lengths ``prefix``) for a :meth:`pack` feed of continuations of lengths ``cont``: each layer returns
        ``[prefix_1, cont_1, prefix_2, cont_2, ...]`` and stores nothing."""
        _cache_layer_classes()
        packed = _CLASSES["packed"]
        out = _cache_of([packed(layer.keys, layer.values, prefix, cont) for layer in cache.layers])
        if is_shifted(cache):
            mark_shifted(out)
        return out

    # ---------------------------------------------------------------------------------------------- decode / misc
    def prepare_decode(self) -> None:
        """Fuse q / k / v once (:func:`kvt.models.gqa_decode.fuse_qkv`, which every decode state also calls), before
        the engine sizes its pool: the fused weights are allocated here, not next to a pool sized without them."""
        from kvt.models.gqa_decode import fuse_qkv

        fuse_qkv(self.model)

    def new_decode_state(self, n_slots: int, capacity: int, *, pool_pages: int | None = None) -> GqaDecodeState:
        """A paged decode state (:mod:`kvt.models.gqa_decode`); ``pool_pages`` = its KV pool in pages (default: every
        slot full)."""
        from kvt.models.gqa_decode import GqaDecodeState

        return GqaDecodeState(self, n_slots, capacity, pool_pages=pool_pages)

    def decoder_layers(self) -> list[nn.Module]:
        return list(self._layers())

    def o_proj_inputs(self, ids: Tensor, cache: NativeCache, layers: Sequence[int]) -> list[Tensor]:
        """Last-position o_proj inputs [B, H*hd] float32 on the CPU (old ``arm.AttentionCapture``); ``cache`` is
        extended by ``ids`` at positions continuing from its length. Head-sharded: every rank's heads gathered (all
        H; collective)."""
        got: dict[int, Tensor] = {}
        plan = self.tp

        def pre(i: int) -> Callable[..., None]:
            def hook(_m: nn.Module, args: tuple) -> None:
                x = args[0][:, -1, :].detach().float()
                got[i] = x.cpu() if plan is None else x
            return hook

        handles = [self._layers()[i].self_attn.o_proj.register_forward_pre_hook(pre(i)) for i in set(layers)]
        past = int(cache.get_seq_length())
        pos = torch.arange(past, past + ids.shape[1])[None].expand(ids.shape[0], -1)
        with _hooks(handles), torch.no_grad():
            self.forward(ids, cache, position_ids=pos)
        if plan is not None:
            from kvt.stats.gather import gather_heads

            return [gather_heads(got[i], plan, -1, kv=False).cpu() for i in layers]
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
        cache, ``o`` [Q, d_model] the o_proj output, ``w_o`` [d_model, H*hd] float32; all on the CPU. Head-sharded:
        the whole model's (every rank's query / KV heads and o_proj columns gathered; collective)."""
        from kvt.stats.gather import gather_heads

        layers = tuple(int(i) for i in layers)
        qpos = torch.as_tensor(q_positions).long()
        cache, hid, outs = self._capture_inputs(ids, layers, qpos, outputs=True)
        kv = self._kv(cache)
        plan = self.tp
        q, k, v, o, w_o = [], [], [], [], []
        with torch.no_grad():
            for i in layers:
                q.append(gather_heads(self.queries(i, hid[i], qpos, dtype=self.dtype)[0], plan, 0,
                                      kv=False).cpu().clone())
                k.append(gather_heads(kv[i][0][0], plan, 0, kv=True).cpu().clone())
                v.append(gather_heads(kv[i][1][0], plan, 0, kv=True).cpu().clone())
                o.append(outs[i][0].cpu().clone())
                w_o.append(gather_heads(self._layers()[i].self_attn.o_proj.weight.detach().float(), plan, -1,
                                        kv=False).cpu())
        return AttnProbe(layers=layers, q_positions=qpos, q=q, k=k, v=v, o=o, w_o=w_o, scaling=self._scaling())

    def _scaling(self) -> float:
        return float(getattr(self._layers()[0].self_attn, "scaling", self.head_dim ** -0.5))

    def attention_mass(self, ids: Tensor, *, query_every: int, min_gap: int, sinks: int, stride: int,
                       query_block: int) -> Tensor:
        """Old ``rwridge.retrieval_attention_mass`` for one doc: float32 queries (RoPE re-applied in float32) at
        q = min_gap, min_gap + query_every, ...; causal softmax over keys <= q in query blocks; mass of keys
        t <= q - min_gap summed over each KV group's query heads; sinks zeroed; summed per stride window. CPU float32
        [L, n_kv, ceil(T / stride)]. Head-sharded: the whole model's KV heads (gathered; a KV head replicated over
        ranks sums its ranks' query heads; collective)."""
        if min(stride, min_gap, query_every, query_block) < 1 or sinks < 0:
            raise ValueError("stride, min_gap, query_every and query_block must be positive, sinks >= 0")
        n_layers, group = self.cache.n_layers, self.n_heads // self.n_kv
        length = int(ids.shape[1])
        n_samples = -(-length // stride)
        qpos_list = list(range(min_gap, length, query_every))
        mass = torch.zeros((n_layers, self.n_kv, n_samples * stride), dtype=torch.float32)
        plan = self.tp
        if not qpos_list:   # doc too short for any long-range query: all zero
            n_kv = self.n_kv if plan is None else plan.n_kv
            return torch.zeros((n_layers, n_kv, n_samples), dtype=torch.float32)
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
        if plan is not None:
            from kvt.stats.gather import gather_heads

            mass = gather_heads(mass, plan, 1, kv=False)          # [L, world * n_kv_local, T]: rank blocks
            if plan.world > plan.n_kv:                          # a KV head over several ranks: their query heads
                mass = mass.view(n_layers, plan.n_kv, plan.world // plan.n_kv, -1).sum(2)
        mass[:, :, :sinks] = 0.0
        return mass.view(n_layers, mass.shape[1], n_samples, stride).sum(-1)

    def per_layer_capture(self, layers: Sequence[int], *, attn_out: bool, attn_probs: bool,
                          hidden: bool) -> AbstractContextManager[PerLayerTrace]:
        """Hooks recording, for every forward inside the block (the last forward wins per layer), the o_proj output,
        the eager attention probabilities and the decoder-layer output of ``layers`` (old ``distill.PerLayerCapture``;
        tensors keep their autograd graph). ``attn_probs`` runs ``PROBS_IMPL`` inside the block: eager attention
        (probabilities materialised) on ``layers`` only, ``CAUSAL_IMPL`` on every other layer (the old code switched
        the WHOLE model to eager: same values, but [Q, K] fp32 scores saved on every layer). Head-sharded: the o_proj
        output and the layer output are already whole; the probabilities are every rank's query heads gathered
        (differentiable; collective)."""
        return self._per_layer_capture(tuple(layers), attn_out, attn_probs, hidden)

    @contextmanager
    def _per_layer_capture(self, layers: tuple[int, ...], attn_out: bool, attn_probs: bool,
                           hidden: bool) -> Iterator[PerLayerTrace]:
        trace = PerLayerTrace()
        plan = self.tp

        def attn_hook(i: int) -> Callable[..., None]:
            def hook(_m: nn.Module, _args: tuple, out: Any) -> None:
                o, w = (out[0], out[1]) if isinstance(out, tuple) else (out, None)
                if attn_out:
                    trace.attn_out[i] = o
                if attn_probs and w is not None:
                    if plan is not None:      # [B, H_local, Q, K] -> every rank's heads (autograd: own slice back)
                        from kvt.dist import tp

                        w = tp.gather_last(w.transpose(1, -1)).transpose(1, -1)
                    trace.attn_probs[i] = w
            return hook

        handles = []
        for i in layers:
            layer = self._layers()[i]
            if attn_out or attn_probs:
                handles.append(layer.self_attn.register_forward_hook(attn_hook(i)))
            if hidden:
                handles.append(layer.register_forward_hook(self._keep_output(trace.hidden, i)))
        impl = _attn_impl(self.model, PROBS_IMPL) if attn_probs else nullcontext()
        if attn_probs:
            _register_gqa()
            _PROBS_LAYERS.append(frozenset(layers))
        try:
            with _hooks(handles), impl:
                yield trace
        finally:
            if attn_probs:
                _PROBS_LAYERS.pop()
