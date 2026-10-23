"""MlaDsaAdapter: GLM-4.7-Flash (``glm4_moe_lite``: MLA, bf16) and GLM-5.3 (``glm_moe_dsa``: MLA + DeepSeek sparse
attention, FP8 kept as stored). Needs ``transformers >= 5.15`` (asserted at load).

**Cache and slots.** Both models cache the COMPRESSED MLA state per layer in a transformers ``DynamicCache``. Note
the HF naming inversion: the layer's ``keys`` hold the LATENT ``kv_a_layernorm(c_kv)`` [B, 1, T, 512] (no RoPE) and
its ``values`` hold the shared ROPE KEY [B, 1, T, 64] (RoPE applied). GLM-5.3 also keeps an indexer key [B, T, 128]
(RoPE on the first 64 dims) on its ``"full"`` indexer layers (``DynamicIndexedLayer.indexer_keys``; ``"shared"``
layers reuse the previous full layer's top-k and keep none). Slots (``kvt/models/base.py``): ``rope_k`` = values,
``latent`` = keys, ``index`` = indexer keys (``trainable=False``: the indexer only feeds a top-k selection).
``to_slots`` strips RoPE in float32 and rounds to the cache dtype, ``from_slots`` re-applies it in float32 and casts:
the old ``glm5_map.cache_features`` / ``map_cache`` numerics (DECISIONS #24 B1). GLM writes its interleaved RoPE
de-interleaved, which is the half-split rotation of the de-interleaved content, so the ``half`` codec strips /
re-applies it exactly; ``RopeSpec.rope_interleave`` records that the stripped basis is that permutation (R5:
GLM-4.7-Flash per ``config.rope_interleave``, GLM-5.3 always, both slots), and :func:`kvt.models.base.routing`
requires it to match across a pair. Frequencies come from the model's own rotary class (``rope_spec``, R2), and
``load`` ends with the RoPE self-check (:meth:`ModelAdapter.rope_selfcheck`, R3; the result is ``rope_provenance``).

**Positions (B2).** Cache column t holds token position t only for an unpadded cache prefilled from position 0. A
cache that ``forward`` saw left-padded (a 2-D mask with a pad before a real token) or fed at other positions, or that
``from_slots`` built at other positions, is marked with the shared rule of ``kvt.models.base`` (``shifted_feed`` /
``mark_shifted``): ``to_slots`` then needs ``positions`` [B, T] and the decode state refuses it as a prefix.

**Prefill** is the base chunked prefill (``ModelAdapter.prefill``): the eager / SDPA DSA indexer materialises
[B, S, H_idx, T] float32 scores (137 GB at 32k), so GLM prefills ``prefill_chunk`` queries at a time on the growing
cache. Causal attention and the per-query top-k over the keys before each query are exactly what one pass computes,
and the ``DynamicIndexedLayer`` grows its indexer keys with the latent / rope-key cache, so no extra bookkeeping is
needed (the old ``RowCache`` existed only to carry the indexer keys through tf4-era ``(k, v)`` conversions).

**Frozen prefix** (``from_slots(frozen=True)``, stage 2): a DynamicCache whose layers' ``update`` /
``update_indexer`` RETURN ``cat(prefix, new)`` without storing it (old ``glm5_map.frozen_cache``), so a decoder layer
re-run in backward (activation recompute) sees the identical prefix and gradients reach the prefix tensors.

**Decode** (:meth:`MlaDsaAdapter.new_decode_state`): :class:`MlaDecodeState`, static per-layer latent / rope-key /
indexer buffers allocated once per engine pass; each slot holds its tokens at columns = positions (0..len-1) and a
per-row bool mask hides the rest, so a step writes one column per row and attends over a VIEW of the buffers (no
per-step DynamicCache copy, no rebuild when a row ends; replaces the old ``glm5.generate`` left-padded DynamicCache).
One-query steps use absorbed-MLA attention (``kvt/models/mla_absorb.py``); multi-token ``extend`` runs the
transformers attention on the buffer views.

**Model types** (:data:`VARIANTS`, one :class:`MlaVariant` per HF ``model_type``): which layers keep indexer keys,
the ``rope_interleave`` rule and the modules a FP8 checkpoint stores in bf16. A DeepSeek-V3 / V3.2-style model of the
same cache layout is one more entry.

**Loading.** GLM-5.3's FP8 checkpoint stores the indexer's ``weights_proj`` in bf16 but its config's
``modules_to_not_convert`` names it ``indexers_proj`` (not a module of transformers' tree), so it is added explicitly
and checked after load (:func:`check_bf16_modules`); FP8 row chunking is installed (``kvt/models/fp8_grad.py``).
``$KVT_FP8_KERNEL_DIR`` loads the FP8 Triton kernels from a local snapshot (no Hub call per process:
:func:`use_local_fp8_kernels`).
Placement: the byte-balanced map of ``kvt/models/placement.py``.

**Tensor parallelism** (``docs/TP.md``; :mod:`kvt.dist.mla`, :mod:`kvt.dist.moe`): on ``kvt.dist.shard.tp_placement()``
at world > 1 each rank streams only its attention heads (q / kv_b column, o_proj row + all-reduce), its routed experts
(expert parallel, one all-reduce per MoE block with the shared experts) and its dense-MLP columns onto ``tp.device()``;
latent / rope-key projections, the DSA indexer, router, norms, embeddings and ``lm_head`` are replicated, so the cache,
the slots, the indexer's top-k and the logits are identical on every rank and ``to_slots`` / ``from_slots`` / the
decode state need no collective. ``adapter.tp`` is the rank's plan with ONE replicated KV head (``n_kv = 1``): maps,
whole-slot views and stage-2 gradient sums treat the latent like a GQA KV head held by every rank (each rank's slot
gradient covers its query heads; ``GradSync`` sums it). ``o_proj_inputs`` all-gathers the heads; ``attention_mass``
sums the heads over ranks. A world that does not divide the heads (GLM-4.7-Flash's 20 on 8 ranks) loads
``kvt.dist.mla``'s expert-only split (attention whole on every rank, experts / MLP widths split; no gather, no sum),
for inference only (a source; a training load refuses it). FP8 linears / experts of a rank run the Triton kernels
(:func:`triton_fp8`), as the layer split does. At world 1 the load is today's ``from_pretrained`` (on
``tp.device()``).

**Capabilities:** ATTENTION_SCORES only. ``attention_mass`` is NEW code with no reference in the old code base: the
retrieval mass of absorbed queries over the cached latents + rope keys with a DENSE causal softmax (the DSA top-k
selection is ignored), summed over all query heads into one row per layer (``heads = 1``: the latent is shared by
every head).
"""

from __future__ import annotations

import functools
import types
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import torch
from torch import Tensor, nn

from kvt import paths
from kvt.models.base import (
    AdapterKind,
    CacheSpec,
    Capability,
    ForwardOut,
    ModelAdapter,
    NativeCache,
    Placement,
    RopeSpec,
    Slot,
    Slots,
    is_shifted,
    mark_shifted,
    sdpa_first,
    shifted_feed,
)
from kvt.models.rope import RotaryCodec, model_rotary, rope_spec

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from kvt.config.schema import ModelSpec
    from kvt.dist.shard import ShardPlan

MIN_TRANSFORMERS = (5, 15)
"""Oldest transformers with the compressed MLA cache and the GlmMoeDsa / Glm4MoeLite classes (a true constant)."""

@dataclass(frozen=True)
class MlaVariant:
    """What differs between the MLA model types this adapter serves (one entry of :data:`VARIANTS`).

    ``index``: which layers keep DSA indexer keys (the ``index`` slot): ``"none"`` = plain MLA, no indexer;
    ``"indexer_types"`` = the layers whose ``config.indexer_types`` entry is ``"full"`` (``"shared"`` layers reuse the
    previous full layer's top-k); ``"all"`` = every layer has its own indexer (DeepSeek-V3.2 style).
    ``rope_interleave``: the model writes its rope key (and indexer key) from interleaved pairs (True / False), or
    None = read ``config.rope_interleave``. ``bf16_in_ckpt``: module-name suffixes a FP8 checkpoint stores in bf16
    (no ``weight_scale_inv``) that its config does not exclude under transformers' names."""

    index: Literal["none", "indexer_types", "all"]
    rope_interleave: bool | None
    bf16_in_ckpt: tuple[str, ...] = ()


VARIANTS: Mapping[str, MlaVariant] = {
    "glm4_moe_lite": MlaVariant(index="none", rope_interleave=None),
    "glm_moe_dsa": MlaVariant(index="indexer_types", rope_interleave=True, bf16_in_ckpt=("indexer.weights_proj",)),
}
"""HF ``model_type`` -> :class:`MlaVariant`: GLM-4.7-Flash (MLA; ``Glm4MoeLiteAttention`` follows
``config.rope_interleave``) and GLM-5.3 (MLA + DSA; its modeling code always interleaves, in attention and indexer,
and its config class has no such attribute)."""


def variant(hf_config: PretrainedConfig, name: str = "") -> MlaVariant:
    """The :class:`MlaVariant` of a (text) config; ValueError for a model type this adapter does not serve."""
    mt = str(getattr(_text_config(hf_config), "model_type", None))
    if mt not in VARIANTS:
        raise ValueError(f"{name or mt}: MlaDsaAdapter serves {tuple(VARIANTS)}, not {mt!r}")
    return VARIANTS[mt]


def rope_interleave(hf_config: PretrainedConfig) -> bool:
    """Whether the model rotates interleaved rope pairs (de-interleaving before the half-split rotation)."""
    v = variant(hf_config)
    return bool(_text_config(hf_config).rope_interleave) if v.rope_interleave is None else v.rope_interleave


def index_layers(hf_config: PretrainedConfig) -> tuple[int, ...]:
    """Layer ids that keep indexer keys (empty for plain MLA)."""
    cfg = _text_config(hf_config)
    rule = variant(cfg).index
    n = int(cfg.num_hidden_layers)
    if rule == "none":
        return ()
    if rule == "all":
        return tuple(range(n))
    return tuple(i for i, t in enumerate(cfg.indexer_types[:n]) if t == "full")


def require_tf5() -> None:
    """Raise unless transformers >= 5.15 (GlmMoeDsa / Glm4MoeLite with the compressed MLA cache)."""
    import transformers

    parts = tuple(int(p) for p in transformers.__version__.split(".")[:2] if p.isdigit())
    if parts < MIN_TRANSFORMERS:
        raise RuntimeError(f"MlaDsaAdapter needs transformers >= {'.'.join(map(str, MIN_TRANSFORMERS))} "
                           f"(found {transformers.__version__})")


def fix_fp8_config(hf_config: PretrainedConfig, bf16_in_ckpt: Sequence[str]) -> bool:
    """Add ``bf16_in_ckpt`` (:attr:`MlaVariant.bf16_in_ckpt`) to the FP8 ``quantization_config.modules_to_not_convert``
    (in place); returns whether the config is FP8-quantised at all."""
    q = getattr(hf_config, "quantization_config", None)
    if q is None:
        return False
    skip = list((q.get("modules_to_not_convert") if isinstance(q, dict) else q.modules_to_not_convert) or [])
    for name in bf16_in_ckpt:
        if name not in skip:
            skip.append(name)
    if isinstance(q, dict):
        q["modules_to_not_convert"] = skip
    else:
        q.modules_to_not_convert = skip
    return True


def check_bf16_modules(model: nn.Module, bf16_in_ckpt: Sequence[str]) -> None:
    """Raise unless every ``bf16_in_ckpt`` module of a loaded FP8 model kept a > 1-byte weight."""
    suffixes = tuple(bf16_in_ckpt)
    bad = [n for n, m in model.named_modules() if suffixes and n.endswith(suffixes)
           and getattr(getattr(m, "weight", None), "element_size", lambda: 2)() < 2]
    if bad:
        raise RuntimeError(f"{len(bad)} modules stored in bf16 were loaded as FP8 (e.g. {bad[:3]}): "
                           "modules_to_not_convert did not reach the quantizer")


FP8_KERNEL_DIR_ENV = paths.ENV_FP8_KERNEL_DIR
"""Env: a local snapshot of ``kernels-community/finegrained-fp8`` (``.../snapshots/<sha>``) to load the FP8 Triton
kernels from (:func:`use_local_fp8_kernels`) instead of resolving them on the Hub in every process."""
FP8_KERNEL_REPO = "kernels--kernels-community--finegrained-fp8"
"""The kernel's directory in the Hub cache (``lazy_load_kernel('finegrained-fp8')`` fetches it there)."""


def fp8_kernel_dir() -> str | None:
    """``$KVT_FP8_KERNEL_DIR``, else the ONE snapshot of the kernel in the local Hub cache (``$HF_HUB_CACHE``; the
    prefetch of ``docs/GLM_MORNING.md``), else None (several snapshots: ambiguous, the Hub as before)."""
    from pathlib import Path

    path = paths.fp8_kernel_dir_env()
    if path:
        return path
    from huggingface_hub import constants

    snaps = Path(constants.HF_HUB_CACHE) / FP8_KERNEL_REPO / "snapshots"
    found = sorted(d for d in snaps.glob("*") if (d / "build").is_dir()) if snaps.is_dir() else []
    return str(found[0]) if len(found) == 1 else None


def use_local_fp8_kernels() -> str | None:
    """When ``$KVT_FP8_KERNEL_DIR`` is set: register that local ``finegrained-fp8`` kernel snapshot with transformers'
    hub-kernel loader and drop the optional DeepGEMM kernel from its Hub table (FP8 linears / experts then run the
    Triton kernels, the path every layer-split run takes: transformers disables DeepGEMM on a multi-device model,
    and tensor-parallel ranks are flagged alike, :func:`triton_fp8`), so a load makes NO Hub API call. Each rank of a
    tensor-parallel launch would otherwise resolve both kernels on the Hub (several API requests per process: 8 ranks
    hit the account's rate limit, a 429 that fails the load). Returns the directory used (None: unset, the Hub as
    before). Export it for the whole runner (every GLM-5.3 process, TP or not: ``docs/TP.md`` checklist); unset, the
    one snapshot in the local Hub cache is used (:func:`fp8_kernel_dir`)."""
    path = fp8_kernel_dir()
    if not path:
        return None
    from pathlib import Path

    from kernels import get_local_kernel
    from transformers.integrations import hub_kernels

    if not isinstance(hub_kernels._KERNEL_MODULE_MAPPING.get("finegrained-fp8"), types.ModuleType):
        hub_kernels._KERNEL_MODULE_MAPPING["finegrained-fp8"] = get_local_kernel(Path(path), trust_remote_code=True)
    hub_kernels._HUB_KERNEL_MAPPING.pop("deep-gemm", None)
    return path


def triton_fp8(model: nn.Module) -> int:
    """Route every FP8 linear / experts module of ``model`` through the Triton (grouped_mm) kernels, never DeepGEMM:
    the kernels transformers itself forces on a model spread over several devices in one process (the layer split:
    ``_disable_deepgemm_on_multi_device``), so a tensor-parallel rank (one device) computes with the same FP8 GEMMs
    as the layer-split run of the same model on any GPU (DeepGEMM would otherwise take over on Hopper / Blackwell
    wherever its JIT toolchain is found). Returns the number of modules flagged."""
    n = 0
    for m in model.modules():
        if hasattr(m, "_deepgemm_disabled"):
            m._deepgemm_disabled = True
            n += 1
    return n


def _heads_split(plan: ShardPlan | None) -> bool:
    """Whether this rank holds a part of the attention heads (False: unsharded, or ``kvt.dist.mla``'s expert-only
    mode, where every rank runs every head)."""
    return plan is not None and plan.n_q_local < plan.n_q


def _text_config(hf_config: PretrainedConfig) -> PretrainedConfig:
    return hf_config.get_text_config() if hasattr(hf_config, "get_text_config") else hf_config


def _out_tensor(output: Any) -> Tensor:
    return output[0] if isinstance(output, tuple) else output


# ------------------------------------------------------------------------------------------------- adapter
class MlaDsaAdapter(ModelAdapter):
    """GLM-4.7-Flash / GLM-5.3 (module docstring). Engine ``padded`` (eager decode on :class:`MlaDecodeState`)."""

    capabilities: ClassVar[Capability] = Capability.ATTENTION_SCORES
    engine: ClassVar[Literal["ring", "padded"]] = "padded"
    kind: ClassVar[AdapterKind] = "mla_dsa"
    tp: ShardPlan | None = None
    """Tensor parallel (``kvt.dist.mla``): this rank's shard, ONE replicated KV head (slots are the whole model's)."""
    ROUTES: ClassVar[Mapping[str, tuple[str, ...]]] = {
        "rope_k": ("rope_k",), "latent": ("latent",), "index": ("rope_k", "latent")}
    """Same-kind routing (critic #1; old ``glm5_map.py:203-213, 258``): rope keys from rope keys, latents from
    latents; the indexer key (a different projection of the same hidden state) reads both, slot-major."""
    SLOT_SCHEME: ClassVar[str] = "mla-dsa-fp32strip-v1"
    token_features: ClassVar[bool] = True       # CPU-exactness-tested; GPU smoke pending
    """What the slots hold: ``latent`` = ``kv_a_layernorm(c_kv)`` as cached; ``rope_k`` = the shared rope key, RoPE
    stripped in float32 (half-split on the de-interleaved write) and rounded once to the cache dtype; ``index`` = the
    indexer key with its first ``rotary_dim`` dims stripped the same way, on the indexer's full layers."""

    # ---------------------------------------------------------------------------------------------- geometry
    @classmethod
    def cache_spec_for(cls, spec: ModelSpec, hf_config: PretrainedConfig) -> CacheSpec:
        cfg = _text_config(hf_config)
        var = variant(cfg, spec.name)
        n = int(cfg.num_hidden_layers)
        layers = tuple(range(n))
        dr = int(cfg.qk_rope_head_dim)
        dsa = var.index != "none"
        names = ("rope_k", "latent", "index") if dsa else ("rope_k", "latent")
        if set(spec.rope) != set(names):
            raise ValueError(f"{spec.name}: rope must name exactly the slots {names}, got {sorted(spec.rope)}")
        if spec.rope["latent"] != "none" or "none" in (spec.rope["rope_k"], spec.rope.get("index", "half")):
            raise ValueError(f"{spec.name}: latent has no RoPE; rope_k / index do ({dict(spec.rope)})")
        rot, il = model_rotary(cfg), rope_interleave(cfg)

        def rope(slot: str) -> RopeSpec:
            return rope_spec(spec.rope[slot], cfg, rotary_dim=dr, rotary=rot, rope_interleave=il)

        slots = [Slot("rope_k", dr, 1, rope("rope_k"), layers),
                 Slot("latent", int(cfg.kv_lora_rank), 1, None, layers)]
        geometry = {"layers": n, "latent": int(cfg.kv_lora_rank), "rope_k": dr}
        if dsa:
            full = index_layers(cfg)
            slots.append(Slot("index", int(cfg.index_head_dim), 1, rope("index"), full, trainable=False))
            geometry.update(index=int(cfg.index_head_dim), index_layers=len(full))
        if dict(spec.geometry) != geometry:
            raise ValueError(f"{spec.name}: geometry {dict(spec.geometry)} != the checkpoint's {geometry}")
        return CacheSpec(n_layers=n, slots=tuple(slots))

    # ---------------------------------------------------------------------------------------------- loading
    @classmethod
    def load(cls, spec: ModelSpec, placement: Placement, *, train: bool = False,
             prefill_chunk: int | None = None) -> MlaDsaAdapter:
        """Weights frozen (``requires_grad=False``) in either mode: every forward is autograd-capable, so ``train``
        changes nothing here (stage 2 adds ``grad_context`` for FP8 and its own recompute). Ends with the RoPE
        self-check (raises on failure; ``rope_provenance`` = its report). Element-wise ops are fused on CUDA
        (:func:`kvt.models.fuse.fuse_elementwise`)."""
        from transformers import AutoModelForCausalLM

        from kvt import paths
        from kvt.dist import tp
        from kvt.dist.shard import is_tp_placement, shard_of
        from kvt.models import registry
        from kvt.models.fp8_grad import install_fp8_row_chunking
        from kvt.models.fuse import fuse_elementwise
        from kvt.models.placement import device_map

        require_tf5()
        if spec.weights == "fp8_dequant":
            raise ValueError(f"{spec.name}: MlaDsaAdapter keeps FP8 native (weights = 'fp8_native'), not fp8_dequant")
        if spec.skip_modules or spec.weight_key_remap:
            raise ValueError(f"{spec.name}: GLM checkpoints load whole (no skip_modules / weight_key_remap)")
        cfg = registry.hf_config(spec)
        cache = cls.cache_spec_for(spec, cfg)
        var = variant(cfg, spec.name)
        fp8 = fix_fp8_config(cfg, var.bf16_in_ckpt)
        if fp8 != (spec.weights == "fp8_native"):
            raise ValueError(f"{spec.name}: weights = {spec.weights!r} but the checkpoint is "
                             f"{'FP8' if fp8 else 'not FP8'}")
        if fp8 and use_local_fp8_kernels() is None and tp.world > 1 and tp.is_main:   # before any FP8 kernel resolves
            import logging

            logging.getLogger(__name__).warning(
                "%s: %s unset: every one of the %d ranks resolves the FP8 kernels on the Hub (rate limit: HTTP 429); "
                "see docs/TP.md, GLM-5.3 launch checklist", spec.name, FP8_KERNEL_DIR_ENV, tp.world)
        sharded = is_tp_placement(placement)
        devices = (str(tp.device()),) if sharded else tuple(placement.devices)
        if sharded and tp.world > 1:     # this rank's heads / experts, streamed (kvt.dist.mla)
            from kvt.dist.mla import load_sharded, mla_mode

            if train and mla_mode(cfg, tp.world) == "experts":
                raise ValueError(f"{spec.name}: {tp.world} tensor-parallel ranks do not split its "
                                 f"{_text_config(cfg).num_attention_heads} heads; the expert-only split (attention "
                                 "whole on every rank) serves inference only, not a stage-2 receiver")

            model = load_sharded(spec, cfg, device=devices[0], dtype=torch.bfloat16)
            triton_fp8(model)            # the layer split's FP8 kernels (transformers: no DeepGEMM on > 1 device)
        else:
            from kvt.dist.mla import fp8_regex_cache

            dmap = device_map(spec, placement, cfg) if len(devices) > 1 else {"": devices[0]}
            with fp8_regex_cache(cfg):       # its FP8 preprocessing matches 2 regexes per modules_to_not_convert key
                model = AutoModelForCausalLM.from_pretrained(
                    spec.hf_id, revision=spec.revision, cache_dir=str(paths.weights_cache(spec.hf_cache)), config=cfg,
                    device_map=dmap, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
        for p in model.parameters():
            p.requires_grad_(False)
        if fp8:
            check_bf16_modules(model, var.bf16_in_ckpt)
            install_fp8_row_chunking()
        fuse_elementwise(model)
        a = cls()
        a.spec, a.model, a.cache, a.placement = spec, model, cache, placement
        a.tp = shard_of(model)
        a.tok = registry.load_tokenizer(spec)
        a.prefill_chunk = prefill_chunk
        a.layer_devices = tuple(next(layer.parameters()).device for layer in a.decoder_layers())
        a._codecs = {s.name: RotaryCodec(s.rope, s.width) for s in cache.slots if s.rope is not None}
        a._index_layers = frozenset(cache.slot("index").layers) if "index" in cache.slot_names else frozenset()
        a.rope_provenance = a.rope_selfcheck()
        return a

    @property
    def input_device(self) -> torch.device:
        return self.model.get_input_embeddings().weight.device

    @property
    def dtype(self) -> torch.dtype:
        """The compute / cache dtype: the embedding's (bf16 as loaded; FP8 weights keep bf16 activations)."""
        return self.model.get_input_embeddings().weight.dtype

    def decoder_layers(self) -> list[nn.Module]:
        return list(self.model.model.layers)[: self.cache.n_layers]

    def grad_context(self) -> AbstractContextManager[None]:
        if self.spec.weights != "fp8_native":
            return nullcontext()
        from kvt.models.fp8_grad import fp8_input_grads

        assert self.spec.fp8_bwd_dtype is not None
        return fp8_input_grads(self.model, self.spec.fp8_bwd_dtype)

    # ---------------------------------------------------------------------------------------------- forwards
    def new_cache(self, batch: int = 1) -> NativeCache:
        from transformers import DynamicCache

        return DynamicCache(config=self.model.config)

    @contextmanager
    def _record_outputs(self, layers: Sequence[int], pick: Callable[[nn.Module], nn.Module], *,
                        inputs: bool) -> Iterator[dict[int, Tensor]]:
        """Hooks on ``pick(decoder_layer)`` of ``layers``: their output (or first input) per layer."""
        got: dict[int, Tensor] = {}
        hooks = []
        all_layers = self.decoder_layers()
        for layer in dict.fromkeys(layers):
            mod = pick(all_layers[layer])
            if inputs:
                hooks.append(mod.register_forward_pre_hook(
                    lambda _m, args, _l=layer: got.__setitem__(_l, args[0])))
            else:
                hooks.append(mod.register_forward_hook(
                    lambda _m, _a, out, _l=layer: got.__setitem__(_l, _out_tensor(out))))
        try:
            yield got
        finally:
            for h in hooks:
                h.remove()

    def forward(self, ids: Tensor, cache: NativeCache, *, position_ids: Tensor, attention_mask: Tensor | None = None,
                logits_to_keep: int | slice = 1, hidden_layers: Sequence[int] = ()) -> ForwardOut:
        dev = self.input_device
        if not is_shifted(cache) and shifted_feed(int(cache.get_seq_length()), position_ids, attention_mask):
            mark_shifted(cache)
        kw: dict[str, Any] = dict(input_ids=ids.to(dev), past_key_values=cache, position_ids=position_ids.to(dev),
                                  use_cache=True, logits_to_keep=logits_to_keep)
        if attention_mask is not None:
            kw["attention_mask"] = attention_mask.to(dev)
        with self._record_outputs(hidden_layers, lambda m: m, inputs=False) as hidden, sdpa_first():
            out = self.model(**kw)
        return ForwardOut(logits=out.logits, cache=out.past_key_values,
                          hidden=tuple(hidden[i] for i in hidden_layers))

    def o_proj_inputs(self, ids: Tensor, cache: NativeCache, layers: Sequence[int]) -> list[Tensor]:
        """Last-position ``o_proj`` inputs [B, H * v_head_dim] per layer; ``cache`` is extended like ``forward``."""
        past = int(cache.get_seq_length())
        pos = torch.arange(past, past + ids.shape[1]).expand(ids.shape[0], -1)
        with torch.no_grad(), self._record_outputs(layers, lambda m: m.self_attn.o_proj, inputs=True) as got:
            self.forward(ids, cache, position_ids=pos)
        if not _heads_split(self.tp):
            return [got[i][:, -1].detach() for i in layers]
        from kvt.dist import tp

        return [tp.all_gather(got[i][:, -1].detach().contiguous(), -1) for i in layers]   # every rank's heads

    # ---------------------------------------------------------------------------------------------- slots
    def to_slots(self, cache: NativeCache, *, stride: int = 1, positions: Tensor | None = None) -> Slots:
        """Base-class contract. ``positions`` [B, T] (or [1, T] for every row) = each column's token position; None
        is refused for a cache marked shifted (left-padded or fed at other positions; module docstring)."""
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        out: Slots = {s: [None] * self.cache.n_layers for s in self.cache.slot_names}
        layers = cache.layers
        if len(layers) != self.cache.n_layers:
            raise ValueError(f"cache has {len(layers)} layers, the model {self.cache.n_layers}")
        B, T = int(layers[0].keys.shape[0]), int(layers[0].keys.shape[2])
        sampled: Tensor | None = None
        if positions is None:
            if is_shifted(cache):
                raise ValueError("this cache is left-padded or was fed at positions other than its columns: pass "
                                 "positions [B, T] to to_slots (DECISIONS #24 B2)")
        else:
            p = torch.as_tensor(positions).long()
            if p.ndim != 2 or p.shape[1] != T or p.shape[0] not in (1, B):
                raise ValueError(f"positions must be [B, T] = [{B}, {T}] (or [1, {T}]), got {tuple(p.shape)}")
            sampled = p[:, ::stride]
        for i, layer in enumerate(layers):
            lat, rk = layer.keys[:, 0], layer.values[:, 0]
            pos = (torch.arange(0, lat.shape[1], stride, device=rk.device) if sampled is None
                   else sampled.to(rk.device))
            out["latent"][i] = lat[:, ::stride]
            out["rope_k"][i] = self._codecs["rope_k"].strip_slot(rk[:, ::stride].float(), pos).to(rk.dtype)
            ix = getattr(layer, "indexer_keys", None)
            if (i in self._index_layers) != (ix is not None and ix.numel() > 0):
                raise ValueError(f"layer {i}: indexer keys {'missing' if ix is None else 'unexpected'}")
            if ix is not None and ix.numel() > 0:
                out["index"][i] = self._codecs["index"].strip_slot(ix[:, ::stride].float(), pos).to(ix.dtype)
        return out

    def from_slots(self, slots: Slots, *, positions: Tensor, dtype: torch.dtype, frozen: bool) -> NativeCache:
        """Base-class contract; a cache built at positions other than 0..T-1 per row is marked shifted (B2)."""
        cache = self.new_cache()
        p = torch.as_tensor(positions).long()
        T = int(p.shape[-1])
        if not bool((p.cpu() == torch.arange(T)).all()):
            mark_shifted(cache)
        for i, layer in enumerate(cache.layers):
            dev = self.layer_devices[i]
            pos = positions.to(dev)
            lat = slots["latent"][i].to(dev, dtype)[:, None]
            rk = self._codecs["rope_k"].apply_slot(slots["rope_k"][i].to(dev, torch.float32), pos).to(dtype)[:, None]
            layer.lazy_initialization(lat, rk)
            layer.keys, layer.values = lat, rk
            ix = None
            if i in self._index_layers:
                ix = self._codecs["index"].apply_slot(slots["index"][i].to(dev, torch.float32), pos).to(dtype)
                layer.lazy_initialization_indexer(ix)
                layer.indexer_keys = ix
            if frozen:
                layer.update = (lambda ks, vs, *a, _k=lat, _v=rk, **kw:
                                (torch.cat([_k, ks], dim=-2), torch.cat([_v, vs], dim=-2)))
                if ix is not None:
                    layer.update_indexer = lambda new, _i=ix: torch.cat([_i, new], dim=1)
        return cache

    # ---------------------------------------------------------------------------------------------- decode
    def new_decode_state(self, n_slots: int, capacity: int) -> MlaDecodeState:
        from kvt.models.mla_absorb import install_absorbed_decode

        install_absorbed_decode(self.model)
        return MlaDecodeState(self, n_slots, capacity)

    # ---------------------------------------------------------------------------------------------- capability
    def attention_mass(self, ids: Tensor, *, query_every: int, min_gap: int, sinks: int, stride: int,
                       query_block: int) -> Tensor:
        """Retrieval attention mass [L, 1, ceil(T / stride)] fp32 (ATTENTION_SCORES; base-class contract). NEW code,
        no reference: per layer, the absorbed queries (``mla_absorb.latent_scores``: W_uk-projected nope queries
        against the cached latents + RoPE'd queries against the rope keys, FP8 latents fake-quantised as the kernel
        sees them) at q = min_gap, min_gap + query_every, ... take a DENSE causal softmax over keys t <= q (the DSA
        top-k selection is ignored), the probabilities are summed over every query head (one row per layer: the
        latent is shared by all heads), over the queries with t <= q - min_gap, and over each stride window; keys
        t < ``sinks`` get 0. Queries go ``query_block`` at a time (memory only). The prefill runs in
        ``prefill_chunk`` chunks; the attention inputs at the sampled positions are recorded on the way."""
        from kvt.models.mla_absorb import latent_scores, queries, rotate

        if min(query_every, min_gap, stride, query_block) < 1:
            raise ValueError("query_every, min_gap, stride and query_block must be positive")
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError(f"attention_mass takes one sequence [1, T], got {tuple(ids.shape)}")
        T = int(ids.shape[1])
        L = self.cache.n_layers
        n_samples = -(-T // stride)
        mass = torch.zeros(L, n_samples * stride)
        qpos = torch.arange(min_gap, max(T, min_gap), query_every)
        if len(qpos):
            attn = [layer.self_attn for layer in self.decoder_layers()]
            seen: dict[int, list[Tensor]] = {i: [] for i in range(L)}
            span = [0, 0]

            def grab(i: int) -> Callable[..., None]:
                def hook(_m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                    h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                    sel = qpos[(qpos >= span[0]) & (qpos < span[1])] - span[0]
                    seen[i].append(h[0, sel.to(h.device)].detach())
                return hook

            hooks = [m.register_forward_pre_hook(grab(i), with_kwargs=True) for i, m in enumerate(attn)]
            cache = self.new_cache()
            chunk = self.prefill_chunk or T
            try:
                with torch.no_grad():
                    for start in range(0, T, chunk):
                        span[:] = [start, min(T, start + chunk)]
                        self.forward(ids[:, start:span[1]], cache, position_ids=torch.arange(start, span[1])[None])
            finally:
                for h in hooks:
                    h.remove()
            rotary = self.model.model.rotary_emb
            with torch.no_grad():
                for i in range(L):
                    layer = cache.layers[i]
                    dev = layer.keys.device
                    lat, rk = layer.keys[:, 0], layer.values[:, 0]                 # [1, T, C], [1, T, r]
                    hq = torch.cat(seen[i])[None]                                   # [1, Q, d]
                    cos, sin = rotary(hq, qpos[None].to(dev))
                    _resid, q_pass, q_rot = queries(attn[i], hq)
                    q_rot, _ = rotate(attn[i], q_rot, q_rot[:, :1], cos, sin)
                    keys = torch.arange(T, device=dev)
                    for b in range(0, len(qpos), query_block):
                        qp = qpos[b:b + query_block].to(dev)
                        scores, _ = latent_scores(attn[i], q_pass[:, :, b:b + query_block],
                                                  q_rot[:, :, b:b + query_block], lat, rk)   # [1, H, q, T]
                        causal = keys[None, :] <= qp[:, None]
                        probs = torch.softmax(scores[0].masked_fill(~causal[None], float("-inf")), -1).sum(0)
                        eligible = (keys[None, :] <= (qp[:, None] - min_gap)).float()
                        mass[i, :T] += (probs * eligible).sum(0).cpu()
        if _heads_split(self.tp) and len(qpos):   # this rank's query heads: the sum over all heads
            from kvt.dist import tp

            comm = tp.device() if tp.backend == "nccl" else torch.device("cpu")
            mass = tp.all_reduce(mass.to(comm)).cpu()
        mass[:, :sinks] = 0.0
        return mass.view(L, 1, n_samples, stride).sum(-1)


# ------------------------------------------------------------------------------------------------- decode state
class _Window:
    """What one decode-state forward reads / writes: ``rows`` [n, 1] slot ids and ``cols`` [n, T] columns written
    (CPU; copied once per device and call by :meth:`index`), ``view`` = the slot range read (a slice, so the read is a
    view), ``width`` = columns read."""

    def set(self, rows: Tensor, cols: Tensor, view: slice, width: int) -> None:
        self.rows, self.cols, self.view, self.width = rows, cols, view, width
        self._on: dict[torch.device, tuple[Tensor, Tensor]] = {}

    def index(self, device: torch.device) -> tuple[Tensor, Tensor]:
        if device not in self._on:
            self._on[device] = (self.rows.to(device), self.cols.to(device))
        return self._on[device]


@functools.cache
def _cache_classes() -> tuple[type, type]:
    from transformers.cache_utils import Cache, CacheLayerMixin

    class StaticMlaLayer(CacheLayerMixin):
        """One layer's static latent / rope-key (/ indexer) buffers [n_slots, capacity + 1, w]: writes the new
        tokens at the window's columns and returns the window's view."""

        is_sliding = False

        def __init__(self, lat: Tensor, rk: Tensor, ix: Tensor | None, window: _Window) -> None:
            super().__init__()
            self.lat, self.rk, self.ix, self.window = lat, rk, ix, window
            self.is_initialized = True

        def lazy_initialization(self, key_states: Tensor, value_states: Tensor) -> None:
            return None

        def _write(self, buf: Tensor, new: Tensor) -> Tensor:
            w = self.window
            buf[w.index(buf.device)] = new.to(buf.dtype)
            return buf[w.view, : w.width]

        def update(self, key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any
                   ) -> tuple[Tensor, Tensor]:
            return (self._write(self.lat, key_states[:, 0]).unsqueeze(1),
                    self._write(self.rk, value_states[:, 0]).unsqueeze(1))

        def update_indexer(self, indexer_key_states: Tensor) -> Tensor:
            assert self.ix is not None, "indexer keys on a layer without an indexer buffer"
            return self._write(self.ix, indexer_key_states)

        def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
            return self.window.width, 0

        def get_seq_length(self) -> int:
            return self.window.width - int(self.window.cols.shape[1])

        def get_max_length(self) -> int:
            return int(self.lat.shape[1]) - 1

    class StaticMlaCache(Cache):
        """The decode state's buffers as a transformers Cache for one forward; opts in to absorbed attention."""

        kvt_absorb = True

    return StaticMlaLayer, StaticMlaCache


class MlaDecodeState:
    """Static MLA (+ DSA indexer) decode storage of an :class:`MlaDsaAdapter` (``kvt.models.base.DecodeState``).

    Per layer, on that layer's device, in the model dtype: latent [n_slots, capacity + 1, 512], rope key
    [n_slots, capacity + 1, 64] (RoPE applied) and, on indexer layers, indexer keys [n_slots, capacity + 1, 128].
    Slot s holds its tokens at columns 0..len-1 (column = position); column ``capacity`` is a scratch column that
    inactive rows of a step write into, so their slots stay unchanged. A step runs every slot in one batch and reads
    the views ``buf[:, :W]`` (W = longest active length + 1) under a per-row bool mask (inactive rows see column 0
    only, which keeps their softmax finite); ``fill`` / ``extend`` write prompts and tails in one right-padded forward."""

    graphable = False

    def __init__(self, adapter: MlaDsaAdapter, n_slots: int, capacity: int) -> None:
        if n_slots < 1 or capacity < 1:
            raise ValueError("n_slots and capacity must be positive")
        self.adapter, self.n_slots, self.capacity = adapter, int(n_slots), int(capacity)
        self._len = torch.zeros(self.n_slots, dtype=torch.long)
        spec, dt = adapter.cache, adapter.dtype
        lat_w, rk_w = spec.slot("latent").width, spec.slot("rope_k").width
        ix_w = spec.slot("index").width if "index" in spec.slot_names else 0
        layer_cls, self._cache_cls = _cache_classes()
        self._window = _Window()
        self._layers = []
        for i, dev in enumerate(adapter.layer_devices):
            shape = (self.n_slots, self.capacity + 1)
            ix = torch.zeros(*shape, ix_w, device=dev, dtype=dt) if i in adapter._index_layers else None
            self._layers.append(layer_cls(torch.zeros(*shape, lat_w, device=dev, dtype=dt),
                                          torch.zeros(*shape, rk_w, device=dev, dtype=dt), ix, self._window))

    def lengths(self) -> Tensor:
        return self._len.clone()

    def insert(self, slot: int, prefix: NativeCache, length: int, *, row: int = 0) -> None:
        """Copy positions [0, length) of batch row ``row`` of the (unpadded) native cache ``prefix`` into ``slot``."""
        if not 0 < length <= self.capacity:
            raise ValueError(f"prefix length {length} outside (0, capacity {self.capacity}]")
        if is_shifted(prefix):
            raise ValueError("decode-state prefixes must hold positions 0..length-1 in columns 0..length-1; this cache "
                             "is left-padded or was built at other positions (DECISIONS #24 B2)")
        if int(prefix.get_seq_length()) < length:
            raise ValueError(f"prefix holds {prefix.get_seq_length()} positions, {length} requested")
        for layer, src in zip(self._layers, prefix.layers, strict=True):
            layer.lat[slot, :length] = src.keys[row, 0, :length].detach().to(layer.lat)
            layer.rk[slot, :length] = src.values[row, 0, :length].detach().to(layer.rk)
            if layer.ix is not None:
                layer.ix[slot, :length] = src.indexer_keys[row, :length].detach().to(layer.ix)
        self._len[slot] = length

    def _run(self, ids: Tensor, positions: Tensor, mask: Tensor) -> Tensor:
        """One model forward of ``ids`` [n, T] at ``positions`` [n, T] on the current window -> last logits [n, V]."""
        a = self.adapter
        dev = a.input_device
        cache = self._cache_cls(layers=self._layers)
        with torch.no_grad():
            out = a.model(input_ids=ids.to(dev), position_ids=positions.to(dev), attention_mask=mask.to(dev),
                          past_key_values=cache, use_cache=True, logits_to_keep=1)
        return out.logits[:, -1].float()

    def extend(self, slot: int, ids: Tensor) -> Tensor:
        return self.fill([slot], [ids], int(self._len[slot]))[0]

    def fill(self, slots: Sequence[int], prompts: Sequence[Tensor], start: int = 0) -> Tensor:
        """Protocol contract, in ONE right-padded forward: row b writes columns ``start..start + n_b - 1`` of slot
        ``slots[b]`` (pad tokens write the scratch column) and reads that slot's columns ``0..start + width - 1``
        (one slot: a view; several: a gather) under a causal mask, so a real token never sees a pad or another
        row's tokens; the last real token's hidden state goes through the LM head."""
        lens = [int(torch.as_tensor(p).numel()) for p in prompts]
        k, width = len(slots), max(lens)
        if start + width > self.capacity:
            raise ValueError(f"slots {list(slots)}: {start} + {width} tokens exceed capacity {self.capacity}")
        ids = torch.nn.utils.rnn.pad_sequence([torch.as_tensor(p).long().view(-1).cpu() for p in prompts],
                                              batch_first=True)
        n, q = torch.tensor(lens), torch.arange(width)[None]
        rows = torch.tensor([list(slots)]).T                                                  # [k, 1]
        cols = torch.where(q < n[:, None], start + q, self.capacity)
        self._window.set(rows, cols, slice(slots[0], slots[0] + 1) if k == 1 else rows[:, 0], start + width)
        pos = (start + q).expand(k, width)
        mask = (torch.arange(start + width)[None, None, :] <= pos[:, :, None])[:, None]       # [k, 1, width, W]
        a = self.adapter
        dev = a.input_device
        with torch.no_grad():
            h = a.model.get_decoder()(input_ids=ids.to(dev), position_ids=pos.to(dev), attention_mask=mask.to(dev),
                                      past_key_values=self._cache_cls(layers=self._layers), use_cache=True
                                      ).last_hidden_state
            logits = a.model.get_output_embeddings()(h[torch.arange(k, device=h.device), (n - 1).to(h.device)])
        self._len[rows[:, 0]] = n + start
        return logits.float()

    def step(self, ids: Tensor, active: Tensor) -> Tensor:
        active = torch.as_tensor(active).bool().cpu()
        if not active.any():
            return torch.zeros(self.n_slots, self.adapter.model.get_output_embeddings().weight.shape[0])
        lens = self._len
        if int(lens[active].max()) >= self.capacity:
            raise ValueError("decode state capacity exceeded")
        width = int(lens[active].max()) + 1
        cols = torch.where(active, lens, torch.full_like(lens, self.capacity))
        self._window.set(torch.arange(self.n_slots)[:, None], cols[:, None], slice(None), width)
        keys = torch.arange(width)[None, :]
        mask = torch.where(active[:, None], keys <= lens[:, None], keys == 0)[:, None, None]   # [n, 1, 1, W]
        feed = torch.where(active, torch.as_tensor(ids).long().cpu(), torch.zeros_like(lens))
        pos = torch.where(active, lens, torch.zeros_like(lens))
        logits = self._run(feed[:, None], pos[:, None], mask)
        logits[~active.to(logits.device)] = 0.0
        self._len = lens + active.long()
        return logits

    def evict(self, slot: int) -> None:
        self._len[slot] = 0


# ------------------------------------------------------------------------------------------------- pod checks
def decode_selfcheck(adapter: MlaDsaAdapter, ids: Tensor, n_new: int = 4) -> dict[str, float]:
    """Static decode state (absorbed one-query steps) vs the native DynamicCache path on ``ids`` [T] for ``n_new``
    teacher-forced steps: max relative logit error (``rel_err`` = max |diff| / max |ref|). Runs on CPU (tiny models)
    and on the pod (real GLM-5.3: FP8 kv_b_proj, fake-quantised latents)."""
    ids = torch.as_tensor(ids).long().view(-1)
    T = int(ids.numel()) - n_new
    if T < 2:
        raise ValueError("need at least 2 prefix tokens before the checked steps")
    with torch.no_grad():
        ref_out = adapter.prefill(ids[None, :T])
        ref, cache = [ref_out.logits[0, -1].float()], ref_out.cache
        for j in range(n_new - 1):
            out = adapter.forward(ids[None, T + j:T + j + 1], cache, position_ids=torch.tensor([[T + j]]))
            ref.append(out.logits[0, -1].float())
        ds = adapter.new_decode_state(1, T + n_new)
        pre = adapter.prefill(ids[None, : T - 1])
        ds.insert(0, pre.cache, T - 1)
        got = [ds.extend(0, ids[T - 1:T])]
        for j in range(n_new - 1):
            got.append(ds.step(ids[T + j:T + j + 1], torch.tensor([True]))[0])
    err = max(float((g.cpu() - r.cpu()).abs().max() / r.abs().max().clamp_min(1e-12))
              for g, r in zip(got, ref, strict=True))
    return {"rel_err": err}


def fp8_selfcheck(adapter: MlaDsaAdapter, *, x_rows: int = 4) -> dict[str, object]:
    """Pod smoke (S3; FP8 kernels have no CPU path): the fine-grained FP8 kernel vs blockwise dequant on the real
    weights (``fp8_kernel_check``), ``fp8_input_grads`` vs autograd through the dequantised weights
    (``fp8_grad_check``), the bf16 ``weights_proj`` check and the FP8 row chunking install state."""
    from transformers.integrations import finegrained_fp8 as f8

    from kvt.models.fp8_grad import fp8_grad_check, fp8_kernel_check

    if adapter.spec.weights != "fp8_native":
        raise ValueError(f"{adapter.spec.name}: not an fp8_native model")
    check_bf16_modules(adapter.model, variant(adapter.model.config).bf16_in_ckpt)
    assert adapter.spec.fp8_bwd_dtype is not None
    return {"kernel": fp8_kernel_check(adapter.model, x_rows),
            "grad": fp8_grad_check(adapter.model, adapter.spec.fp8_bwd_dtype, x_rows),
            "row_chunking": bool(getattr(f8.fp8_linear, "_kvt_row_chunked", False))}
