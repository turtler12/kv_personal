"""The (prefill, decode) arm abstraction: produce boundary logits + decode-model cache.

Generalizes B->B (native target), A->A (native source), and A->B (mapped/direct bridge)
into one clean path. Each arm yields a BoundaryResult that the scorers consume
identically, so eval/latency/fan-out never branch on bridge type.

Cleaned from the research `_boundary_variants`; the prefix/boundary split and the
cross-device cache move are preserved verbatim (load-bearing for correct positions).
"""

from __future__ import annotations

import os

from dataclasses import dataclass
from typing import Any, Literal

from .cache_adapter import to_legacy_cache
from .decode import _torch, decode_boundary, layer_devices, model_device
from .device import cache_to_device, source_cache_rope_for_device
from .map_fused import map_cache
from .mapper import nearest_layer_copy
from .serving_metrics import phase

Bridge = Literal["mapped", "direct"]


@dataclass(frozen=True, slots=True)
class BoundaryResult:
    logits: Any  # next-token logits after the full prompt, shape [1, vocab]
    cache: tuple  # legacy KV cache covering the full prompt, on the decode model
    attentions: list[Any] | None = None


@dataclass(frozen=True, slots=True)
class DynamicBoundaryResult:
    """Serving boundary result that retains the decoder's exact mutable cache object."""

    logits: Any
    cache: Any
    attentions: list[Any] | None = None


class AttentionCapture:
    """Capture each decoder layer's last-position attention output (o_proj input)."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.values: list[Any] = []
        self._handles: list[Any] = []

    def __enter__(self) -> list[Any]:
        layers = self.model.model.layers
        self.values = [None] * len(layers)
        for index, layer in enumerate(layers):

            def hook(_module: Any, args: tuple[Any, ...], *, index: int = index) -> None:
                self.values[index] = args[0][:, -1, :].detach().float().cpu()

            self._handles.append(layer.self_attn.o_proj.register_forward_pre_hook(hook))
        return self.values

    def __exit__(self, *_exc: object) -> None:
        for handle in self._handles:
            handle.remove()


def _detached_legacy(cache: Any) -> tuple:
    from .glm5 import RowCache
    from .qwen35 import Qwen35Cache

    if isinstance(cache, RowCache):  # GLM-5 pair: keep the indexer keys (kvt/glm5.py)
        return cache.detach()
    if isinstance(cache, Qwen35Cache):
        return cache.detach()
    return tuple((key.detach(), value.detach()) for key, value in to_legacy_cache(cache))


def run_native(model: Any, prompt_tokens: Any, *, capture_attention: bool = False) -> BoundaryResult:
    """Native arm (prefill == decode == model): full prefill of the prompt."""

    torch = _torch()
    from .glm5 import is_glm5_model
    from .qwen35 import is_qwen35_model

    if is_glm5_model(model) and not capture_attention:  # chunked prefill, RowCache (kvt/glm5.py)
        from .glm5 import prefill

        logits, cache = prefill(model, prompt_tokens)
        return BoundaryResult(logits=logits, cache=cache, attentions=None)
    if is_qwen35_model(model) and not capture_attention:
        from .qwen35 import prefill

        logits, cache = prefill(model, prompt_tokens)
        return BoundaryResult(logits=logits, cache=cache, attentions=None)
    tokens = prompt_tokens.to(model_device(model))
    if capture_attention:
        with AttentionCapture(model) as captured, torch.inference_mode():
            output = model(input_ids=tokens, use_cache=True, logits_to_keep=1)
        attentions = list(captured)
    else:
        with torch.inference_mode():
            output = model(input_ids=tokens, use_cache=True, logits_to_keep=1)
        attentions = None
    return BoundaryResult(
        logits=output.logits[:, -1, :].detach(),
        cache=_detached_legacy(output.past_key_values),
        attentions=attentions,
    )


def bridge_cache(
    prefill_model: Any,
    decode_model: Any,
    artifact: Any,
    source_cache: Any,
    *,
    bridge: Bridge,
    source_rope: Any,
    target_rope: Any,
    key_renorm: bool = False,
) -> tuple:
    """Bridge a prefill-model (A) cache covering positions [0, L) into a decode-model (B)
    legacy cache on B's device. Split out of `run_bridged` so a context prefix can be
    prefilled + bridged ONCE and reused across every question that shares it."""

    from .qwen35_map import Qwen35Map

    if isinstance(artifact, Qwen35Map):
        if bridge != "mapped":
            raise ValueError("Qwen3.5 hybrid caches support only the structured mapped bridge")
        from .qwen35 import Qwen35Cache, from_dynamic, to_dynamic
        from .qwen35_map import map_state

        if not isinstance(source_cache, Qwen35Cache):
            raise TypeError("Qwen3.5 structured mapping requires a Qwen35Cache source")
        target = to_dynamic(decode_model, None)
        embedding = decode_model.get_input_embeddings().weight
        placed = artifact.to(device=embedding.device)
        with phase("cache_handoff"):
            map_state(
                placed,
                source_cache,
                target,
                device=embedding.device,
                dtype=embedding.dtype,
                compute_dtype=_torch().float32,
            )
        return from_dynamic(target)

    torch = _torch()
    source_device = model_device(prefill_model)
    target_device = model_device(decode_model)
    with phase("cache_handoff"):
        layers = cache_to_device(source_cache, target_device)
    source = tuple((layer.keys, layer.values) for layer in layers)
    out_dtype = source[0][0].dtype
    if bridge == "mapped" and os.environ.get("KVT_MAP_FP32") == "1":
        # diagnostic: apply the map (RoPE strip, linear maps, adapters, RoPE) in fp32 -- maps are TRAINED in fp32
        source = tuple((k.float(), v.float()) for k, v in source)

    if bridge == "mapped":
        positions = torch.arange(source[0][0].shape[2], device=target_device)
        mapping_rope = source_cache_rope_for_device(
            source_model=prefill_model,
            target_model=decode_model,
            source_rope=source_rope,
            target_rope=target_rope,
            source_device=str(source_device),
            target_device=str(target_device),
        )
        # KVT_MAP_FUSED=1: the fused apply (kvt/map_fused.py, same function up to bf16 GEMM rounding); default the
        # per-head kvt.mapper.map_source_cache_to_target_cache
        mapped = map_cache(
            source, artifact, positions=positions,
            source_rope=mapping_rope, target_rope=None if key_renorm else target_rope,
        )
        if key_renorm:  # re-impose B's own k_norm invariant, then B's RoPE
            out = renorm_keys(decode_model, [(l.keys, l.values) for l in mapped], positions, target_rope)
        else:
            out = tuple((layer.keys, layer.values) for layer in mapped)
        devs = layer_devices(decode_model)
        if len(set(devs)) > 1 and len(devs) == len(out):  # multi-GPU receiver: layer i's K/V on layer i's device
            return tuple((k.to(device=d, dtype=out_dtype), v.to(device=d, dtype=out_dtype))
                         for (k, v), d in zip(out, devs))
        return tuple((k.to(out_dtype), v.to(out_dtype)) for k, v in out)
    if bridge == "direct":
        copied = nearest_layer_copy(source, decode_model.config.num_hidden_layers)
        return tuple((layer.keys, layer.values) for layer in copied)
    raise ValueError(f"unknown bridge {bridge!r}")  # pragma: no cover - guarded by typing


def _module_param(module: Any, name: str) -> Any:
    """A parameter's real tensor, also when accelerate CPU-offloaded it (module holds 'meta')."""
    value = getattr(module, name)
    if getattr(value, "device", None) is not None and value.device.type == "meta":
        hook = getattr(module, "_hf_hook", None)
        weights = getattr(hook, "weights_map", None)
        if weights is not None:
            return weights[name]
    return value


def renorm_keys(decode_model: Any, layers: list, positions: Any, target_rope: Any) -> tuple:
    """Re-apply the decode model's per-head key RMSNorm to RoPE-free mapped keys, then its RoPE.

    Qwen3 caches RoPE(k_norm(k)), and k_norm(z) = g * z / rms(z): every native key has
    rms(key / g) == 1 per head. Ridge-mapped keys are shrunk toward the mean (regression to the
    mean), which flattens attention; dividing by g, rescaling to unit RMS and multiplying by g
    restores the receiver's own norm invariant (idempotent on native keys). Values unchanged.
    """

    from .arch import require_k_norm
    from .mapper import _call_rope

    require_k_norm(decode_model, "key_renorm (kvt.arm.renorm_keys)")
    torch = _torch()
    out = []
    for index, (keys, values) in enumerate(layers):
        norm = decode_model.model.layers[index].self_attn.k_norm
        g = _module_param(norm, "weight").to(device=keys.device, dtype=torch.float32)
        g = torch.where(g.abs() < 1e-4, torch.full_like(g, 1e-4), g)
        u = keys.float() / g
        u = u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)
        normed = (u * g).to(keys.dtype)
        out.append((_call_rope(target_rope, "apply", normed, positions, index), values))
    return tuple(out)


def _cache_only_qwen_base_model(model: Any) -> Any | None:
    """Return a verified Qwen backbone whose output cache matches the causal LM wrapper."""

    model_type = str(getattr(getattr(model, "config", None), "model_type", "") or "")
    if model_type != "qwen3":
        return None
    base = getattr(model, "base_model", None)
    if base is None or base is model:
        base = getattr(model, "model", None)
    return None if base is None or base is model else base


def native_prefix_cache(model: Any, prefix_tokens: Any, *, cache_only: bool = False) -> tuple:
    """A model's own cache of ``prefix_tokens`` [1, L].

    ``cache_only`` is an opt-in timing path for verified Qwen wrappers. It calls the
    base text model directly so the unused final-token LM head is not evaluated.
    Other families and the default path retain the established causal-LM forward.
    """

    torch = _torch()
    from .glm5 import is_glm5_model
    from .qwen35 import is_qwen35_model

    if is_glm5_model(model):  # chunked prefill, RowCache (kvt/glm5.py)
        from .glm5 import prefill

        return prefill(model, prefix_tokens)[1]
    if is_qwen35_model(model):
        from .qwen35 import prefill, prefill_cache

        return prefill_cache(model, prefix_tokens) if cache_only else prefill(model, prefix_tokens)[1]
    forward = _cache_only_qwen_base_model(model) if cache_only else None
    with phase("source_prefill"), torch.inference_mode():
        if forward is None:
            output = model(input_ids=prefix_tokens.to(model_device(model)), use_cache=True, logits_to_keep=1)
        else:
            output = forward(input_ids=prefix_tokens.to(model_device(model)), use_cache=True)
    return _detached_legacy(output.past_key_values)


def bridged_prefix_cache(
    prefill_model: Any,
    decode_model: Any,
    artifact: Any,
    prefix_tokens: Any,
    *,
    bridge: Bridge,
    source_rope: Any,
    target_rope: Any,
    key_renorm: bool = False,
    cache_only_source: bool = False,
) -> tuple:
    """A (prefill model) prefills ``prefix_tokens`` [1, L]; its cache is bridged into B's space (`bridge_cache`).
    The result depends only on the prefix tokens, so a document's bridged cache serves every question on it."""

    torch = _torch()
    from .glm5_map import Glm5Map
    from .qwen35_map import Qwen35Map

    if isinstance(artifact, Glm5Map):  # GLM-5 pair: the whole compressed MLA + indexer cache (kvt/glm5_map.py)
        from .glm5_map import bridged_prefix_cache as glm5_bridged

        return glm5_bridged(prefill_model, decode_model, artifact, prefix_tokens)
    if isinstance(artifact, Qwen35Map):
        from .qwen35 import prefill, prefill_cache

        with phase("source_prefill"):
            source_cache = (
                prefill_cache(prefill_model, prefix_tokens)
                if cache_only_source
                else prefill(prefill_model, prefix_tokens)[1]
            )
        return bridge_cache(
            prefill_model,
            decode_model,
            artifact,
            source_cache,
            bridge=bridge,
            source_rope=source_rope,
            target_rope=target_rope,
            key_renorm=key_renorm,
        )
    with phase("source_prefill"), torch.inference_mode():
        forward = _cache_only_qwen_base_model(prefill_model) if cache_only_source else None
        if forward is None:
            # Only the cache is used from A's prefill -> keep 1 logit row (a 15k-token prefix
            # would otherwise materialize ~4.6 GB of full-vocab logits).
            source_output = prefill_model(input_ids=prefix_tokens.to(model_device(prefill_model)), use_cache=True,
                                          logits_to_keep=1)
        else:
            source_output = forward(input_ids=prefix_tokens.to(model_device(prefill_model)), use_cache=True)
    return bridge_cache(
        prefill_model, decode_model, artifact, source_output.past_key_values,
        bridge=bridge, source_rope=source_rope, target_rope=target_rope, key_renorm=key_renorm,
    )


def bridged_prefix_with_native_window(
    prefill_model: Any,
    decode_model: Any,
    artifact: Any,
    prefix_tokens: Any,
    *,
    window: int,
    bridge: Bridge = "mapped",
    source_rope: Any,
    target_rope: Any,
    key_renorm: bool = False,
    cache_only_source: bool = False,
) -> tuple:
    """Map the early prefix and replay the final ``window`` tokens natively on B.

    The returned cache represents all of ``prefix_tokens``.  Every token is processed
    exactly once: A sees ``prefix_tokens[:, :-window]`` and B sees the remaining
    window.  ``window=0`` is exactly :func:`bridged_prefix_cache`.
    """

    length = int(prefix_tokens.shape[1])
    if length < 1:
        raise ValueError("prefix_tokens must contain at least one token")
    if window < 0:
        raise ValueError("window must be non-negative")
    replay = min(int(window), max(0, length - 1))
    split = length - replay
    bridged = bridged_prefix_cache(
        prefill_model,
        decode_model,
        artifact,
        prefix_tokens[:, :split],
        bridge=bridge,
        source_rope=source_rope,
        target_rope=target_rope,
        key_renorm=key_renorm,
        cache_only_source=cache_only_source,
    )
    if not replay:
        return bridged
    return run_on_prefix(decode_model, prefix_tokens[:, split:], bridged).cache


def with_native_sink(decode_model: Any, bridged: tuple, prefix_tokens: Any, sink: int) -> tuple:
    """1018 diagnostic: positions [0, ``sink``) of a bridged prefix cache replaced by the decode model's OWN K/V of
    ``prefix_tokens[:, :sink]`` (a ``sink``-token native prefill; exact, since by causality B's K/V there depend only on
    those tokens); every later position stays mapped. Same construction as evaluate-benchmark's ``--native-sink``."""

    if sink <= 0:
        return bridged
    torch = _torch()
    native = native_prefix_cache(decode_model, prefix_tokens[:, :sink])
    return tuple((torch.cat([nk.to(bk.device, bk.dtype), bk[:, :, sink:]], dim=2),
                  torch.cat([nv.to(bv.device, bv.dtype), bv[:, :, sink:]], dim=2))
                 for (nk, nv), (bk, bv) in zip(native, bridged))


def _run_on_prefix(decode_model: Any, tail_tokens: Any, prefix_cache: tuple, *,
                   capture_attention: bool) -> tuple[Any, list[Any] | None]:
    tail = tail_tokens.to(model_device(decode_model))
    with phase("target_boundary"):
        if capture_attention:
            with AttentionCapture(decode_model) as captured:
                output = decode_boundary(decode_model, tail, prefix_cache)
            attentions = list(captured)
        else:
            output = decode_boundary(decode_model, tail, prefix_cache)
            attentions = None
    return output, attentions


def run_on_prefix(decode_model: Any, tail_tokens: Any, prefix_cache: tuple, *,
                  capture_attention: bool = False) -> BoundaryResult:
    """B runs ``tail_tokens`` [1, T] on a prefix cache (native or bridged). ``prefix_cache`` (a tuple) is NOT modified
    (the DynamicCache concatenates into new tensors), so it can be reused for the next tail."""

    output, attentions = _run_on_prefix(
        decode_model, tail_tokens, prefix_cache, capture_attention=capture_attention
    )
    return BoundaryResult(
        logits=output.logits[:, -1, :].detach(),
        cache=_detached_legacy(output.past_key_values),
        attentions=attentions,
    )


def run_on_prefix_dynamic(decode_model: Any, tail_tokens: Any, prefix_cache: tuple, *,
                          capture_attention: bool = False) -> DynamicBoundaryResult:
    """Serving-only prefix decode that preserves the exact cache returned by the model."""

    output, attentions = _run_on_prefix(
        decode_model, tail_tokens, prefix_cache, capture_attention=capture_attention
    )
    return DynamicBoundaryResult(
        logits=output.logits[:, -1, :].detach(),
        cache=output.past_key_values,
        attentions=attentions,
    )


def run_bridged(
    prefill_model: Any,
    decode_model: Any,
    artifact: Any,
    prompt_tokens: Any,
    *,
    bridge: Bridge,
    source_rope: Any,
    target_rope: Any,
    prefix_len: int | None = None,
    capture_attention: bool = False,
    key_renorm: bool = False,
) -> BoundaryResult:
    """Cross-model arm A->B: prefill the first ``prefix_len`` tokens on A, bridge the cache,
    decode the remaining boundary span on B (= `bridged_prefix_cache` + `run_on_prefix`).

    ``prefix_len`` sets where A hands off to B. Default (None) keeps the historical split --
    all but the last token on A, last token on B. Passing e.g. the context length prefills the
    context on A and runs the tail (question) on B; passing ``len-1`` prefills the whole prompt
    on A so B only decodes the answer. Must satisfy 1 <= prefix_len < prompt length.
    """

    if prompt_tokens.shape[1] < 2:
        raise ValueError("a transfer prompt must contain at least two tokens")
    split = prompt_tokens.shape[1] - 1 if prefix_len is None else prefix_len
    if not 1 <= split < prompt_tokens.shape[1]:
        raise ValueError(
            f"prefix_len must satisfy 1 <= prefix_len < {prompt_tokens.shape[1]}, got {split}"
        )
    bridged = bridged_prefix_cache(
        prefill_model, decode_model, artifact, prompt_tokens[:, :split],
        bridge=bridge, source_rope=source_rope, target_rope=target_rope, key_renorm=key_renorm,
    )
    return run_on_prefix(decode_model, prompt_tokens[:, split:], bridged, capture_attention=capture_attention)
