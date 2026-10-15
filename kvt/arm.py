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
from .decode import _torch, decode_boundary, model_device
from .device import cache_to_device, source_cache_rope_for_device
from .mapper import map_source_cache_to_target_cache, nearest_layer_copy

Bridge = Literal["mapped", "direct"]


@dataclass(frozen=True, slots=True)
class BoundaryResult:
    logits: Any  # next-token logits after the full prompt, shape [1, vocab]
    cache: tuple  # legacy KV cache covering the full prompt, on the decode model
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
    return tuple((key.detach(), value.detach()) for key, value in to_legacy_cache(cache))


def run_native(model: Any, prompt_tokens: Any, *, capture_attention: bool = False) -> BoundaryResult:
    """Native arm (prefill == decode == model): full prefill of the prompt."""

    torch = _torch()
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
    head_norm_stats: Any | None = None,
) -> tuple:
    """Bridge a prefill-model (A) cache covering positions [0, L) into a decode-model (B)
    legacy cache on B's device. Split out of `run_bridged` so a context prefix can be
    prefilled + bridged ONCE and reused across every question that shares it."""

    torch = _torch()
    source_device = model_device(prefill_model)
    target_device = model_device(decode_model)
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
        mapped = map_source_cache_to_target_cache(
            source, artifact, positions=positions,
            source_rope=mapping_rope, target_rope=None if key_renorm else target_rope,
        )
        if key_renorm:  # re-impose B's own k_norm invariant, then B's RoPE
            out = renorm_keys(decode_model, [(l.keys, l.values) for l in mapped], positions, target_rope)
        else:
            out = tuple((layer.keys, layer.values) for layer in mapped)
        if head_norm_stats is not None:  # per-head RMS matching toward B's native manifold
            out = match_head_norms(out, head_norm_stats)
        return _per_layer_devices(decode_model, tuple((k.to(out_dtype), v.to(out_dtype)) for k, v in out))
    if bridge == "direct":
        copied = nearest_layer_copy(source, decode_model.config.num_hidden_layers)
        return _per_layer_devices(decode_model, tuple((layer.keys, layer.values) for layer in copied))
    raise ValueError(f"unknown bridge {bridge!r}")  # pragma: no cover - guarded by typing


def _per_layer_devices(decode_model: Any, cache: tuple) -> tuple:
    """Move each cache layer to its decoder layer's own device (sharded models place
    layer blocks on different GPUs; DynamicCache.update concatenates on the layer's device).
    Single-device models: every move is a no-op."""

    layers = decode_model.model.layers
    out = []
    for index, (keys, values) in enumerate(cache):
        device = next(layers[index].parameters()).device
        out.append((keys.to(device), values.to(device)))
    return tuple(out)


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

    from .mapper import _call_rope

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


def splice_native_sink(native: tuple, bridged: tuple, sink: int) -> tuple:
    """Replace mapped positions [0, sink) of ``bridged`` with the decode model's NATIVE cache of the
    same first ``sink`` tokens (exact for those positions by causality). ``native`` is a legacy cache
    covering at least ``sink`` positions; layers are concatenated along the sequence dim, so the
    result covers exactly the positions of ``bridged``. ``sink=0`` returns ``bridged`` unchanged."""

    if not sink:
        return tuple(bridged)
    torch = _torch()
    if native[0][0].shape[2] < sink or bridged[0][0].shape[2] < sink:
        raise ValueError(
            f"sink={sink} exceeds cache length (native {native[0][0].shape[2]}, bridged {bridged[0][0].shape[2]})")
    return tuple(
        (torch.cat([nk[:, :, :sink].to(device=bk.device, dtype=bk.dtype), bk[:, :, sink:]], dim=2),
         torch.cat([nv[:, :, :sink].to(device=bv.device, dtype=bv.dtype), bv[:, :, sink:]], dim=2))
        for (nk, nv), (bk, bv) in zip(native, bridged)
    )


def head_log_rms_stats(cache: tuple, *, eps: float = 1e-8) -> dict[str, list[list[float]]]:
    """Per (layer, head, kind) MEAN LOG-RMS over every position of a legacy cache [1, H, S, D].

    The statistic a geometric mean matches on: mean over positions of log sqrt(mean_d x^2).
    Returned as plain floats ({"key": [layer][head], "value": [layer][head]}) so it can be
    JSON-saved by the capture tool and consumed by `match_head_norms`.
    """

    stats: dict[str, list[list[float]]] = {"key": [], "value": []}
    for keys, values in cache:
        for kind, tensor in (("key", keys), ("value", values)):
            x = tensor.float()
            rms = x.pow(2).mean(-1).clamp_min(eps * eps).sqrt()  # [1, H, S]
            stats[kind].append(rms.log().mean(dim=(0, 2)).cpu().tolist())
    return stats


def match_head_norms(layers: tuple, stats: dict[str, Any], *, eps: float = 1e-8) -> tuple:
    """Rescale each mapped head's K/V so the GEOMETRIC MEAN of its per-position RMS matches the
    native per-(layer, head, kind) mean log-RMS in ``stats`` (from `head_log_rms_stats` on B's own
    prefills). One scalar per (layer, head, kind): position structure within a head is preserved,
    only the overall head scale is corrected (ridge/distill maps shrink toward the mean).
    Idempotent on a cache that already matches the stats."""

    torch = _torch()
    out = []
    for index, (keys, values) in enumerate(layers):
        scaled = []
        for kind, tensor in (("key", keys), ("value", values)):
            x = tensor.float()
            rms = x.pow(2).mean(-1).clamp_min(eps * eps).sqrt()          # [1, H, S]
            mean_log = rms.log().mean(dim=(0, 2))                        # [H]
            target = torch.as_tensor(stats[kind][index], device=tensor.device, dtype=torch.float32)
            scale = (target - mean_log).exp().view(1, -1, 1, 1)
            scaled.append((x * scale).to(tensor.dtype))
        out.append((scaled[0], scaled[1]))
    return tuple(out)


def native_prefix_cache(model: Any, prefix_tokens: Any) -> tuple:
    """A model's own legacy cache of ``prefix_tokens`` [1, L] (no logits needed: keep one row)."""

    torch = _torch()
    with torch.inference_mode():
        output = model(input_ids=prefix_tokens.to(model_device(model)), use_cache=True, logits_to_keep=1)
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
) -> tuple:
    """A (prefill model) prefills ``prefix_tokens`` [1, L]; its cache is bridged into B's space (`bridge_cache`).
    The result depends only on the prefix tokens, so a document's bridged cache serves every question on it."""

    torch = _torch()
    with torch.inference_mode():
        # Only the cache is used from A's prefill -> keep 1 logit row (a 15k-token prefix
        # would otherwise materialize ~4.6 GB of full-vocab logits).
        source_output = prefill_model(input_ids=prefix_tokens.to(model_device(prefill_model)), use_cache=True,
                                      logits_to_keep=1)
    return bridge_cache(
        prefill_model, decode_model, artifact, source_output.past_key_values,
        bridge=bridge, source_rope=source_rope, target_rope=target_rope, key_renorm=key_renorm,
    )


def run_on_prefix(decode_model: Any, tail_tokens: Any, prefix_cache: tuple, *,
                  capture_attention: bool = False) -> BoundaryResult:
    """B runs ``tail_tokens`` [1, T] on a prefix cache (native or bridged). ``prefix_cache`` (a tuple) is NOT modified
    (the DynamicCache concatenates into new tensors), so it can be reused for the next tail."""

    tail = tail_tokens.to(model_device(decode_model))
    if capture_attention:
        with AttentionCapture(decode_model) as captured:
            output = decode_boundary(decode_model, tail, prefix_cache)
        attentions = list(captured)
    else:
        output = decode_boundary(decode_model, tail, prefix_cache)
        attentions = None
    return BoundaryResult(
        logits=output.logits[:, -1, :].detach(),
        cache=_detached_legacy(output.past_key_values),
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
