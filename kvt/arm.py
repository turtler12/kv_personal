"""The (prefill, decode) arm abstraction: produce boundary logits + decode-model cache.

Generalizes B->B (native target), A->A (native source), and A->B (mapped/direct bridge)
into one clean path. Each arm yields a BoundaryResult that the scorers consume
identically, so eval/latency/fan-out never branch on bridge type.

Cleaned from the research `_boundary_variants`; the prefix/boundary split and the
cross-device cache move are preserved verbatim (load-bearing for correct positions).
"""

from __future__ import annotations

import os
import queue
import threading
import time

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Literal

from .cache_adapter import to_legacy_cache
from .decode import _torch, decode_boundary, model_device
from .device import (
    DeviceBridgedRopeAdapter,
    cache_to_device,
    source_cache_rope_for_device,
    target_cache_rope_for_device,
)
from .map_fused import fused_enabled, map_cache
from .mapper import nearest_layer_copy

Bridge = Literal["mapped", "direct"]


def _maybe_phase(timer: Any | None, name: str) -> Any:
    """A PhaseTimer phase when a timer is supplied, else a no-op context."""
    return timer.phase(name) if timer is not None else nullcontext()



@dataclass(frozen=True, slots=True)
class BoundaryResult:
    logits: Any  # next-token logits after the full prompt, shape [1, vocab]
    cache: tuple  # legacy KV cache covering the full prompt, on the decode model
    attentions: list[Any] | None = None


@dataclass(frozen=True, slots=True)
class PipelinedCacheResult:
    """Result of :func:`pipelined_bridged_prefix_cache`.

    ``timings_ms`` separates end-to-end latency from summed GPU work.  Source and
    mapping work may overlap, so their sum is intentionally allowed to exceed
    ``pipeline_total``.
    """

    cache: tuple
    timings_ms: dict[str, float]
    used_pipeline: bool
    fallback_reason: str | None = None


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


def _prefill_output(model: Any, tokens: Any) -> Any:
    """Prefill once, or in bounded chunks when ``KVT_PREFILL_CHUNK`` is set.

    A one-shot million-token forward needs a very large attention workspace even
    when the final KV cache itself fits. StaticCache plus explicit cache positions
    keeps the KV allocation fixed while bounding that workspace by the chunk size.
    """

    torch = _torch()
    tokens = tokens.to(model_device(model))
    chunk = int(os.environ.get("KVT_PREFILL_CHUNK", "0") or 0)
    if chunk <= 0 or tokens.shape[1] <= chunk:
        return model(input_ids=tokens, use_cache=True, logits_to_keep=1)

    from transformers import StaticCache

    cache = StaticCache(config=model.config, max_cache_len=tokens.shape[1])
    output = None
    for start in range(0, tokens.shape[1], chunk):
        stop = min(start + chunk, tokens.shape[1])
        cache_position = torch.arange(start, stop, device=tokens.device)
        output = model(
            input_ids=tokens[:, start:stop],
            past_key_values=cache,
            cache_position=cache_position,
            use_cache=True,
            logits_to_keep=1,
        )
    assert output is not None
    return output


def run_native(model: Any, prompt_tokens: Any, *, capture_attention: bool = False) -> BoundaryResult:
    """Native arm (prefill == decode == model): full prefill of the prompt."""

    torch = _torch()
    tokens = prompt_tokens.to(model_device(model))
    if capture_attention:
        with AttentionCapture(model) as captured, torch.inference_mode():
            output = _prefill_output(model, tokens)
        attentions = list(captured)
    else:
        with torch.inference_mode():
            output = _prefill_output(model, tokens)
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
    timer: Any | None = None,
    prefix_token_ids: Any | None = None,
    source_embeddings: Any | None = None,
    positions: Any | None = None,
    non_blocking_transfer: bool = False,
) -> tuple:
    """Bridge a prefill-model (A) cache covering positions [0, L) into a decode-model (B)
    legacy cache on B's device. Split out of `run_bridged` so a context prefix can be
    prefilled + bridged ONCE and reused across every question that shares it.

    ``timer`` (a ``kvt.timing.PhaseTimer``) optionally accumulates per-phase wall time.
    The mapped bridge uses the PACKED fast path (``KVT_PACKED != "0"``, round 3 W-B):
    mapper weights are prepacked ONCE per (artifact, device, dtype), RoPE angles are
    computed once per bridge and reused for every strip/apply, and each source layer is
    stripped exactly once (the unpacked path restripped the same source layer for every
    target layer that selected it -- across devices when A and B live on different GPUs).
    Numerically equivalent to the unpacked path (tests/kvt/test_packed_bridge.py).
    """

    torch = _torch()
    source_device = model_device(prefill_model)
    target_device = model_device(decode_model)
    map_on_source = bridge == "mapped" and os.environ.get("KVT_MAP_ON_SOURCE") == "1"
    if map_on_source:
        from .mapper import normalise_cache_layers

        layers = normalise_cache_layers(source_cache)
        if not layers:
            raise ValueError("source_cache must contain at least one layer")
        if any(str(x.device) != str(source_device) for layer in layers for x in (layer.keys, layer.values)):
            raise ValueError("KVT_MAP_ON_SOURCE=1 requires the complete source cache on the source model device")
    else:
        with _maybe_phase(timer, "transfer"):
            if non_blocking_transfer:
                from .mapper import CacheLayer, normalise_cache_layers

                layers = tuple(
                    CacheLayer(
                        keys=layer.keys.to(target_device, non_blocking=True),
                        values=layer.values.to(target_device, non_blocking=True),
                    )
                    for layer in normalise_cache_layers(source_cache)
                )
            else:
                layers = cache_to_device(source_cache, target_device)
    source = tuple((layer.keys, layer.values) for layer in layers)
    out_dtype = source[0][0].dtype
    map_fp32 = bridge == "mapped" and os.environ.get("KVT_MAP_FP32") == "1"

    if bridge == "mapped":
        if getattr(artifact, "has_embedding_residual", False) and source_embeddings is None:
            if prefix_token_ids is None:
                raise ValueError("embedding-conditioned mapper requires prefix_token_ids or source_embeddings")
            with torch.inference_mode():
                prefix_token_ids = torch.as_tensor(prefix_token_ids, dtype=torch.long, device=source_device)
                if prefix_token_ids.ndim == 1:
                    prefix_token_ids = prefix_token_ids.unsqueeze(0)
                source_embeddings = prefill_model.get_input_embeddings()(
                    prefix_token_ids).detach()
        mapping_device = source_device if map_on_source else target_device
        if source_embeddings is not None:
            source_embeddings = source_embeddings.to(mapping_device)
        if positions is None:
            positions = torch.arange(source[0][0].shape[2], device=mapping_device)
        else:
            positions = torch.as_tensor(positions, dtype=torch.long, device=mapping_device)
            if positions.ndim != 1 or positions.numel() != source[0][0].shape[2]:
                raise ValueError("positions must be one-dimensional and match the cache sequence length")
        if map_on_source:
            mapping_rope = source_rope
            mapping_target_rope = target_cache_rope_for_device(
                source_model=prefill_model, target_model=decode_model,
                source_rope=source_rope, target_rope=target_rope,
                source_device=str(source_device), target_device=str(target_device),
            )
            layer_devices = _decoder_layer_devices(decode_model)
        else:
            mapping_rope = source_cache_rope_for_device(
                source_model=prefill_model,
                target_model=decode_model,
                source_rope=source_rope,
                target_rope=target_rope,
                source_device=str(source_device),
                target_device=str(target_device),
            )
            mapping_target_rope = target_rope
            layer_devices = None
        # Apply order: the PACKED fast path (KVT_PACKED, default on; round 3 W-B), always used by
        # KVT_MAP_ON_SOURCE when eligible so outputs can stream, unless the artifact carries non-linear
        # (mlp) residuals / non-fast ropes. The legacy path still honors KVT_MAP_FUSED=1.
        packed = ((map_on_source or not fused_enabled()) and not getattr(artifact, "has_mlp", False)
                  and not getattr(artifact, "has_embedding_residual", False)
                  and os.environ.get("KVT_PACKED", "1") != "0" and _fast_path_ropes(
                      mapping_rope, None if key_renorm else mapping_target_rope, key_renorm=key_renorm))
        if packed:
            if map_on_source:
                out = _mapped_packed_streaming(
                    decode_model, artifact, source, positions,
                    mapping_rope=mapping_rope,
                    target_rope=None if key_renorm else mapping_target_rope,
                    timer=timer, map_dtype=torch.float32 if map_fp32 else out_dtype,
                    out_dtype=out_dtype,
                )
            else:
                out = _mapped_packed(
                    decode_model, artifact, source, positions,
                    mapping_rope=mapping_rope, target_rope=None if key_renorm else target_rope,
                    timer=timer, map_dtype=torch.float32 if map_fp32 else None, out_dtype=out_dtype,
                )
        else:
            if map_fp32:
                # diagnostic: apply the map (RoPE strip, linear maps, RoPE) in fp32 -- maps are TRAINED in fp32
                source = tuple((k.float(), v.float()) for k, v in source)
            with _maybe_phase(timer, "map"):
                mapped = map_cache(
                    source, artifact, positions=positions,
                    source_rope=mapping_rope, target_rope=None if key_renorm else mapping_target_rope,
                    layer_devices=layer_devices, source_embeddings=source_embeddings,
                )
                out = tuple((layer.keys, layer.values) for layer in mapped)
        if key_renorm:  # re-impose B's own k_norm invariant, then B's RoPE
            out = renorm_keys(decode_model, list(out), positions, target_rope)
        if head_norm_stats is not None:  # per-head RMS matching toward B's native manifold
            out = match_head_norms(out, head_norm_stats)
        with _maybe_phase(timer, "per_layer_moves"):
            return _per_layer_devices(decode_model, tuple((k.to(out_dtype), v.to(out_dtype)) for k, v in out))
    if bridge == "direct":
        copied = nearest_layer_copy(source, decode_model.config.num_hidden_layers)
        return _per_layer_devices(decode_model, tuple((layer.keys, layer.values) for layer in copied))
    raise ValueError(f"unknown bridge {bridge!r}")  # pragma: no cover - guarded by typing


_PACKED_RUNTIMES: dict[tuple[int, str, str], tuple[Any, Any]] = {}


def _packed_runtime(artifact: Any, device: Any, dtype: Any) -> Any:
    """The artifact's PackedLinearMapperRuntime, prepacked ONCE per (artifact, device, dtype)."""

    from .mapper import pack_linear_mapper

    key = (id(artifact), str(device), str(dtype))
    hit = _PACKED_RUNTIMES.get(key)
    if hit is not None and hit[0] is artifact:
        return hit[1]
    runtime = pack_linear_mapper(artifact, device=device, dtype=dtype)
    _PACKED_RUNTIMES[key] = (artifact, runtime)
    return runtime


def _fast_path_ropes(mapping_rope: Any, target_rope: Any, *, key_renorm: bool) -> bool:
    """The packed path needs direct cos/sin access on both rope adapters."""

    if key_renorm:  # renorm re-applies RoPE per layer itself; keep the validated slow path
        return False

    def ok(rope: Any) -> bool:
        if rope is None:
            return True
        inner = rope.rope if isinstance(rope, DeviceBridgedRopeAdapter) else rope
        return hasattr(inner, "_cos_sin")

    return ok(mapping_rope) and ok(target_rope)


def _adapter_cos_sin(rope: Any, keys: Any, positions: Any) -> tuple[Any, Any]:
    """cos/sin angles for ``positions`` at ``keys``' dtype, returned on ``keys``' device.

    For a DeviceBridgedRopeAdapter the angles are computed ONCE on the rope's own device and
    moved over (16 MB at 32k) instead of round-tripping the full cache for every strip call.
    Identical values to the per-call path (the rotary module is deterministic in its inputs).
    """

    torch = _torch()
    if isinstance(rope, DeviceBridgedRopeAdapter):
        probe = torch.zeros((keys.shape[0], 1, keys.shape[2], keys.shape[3]),
                            device=rope.rope_device, dtype=keys.dtype)
        cos, sin = rope.rope._cos_sin(probe, positions.to(rope.rope_device))
        return cos.to(keys.device), sin.to(keys.device)
    return rope._cos_sin(keys, positions)


def _mapped_packed(
    decode_model: Any,
    artifact: Any,
    source: tuple,
    positions: Any,
    *,
    mapping_rope: Any,
    target_rope: Any,
    timer: Any | None,
    map_dtype: Any | None = None,
    out_dtype: Any | None = None,
) -> tuple:
    """Packed mapped bridge: strip each source layer ONCE with precomputed angles, map with the
    device-resident packed runtime, re-apply B's RoPE with precomputed angles. Bitwise-equivalent
    to the unpacked path on one device (same elementwise ops, same einsum contraction).

    ``map_dtype`` (the KVT_MAP_FP32 diagnostic) switches to a STREAMING loop: keys are stripped
    in fp32 per source layer, each target layer is mapped + re-roped in fp32 and immediately cast
    to ``out_dtype`` ON ITS DECODER LAYER'S DEVICE. A monolithic fp32 cache (source + 80 mapped
    layers) at 32k is ~36 GB and OOMs next to a 72B shard; streaming keeps the fp32 footprint to
    the stripped keys plus one transient layer. Same arithmetic as the unpacked fp32 path."""

    from .mapper import CacheLayer, map_source_cache_to_target_cache_packed
    from .rope import apply_rope, invert_rope

    keys0 = source[0][0]
    if map_dtype is not None and map_dtype != keys0.dtype:
        return _mapped_packed_streaming(
            decode_model, artifact, source, positions, mapping_rope=mapping_rope,
            target_rope=target_rope, timer=timer, map_dtype=map_dtype,
            out_dtype=out_dtype if out_dtype is not None else keys0.dtype,
        )
    runtime = _packed_runtime(artifact, keys0.device, keys0.dtype)
    with _maybe_phase(timer, "strip"):
        cos_s, sin_s = _adapter_cos_sin(mapping_rope, keys0, positions)
        stripped = tuple(
            CacheLayer(keys=invert_rope(k, cos_s, sin_s), values=v) for k, v in source
        )
    with _maybe_phase(timer, "map"):
        mapped = map_source_cache_to_target_cache_packed(
            stripped, runtime, positions=positions, source_rope=None, target_rope=None,
        )
    if target_rope is None:
        return tuple((layer.keys, layer.values) for layer in mapped)
    with _maybe_phase(timer, "reapply"):
        cos_t, sin_t = _adapter_cos_sin(target_rope, mapped[0].keys, positions)
        return tuple((apply_rope(layer.keys, cos_t, sin_t), layer.values) for layer in mapped)


def _mapped_packed_streaming(
    decode_model: Any,
    artifact: Any,
    source: tuple,
    positions: Any,
    *,
    mapping_rope: Any,
    target_rope: Any,
    timer: Any | None,
    map_dtype: Any,
    out_dtype: Any,
) -> tuple:
    """fp32-diagnostic packed bridge with bounded memory (see `_mapped_packed`)."""

    from .mapper import _apply_packed_map, _concat, _flatten_heads
    from .rope import apply_rope, invert_rope

    keys0 = source[0][0]
    runtime = _packed_runtime(artifact, keys0.device, map_dtype)
    with _maybe_phase(timer, "strip"):
        # cos/sin computed at map_dtype (what the unpacked fp32 path sees from fp32 keys)
        cos_s, sin_s = _adapter_cos_sin(mapping_rope, keys0.to(map_dtype), positions)
    decode_layers = decode_model.model.layers
    out: list[tuple[Any, Any]] = []
    with _maybe_phase(timer, "map"):
        cos_t = sin_t = None
        for lm in runtime.layer_maps:
            # At 1M tokens, retaining flattened copies for every source layer can duplicate the
            # complete source cache. Gather only this target's selected layers and release them
            # before the next target. Keys and values are also staged separately to cap scratch.
            key_parts = [
                _flatten_heads(invert_rope(source[s][0].to(map_dtype), cos_s, sin_s)).contiguous()
                for s in lm.source_layers
            ]
            features = _concat(key_parts, axis=-1)
            del key_parts
            keys = _apply_packed_map(
                features, lm.key_head_weights, lm.key_x_means, lm.key_y_means,
                target_kv_heads=lm.target_kv_heads, head_dim=lm.head_dim,
                x_shared=lm.key_x_shared,
            )
            del features
            value_parts = [
                _flatten_heads(source[s][1]).contiguous().to(map_dtype)
                for s in lm.source_layers
            ]
            value_features = _concat(value_parts, axis=-1)
            del value_parts
            values = _apply_packed_map(
                value_features, lm.value_head_weights, lm.value_x_means, lm.value_y_means,
                target_kv_heads=lm.target_kv_heads, head_dim=lm.head_dim,
                x_shared=lm.value_x_shared,
            )
            del value_features
            if target_rope is not None:
                if cos_t is None:
                    cos_t, sin_t = _adapter_cos_sin(target_rope, keys, positions)
                keys = apply_rope(keys, cos_t, sin_t)
            device = next(decode_layers[lm.target_layer].parameters()).device
            out.append((keys.to(device=device, dtype=out_dtype),
                        values.to(device=device, dtype=out_dtype)))
    return tuple(out)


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


def _decoder_layer_devices(decode_model: Any) -> tuple[Any, ...]:
    """Decoder layer destinations in target-layer order."""

    return tuple(next(layer.parameters()).device for layer in decode_model.model.layers)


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
        output = _prefill_output(model, prefix_tokens)
    return _detached_legacy(output.past_key_values)


def _pipeline_unsupported_reason(
    prefill_model: Any,
    decode_model: Any,
    artifact: Any,
    *,
    bridge: Bridge,
    key_renorm: bool,
    head_norm_stats: Any | None,
) -> str | None:
    """Return why the overlap path cannot preserve current bridge semantics."""

    if bridge != "mapped":
        return "only the mapped bridge supports pipelining"
    torch = _torch()
    source_device = model_device(prefill_model)
    target_device = model_device(decode_model)
    if not torch.cuda.is_available() or source_device.type != "cuda" or target_device.type != "cuda":
        return "pipeline requires CUDA source and target devices"
    if str(source_device) == str(target_device):
        return "source and target must be on different CUDA devices"
    if os.environ.get("KVT_MAP_ON_SOURCE") == "1":
        return "KVT_MAP_ON_SOURCE is incompatible with cross-device overlap"
    if key_renorm:
        return "key renormalization is not chunk-pipeline safe"
    if head_norm_stats is not None:
        return "head norm matching requires whole-cache statistics"
    return None


def _assemble_cache_chunks(chunks: list[tuple[int, tuple]]) -> tuple:
    """Concatenate mapped chunks in absolute token order into a legacy cache."""

    if not chunks:
        raise ValueError("at least one mapped cache chunk is required")
    torch = _torch()
    ordered = sorted(chunks, key=lambda item: item[0])
    layer_count = len(ordered[0][1])
    if any(len(cache) != layer_count for _, cache in ordered):
        raise ValueError("mapped chunks have inconsistent layer counts")
    return tuple(
        (
            torch.cat([cache[layer][0] for _, cache in ordered], dim=2),
            torch.cat([cache[layer][1] for _, cache in ordered], dim=2),
        )
        for layer in range(layer_count)
    )


def _store_cache_chunk(
    destination: list[tuple[Any, Any]] | None,
    chunk: tuple,
    *,
    start: int,
    stop: int,
    total_length: int,
) -> list[tuple[Any, Any]]:
    """Write one mapped chunk into its absolute slice of a preallocated cache."""

    if stop - start != chunk[0][0].shape[2]:
        raise ValueError("chunk bounds must match its sequence length")
    if destination is None:
        destination = []
        for keys, values in chunk:
            key_shape = (*keys.shape[:2], total_length, keys.shape[3])
            value_shape = (*values.shape[:2], total_length, values.shape[3])
            destination.append((keys.new_empty(key_shape), values.new_empty(value_shape)))
    if len(destination) != len(chunk):
        raise ValueError("mapped chunks have inconsistent layer counts")
    for (out_keys, out_values), (keys, values) in zip(destination, chunk):
        out_keys[:, :, start:stop].copy_(keys)
        out_values[:, :, start:stop].copy_(values)
    return destination


def _chunk_bounds(length: int, chunk_size: int) -> tuple[tuple[int, int], ...]:
    """Absolute half-open token ranges used by both prefill and mapping."""

    if length < 0 or chunk_size <= 0:
        raise ValueError("length must be non-negative and chunk_size must be positive")
    return tuple((start, min(start + chunk_size, length)) for start in range(0, length, chunk_size))


def _serial_pipelined_fallback(
    prefill_model: Any,
    decode_model: Any,
    artifact: Any,
    prefix_tokens: Any,
    *,
    bridge: Bridge,
    source_rope: Any,
    target_rope: Any,
    key_renorm: bool,
    head_norm_stats: Any | None,
    reason: str,
) -> PipelinedCacheResult:
    start = time.perf_counter()
    prefill_start = time.perf_counter()
    source_cache = native_prefix_cache(prefill_model, prefix_tokens)
    prefill_ms = (time.perf_counter() - prefill_start) * 1e3
    map_start = time.perf_counter()
    cache = bridge_cache(
        prefill_model, decode_model, artifact, source_cache,
        bridge=bridge, source_rope=source_rope, target_rope=target_rope,
        key_renorm=key_renorm, head_norm_stats=head_norm_stats,
        prefix_token_ids=prefix_tokens,
    )
    map_ms = (time.perf_counter() - map_start) * 1e3
    return PipelinedCacheResult(
        cache=cache,
        timings_ms={
            "pipeline_total": (time.perf_counter() - start) * 1e3,
            "source_prefill_work": prefill_ms,
            "mapping_work": map_ms,
            "final_assembly": 0.0,
        },
        used_pipeline=False,
        fallback_reason=reason,
    )


def pipelined_bridged_prefix_cache(
    prefill_model: Any,
    decode_model: Any,
    artifact: Any,
    prefix_tokens: Any,
    *,
    bridge: Bridge = "mapped",
    source_rope: Any,
    target_rope: Any,
    chunk_size: int,
    enabled: bool = False,
    overlap: bool = True,
    max_in_flight: int = 2,
    fallback: bool = True,
    key_renorm: bool = False,
    head_norm_stats: Any | None = None,
) -> PipelinedCacheResult:
    """Prefill A in chunks while mapping completed chunks on B's GPU.

    This is deliberately opt-in.  With ``enabled=False`` it executes the existing
    monolithic serial path.  With ``enabled=True, overlap=False`` it runs the same
    chunked prefill and chunk mapping schedule serially, providing a matched control
    for ``overlap=True``.  Each source forward receives absolute ``cache_position``
    values, and each mapped chunk receives the same absolute positions for RoPE strip
    and reapplication.  A bounded queue limits retained source chunks when overlapped.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if max_in_flight <= 0:
        raise ValueError("max_in_flight must be positive")
    reason = "pipeline not enabled" if not enabled else _pipeline_unsupported_reason(
        prefill_model, decode_model, artifact, bridge=bridge, key_renorm=key_renorm,
        head_norm_stats=head_norm_stats,
    )
    if reason is not None:
        if not fallback:
            raise ValueError(reason)
        return _serial_pipelined_fallback(
            prefill_model, decode_model, artifact, prefix_tokens,
            bridge=bridge, source_rope=source_rope, target_rope=target_rope,
            key_renorm=key_renorm, head_norm_stats=head_norm_stats, reason=reason,
        )

    torch = _torch()
    from transformers import StaticCache

    tokens = prefix_tokens.to(model_device(prefill_model))
    length = int(tokens.shape[1])
    if length == 0:
        raise ValueError("prefix_tokens must contain at least one token")
    source_device = model_device(prefill_model)
    target_device = model_device(decode_model)
    work: queue.Queue[Any] = queue.Queue(maxsize=max_in_flight)
    sentinel = object()
    stopped = threading.Event()
    assembled_layers: list[tuple[Any, Any]] | None = None
    errors: list[BaseException] = []
    source_events: list[tuple[Any, Any]] = []
    map_events: list[tuple[Any, Any]] = []
    assembly_events: list[tuple[Any, Any]] = []
    target_stream = torch.cuda.Stream(device=target_device)
    total_start = time.perf_counter()

    def put(item: Any) -> None:
        while not stopped.is_set():
            try:
                work.put(item, timeout=0.05)
                return
            except queue.Full:
                continue
        if errors:
            raise errors[0]

    def consume_item(item: Any) -> None:
        nonlocal assembled_layers
        start, stop, source_chunk, source_embeddings, ready = item
        with torch.cuda.device(target_device), torch.cuda.stream(target_stream):
            target_stream.wait_event(ready)
            map_start = torch.cuda.Event(enable_timing=True)
            map_stop = torch.cuda.Event(enable_timing=True)
            map_start.record(target_stream)
            positions = torch.arange(start, stop, device=target_device)
            mapped = bridge_cache(
                prefill_model, decode_model, artifact, source_chunk,
                bridge="mapped", source_rope=source_rope, target_rope=target_rope,
                positions=positions, source_embeddings=source_embeddings,
                non_blocking_transfer=True,
            )
            map_stop.record(target_stream)
        map_events.append((map_start, map_stop))
        assembly_start = torch.cuda.Event(enable_timing=True)
        assembly_stop = torch.cuda.Event(enable_timing=True)
        with torch.cuda.device(target_device), torch.cuda.stream(target_stream):
            assembly_start.record(target_stream)
            assembled_layers = _store_cache_chunk(
                assembled_layers, mapped, start=start, stop=stop, total_length=length
            )
            assembly_stop.record(target_stream)
        assembly_events.append((assembly_start, assembly_stop))

    def consume() -> None:
        try:
            while True:
                item = work.get()
                if item is sentinel:
                    return
                consume_item(item)
        except BaseException as exc:
            errors.append(exc)
            stopped.set()

    consumer = None
    if overlap:
        consumer = threading.Thread(target=consume, name="kvt-map-consumer", daemon=True)
        consumer.start()
    cache: Any = StaticCache(config=prefill_model.config, max_cache_len=length)
    try:
        with torch.inference_mode(), torch.cuda.device(source_device):
            source_stream = torch.cuda.current_stream(source_device)
            for start, stop in _chunk_bounds(length, chunk_size):
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record(source_stream)
                output = prefill_model(
                    input_ids=tokens[:, start:stop], past_key_values=cache,
                    cache_position=torch.arange(start, stop, device=source_device),
                    use_cache=True, logits_to_keep=1,
                )
                cache = output.past_key_values
                legacy = _detached_legacy(cache)
                source_chunk = tuple(
                    (keys[:, :, start:stop].clone(), values[:, :, start:stop].clone())
                    for keys, values in legacy
                )
                source_embeddings = None
                if getattr(artifact, "has_embedding_residual", False):
                    source_embeddings = prefill_model.get_input_embeddings()(tokens[:, start:stop]).detach().clone()
                end.record(source_stream)
                source_events.append((begin, end))
                item = (start, stop, source_chunk, source_embeddings, end)
                if overlap:
                    put(item)
                else:
                    consume_item(item)
                    target_stream.synchronize()
        if overlap:
            put(sentinel)
            assert consumer is not None
            consumer.join()
        if errors:
            raise errors[0]
        target_stream.synchronize()
        torch.cuda.synchronize(source_device)
        for device in dict.fromkeys(str(device) for device in _decoder_layer_devices(decode_model)):
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)
        if assembled_layers is None:
            raise RuntimeError("pipeline produced no mapped cache chunks")
        assembled = tuple(assembled_layers)
    except BaseException:
        stopped.set()
        if consumer is not None:
            try:
                work.put_nowait(sentinel)
            except queue.Full:
                pass
            consumer.join(timeout=1.0)
        raise

    return PipelinedCacheResult(
        cache=assembled,
        timings_ms={
            "pipeline_total": (time.perf_counter() - total_start) * 1e3,
            "source_prefill_work": sum(a.elapsed_time(b) for a, b in source_events),
            "mapping_work": sum(a.elapsed_time(b) for a, b in map_events),
            "final_assembly": sum(a.elapsed_time(b) for a, b in assembly_events),
        },
        used_pipeline=overlap,
    )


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
    timer: Any | None = None,
) -> tuple:
    """A (prefill model) prefills ``prefix_tokens`` [1, L]; its cache is bridged into B's space (`bridge_cache`).
    The result depends only on the prefix tokens, so a document's bridged cache serves every question on it."""

    torch = _torch()
    with _maybe_phase(timer, "A_prefill"), torch.inference_mode():
        # Only the cache is used from A's prefill -> keep 1 logit row (a 15k-token prefix
        # would otherwise materialize ~4.6 GB of full-vocab logits).
        source_output = _prefill_output(prefill_model, prefix_tokens)
    return bridge_cache(
        prefill_model, decode_model, artifact, source_output.past_key_values,
        bridge=bridge, source_rope=source_rope, target_rope=target_rope, key_renorm=key_renorm,
        timer=timer, prefix_token_ids=prefix_tokens,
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
