"""Strict, research-scoped cache communication for the four-model mesh."""

from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import asdict, is_dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor

try:
    from .mesh_adapter import DirectedAdapter, map_content
    from .mesh_alignment_fast import sparse_alignment_plan
    from .mesh_architectures import cache_pairs, cache_to_content, content_to_cache, geometry
    from .mesh_rendering import alignment_plan
except ImportError:  # pragma: no cover - standalone module loading
    from mesh_adapter import DirectedAdapter, map_content
    from mesh_alignment_fast import sparse_alignment_plan
    from mesh_architectures import cache_pairs, cache_to_content, content_to_cache, geometry
    from mesh_rendering import alignment_plan


SCHEMA_VERSION = "four-model-cache-message/v1"
CHANNEL_KINDS = {"learned_cache", "approved_learned_latent"}
ALIGNMENT_BACKENDS = ("reference", "sparse")
_TOP_LEVEL_KEYS = {"schema_version", "prefix_tokens", "tensor_dtype", "layers", "metadata"}
_METADATA_KEYS = {
    "source_alias",
    "current_alias",
    "path",
    "identities",
    "geometries",
    "mapper_hashes",
    "channel_kinds",
    "research_only",
    "context_sha256",
    "manifest_sha256",
    "certification",
}
_PROHIBITED_KEYS = {
    "raw_text",
    "text",
    "token_ids",
    "input_ids",
    "prefix_ids",
    "document",
    "question",
    "answer",
    "gold",
}


def _digest(value: Any) -> str:
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    except (TypeError, ValueError) as exc:
        raise ValueError("manifest and metadata must be JSON serializable") from exc
    return hashlib.sha256(encoded).hexdigest()


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def _manifest_models(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    models = manifest.get("models")
    if not isinstance(models, dict) or len(models) != 4 or any(
        not isinstance(alias, str) or not alias for alias in models
    ):
        raise ValueError("manifest must contain exactly four named models")
    model_types: set[str] = set()
    identities: set[str] = set()
    for alias, model in models.items():
        if not isinstance(model, dict):
            raise ValueError(f"manifest model {alias} must be an object")
        identity, model_type = model.get("identity"), model.get("model_type")
        if not isinstance(identity, str) or not isinstance(model_type, str) or not model_type:
            raise ValueError(f"manifest model {alias} requires identity and model_type")
        try:
            repository, revision = identity.rsplit("@", 1)
        except ValueError as exc:
            raise ValueError(f"manifest model {alias} identity must be canonical repo@revision") from exc
        if (
            not repository
            or "/" not in repository
            or len(revision) not in {40, 64}
            or any(character not in "0123456789abcdef" for character in revision.lower())
            or ("repo" in model and model["repo"] != repository)
            or ("revision" in model and model["revision"] != revision)
        ):
            raise ValueError(f"manifest model {alias} identity must be canonical repo@revision")
        model_types.add(model_type)
        identities.add(identity)
    if len(model_types) != 4 or len(identities) != 4:
        raise ValueError("manifest models must have four distinct types and identities")
    if manifest.get("maximum_hops") != 2:
        raise ValueError("mesh manifest maximum_hops must be exactly 2")
    return models


def _geometry_json(value: Any) -> dict[str, Any]:
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    if not isinstance(value, dict):
        raise ValueError("semantic geometries must be JSON objects")
    # Round-trip strips subclasses and proves that tensor/token content is absent.
    try:
        result = json.loads(json.dumps(value, sort_keys=True))
    except (TypeError, ValueError) as exc:
        raise ValueError("semantic geometries must be JSON serializable") from exc
    if not isinstance(result, dict):
        raise ValueError("semantic geometries must be objects")
    return result


def _reject_content_leaks(value: Any) -> None:
    if isinstance(value, dict):
        forbidden = _PROHIBITED_KEYS & set(value)
        if forbidden:
            raise ValueError(f"cache message contains prohibited content fields: {sorted(forbidden)}")
        for nested in value.values():
            _reject_content_leaks(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            _reject_content_leaks(nested)


def _validate_semantic_geometry(value: Any, alias: str) -> None:
    if not isinstance(value, dict) or value.get("schema_version") != "mesh-render-geometry/v1":
        raise ValueError(f"cache message has invalid semantic geometry for {alias}")
    token_count, regions = value.get("token_count"), value.get("regions")
    if (
        isinstance(token_count, bool)
        or not isinstance(token_count, int)
        or token_count <= 0
        or not isinstance(regions, list)
        or not regions
    ):
        raise ValueError(f"cache message has invalid semantic geometry for {alias}")
    names: set[str] = set()
    for region in regions:
        if not isinstance(region, dict) or region.get("kind") not in {"semantic", "wrapper"}:
            raise ValueError(f"cache message has invalid semantic geometry for {alias}")
        name = region.get("name")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError(f"cache message has invalid semantic geometry for {alias}")
        names.add(name)
        for collection in ("token_pieces", "added_points"):
            entries = region.get(collection)
            if not isinstance(entries, list):
                raise ValueError(f"cache message has invalid semantic geometry for {alias}")
            for entry in entries:
                token = entry.get("token") if isinstance(entry, dict) else None
                if isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < token_count:
                    raise ValueError(f"cache message has invalid semantic geometry for {alias}")


def _cpu_layers(cache: Any) -> tuple[tuple[Tensor, Tensor], ...]:
    layers = cache_pairs(cache)
    result: list[tuple[Tensor, Tensor]] = []
    reference_shape: tuple[int, ...] | None = None
    reference_dtype: torch.dtype | None = None
    for index, (key, value) in enumerate(layers):
        if key.shape != value.shape or key.ndim != 4 or int(key.shape[0]) != 1:
            raise ValueError(f"cache layer {index} must have matching batch-one rank-four tensors")
        if not key.is_floating_point() or key.dtype != value.dtype:
            raise ValueError(f"cache layer {index} must use one floating dtype")
        if not bool(torch.isfinite(key).all()) or not bool(torch.isfinite(value).all()):
            raise ValueError(f"cache layer {index} contains non-finite values")
        shape = tuple(int(dimension) for dimension in key.shape)
        if min(shape) <= 0:
            raise ValueError(f"cache layer {index} has an empty dimension")
        if reference_shape is None:
            reference_shape, reference_dtype = shape, key.dtype
        elif shape != reference_shape or key.dtype != reference_dtype:
            raise ValueError("cache layers must have uniform shape and dtype")
        result.append(
            (key.detach().cpu().contiguous(), value.detach().cpu().contiguous())
        )
    return tuple(result)


def cache_digest(message: dict[str, Any]) -> str:
    """Hash ordered cache values together with exact dtype and shape metadata."""

    layers = _validate_layers(message)
    result = hashlib.sha256()
    for layer_index, pair in enumerate(layers):
        for kind, tensor in zip(("key", "value"), pair, strict=True):
            contiguous = tensor.detach().cpu().contiguous()
            result.update(
                f"{layer_index}:{kind}:{contiguous.dtype}:{tuple(contiguous.shape)}".encode()
            )
            result.update(contiguous.view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def _route_id(path: list[str]) -> str:
    if len(path) == 2:
        return f"direct:{path[0]}->{path[1]}"
    if len(path) == 3 and path[0] == path[-1]:
        return f"roundtrip:{path[0]}->{path[1]}->{path[2]}"
    if len(path) == 3:
        return f"two_hop:{path[0]}->{path[1]}->{path[2]}"
    raise ValueError("only one-hop and two-hop routes are supported")


def _validate_layers(
    message: dict[str, Any], codec: Any | None = None
) -> tuple[tuple[Tensor, Tensor], ...]:
    raw = message.get("layers")
    if not isinstance(raw, (tuple, list)) or not raw:
        raise ValueError("message layers must be a non-empty sequence")
    if any(not isinstance(item, (tuple, list)) or len(item) != 2 for item in raw):
        raise ValueError("message layers must contain key/value tensor pairs")
    layers = tuple((item[0], item[1]) for item in raw)
    prefix_tokens = message.get("prefix_tokens")
    if isinstance(prefix_tokens, bool) or not isinstance(prefix_tokens, int) or prefix_tokens <= 0:
        raise ValueError("message prefix_tokens must be a positive integer")
    dtype: torch.dtype | None = None
    shape: tuple[int, ...] | None = None
    for index, (key, value) in enumerate(layers):
        if not isinstance(key, Tensor) or not isinstance(value, Tensor):
            raise ValueError(f"message layer {index} values must be tensors")
        if key.ndim != 4 or key.shape != value.shape or int(key.shape[0]) != 1:
            raise ValueError(f"message layer {index} has invalid cache geometry")
        observed = tuple(int(dimension) for dimension in key.shape)
        if observed[2] != prefix_tokens or min(observed) <= 0:
            raise ValueError(f"message layer {index} prefix or dimensions are invalid")
        if not key.is_floating_point() or key.dtype != value.dtype:
            raise ValueError(f"message layer {index} dtype is invalid")
        if not bool(torch.isfinite(key).all()) or not bool(torch.isfinite(value).all()):
            raise ValueError(f"message layer {index} contains non-finite values")
        if key.device.type != "cpu" or value.device.type != "cpu":
            raise ValueError("message tensors must be on CPU")
        if key.requires_grad or value.requires_grad or not key.is_contiguous() or not value.is_contiguous():
            raise ValueError("message tensors must be detached and contiguous")
        if shape is None:
            shape, dtype = observed, key.dtype
        elif shape != observed or dtype != key.dtype:
            raise ValueError("message layers must have uniform shape and dtype")
    assert shape is not None and dtype is not None
    if message.get("tensor_dtype") != str(dtype):
        raise ValueError("message tensor_dtype does not match its tensors")
    if codec is not None:
        spec = geometry(codec)
        observed_geometry = (len(layers), shape[1], shape[3])
        if observed_geometry != (spec.layers, spec.kv_heads, spec.head_dim):
            raise ValueError("message cache geometry does not match current codec")
        codec_dtype = getattr(codec, "dtype", None)
        if isinstance(codec_dtype, torch.dtype) and dtype != codec_dtype:
            raise ValueError("message cache dtype does not match current codec")
    return layers


def _validate_message(
    message: dict[str, Any], manifest: dict[str, Any], codec: Any | None = None
) -> dict[str, Any]:
    if not isinstance(message, dict) or set(message) != _TOP_LEVEL_KEYS:
        raise ValueError("cache message does not match the fixed top-level schema")
    if message.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported cache message schema")
    models = _manifest_models(manifest)
    aliases = tuple(models)
    metadata = message.get("metadata")
    if not isinstance(metadata, dict) or set(metadata) != _METADATA_KEYS:
        raise ValueError("cache message metadata does not match the fixed schema")
    _reject_content_leaks(metadata)
    if metadata["manifest_sha256"] != _digest(manifest):
        raise ValueError("cache message is bound to a different manifest")
    identities = metadata["identities"]
    expected_identities = {alias: models[alias]["identity"] for alias in aliases}
    if identities != expected_identities:
        raise ValueError("cache message roster identities differ from the manifest")
    geometries = metadata["geometries"]
    if not isinstance(geometries, dict) or set(geometries) != set(aliases):
        raise ValueError("cache message must bind semantic geometry for the full roster")
    for alias in aliases:
        _validate_semantic_geometry(geometries[alias], alias)
    path = metadata["path"]
    if (
        not isinstance(path, list)
        or not 1 <= len(path) <= 3
        or any(alias not in aliases for alias in path)
        or any(left == right for left, right in zip(path, path[1:]))
    ):
        raise ValueError("cache message path is invalid or exceeds maximum_hops=2")
    if metadata["source_alias"] != path[0] or metadata["current_alias"] != path[-1]:
        raise ValueError("cache message source/current aliases disagree with its path")
    hop_count = len(path) - 1
    mapper_hashes, channel_kinds = metadata["mapper_hashes"], metadata["channel_kinds"]
    if (
        not isinstance(mapper_hashes, list)
        or len(mapper_hashes) != hop_count
        or any(not _is_sha256(value) for value in mapper_hashes)
    ):
        raise ValueError("cache message adapter hash chain is invalid")
    if (
        not isinstance(channel_kinds, list)
        or len(channel_kinds) != hop_count
        or any(value not in CHANNEL_KINDS for value in channel_kinds)
    ):
        raise ValueError("cache message channel kinds are invalid")
    if metadata["research_only"] is not True or not _is_sha256(metadata["context_sha256"]):
        raise ValueError("cache message must be research-only and context-bound")
    certificate = metadata["certification"]
    if certificate is not None:
        if hop_count == 0:
            raise ValueError("an origin message cannot carry a route certificate")
        _, certified_kind = _certificate(
            certificate,
            manifest_sha256=metadata["manifest_sha256"],
            path=path,
            adapter_hashes=mapper_hashes,
            research=False,
        )
        if certified_kind != channel_kinds[-1]:
            raise ValueError("certificate channel_kind differs from the message")
    _validate_layers(message, codec)
    return metadata


def make_message(
    cache: Any,
    origin: str,
    geometries: dict[str, Any],
    manifest: dict[str, Any],
    context_sha256: str,
) -> dict[str, Any]:
    """Create a source-native, research-only message without prompt content."""

    models = _manifest_models(manifest)
    if origin not in models:
        raise ValueError("origin is not in the frozen roster")
    aliases = tuple(models)
    if set(geometries) != set(aliases):
        raise ValueError("geometries must cover the complete frozen roster")
    if not _is_sha256(context_sha256):
        raise ValueError("context_sha256 must be a SHA-256 digest")
    layers = _cpu_layers(cache)
    prefix_tokens = int(layers[0][0].shape[2])
    metadata = {
        "source_alias": origin,
        "current_alias": origin,
        "path": [origin],
        "identities": {alias: models[alias]["identity"] for alias in aliases},
        "geometries": {alias: _geometry_json(geometries[alias]) for alias in aliases},
        "mapper_hashes": [],
        "channel_kinds": [],
        "research_only": True,
        "context_sha256": context_sha256,
        "manifest_sha256": _digest(manifest),
        "certification": None,
    }
    _reject_content_leaks(metadata)
    message = {
        "schema_version": SCHEMA_VERSION,
        "prefix_tokens": prefix_tokens,
        "tensor_dtype": str(layers[0][0].dtype),
        "layers": layers,
        "metadata": metadata,
    }
    _validate_message(message, manifest)
    return message


def _certificate(
    certification: dict[str, Any] | None,
    *,
    manifest_sha256: str,
    path: list[str],
    adapter_hashes: list[str],
    research: bool,
) -> tuple[dict[str, Any] | None, str]:
    if research:
        if certification is not None and not isinstance(certification, dict):
            raise ValueError("certification must be an object when supplied")
        # Research execution is never allowed to persist a certification claim.
        return None, "learned_cache"
    if not isinstance(certification, dict):
        raise PermissionError("uncertified routes are disabled; pass research=True for experiments")
    route_id = _route_id(path)
    required = {
        "qualified": True,
        "passed": True,
        "manifest_sha256": manifest_sha256,
        "route_id": route_id,
        "path": path,
        "adapter_hash_chain": adapter_hashes,
        "native_fallback": False,
    }
    for field, expected in required.items():
        if certification.get(field) != expected:
            raise PermissionError(f"route certificate field {field} does not match the transfer")
    if certification.get("outcome", "pass") != "pass":
        raise PermissionError("only a passing qualified certificate can enable a route")
    channel_kind = certification.get("channel_kind", "learned_cache")
    if channel_kind not in CHANNEL_KINDS:
        raise PermissionError("certificate channel_kind is not approved")
    try:
        normalized = json.loads(json.dumps(certification, sort_keys=True))
    except (TypeError, ValueError) as exc:
        raise ValueError("certification must be JSON serializable") from exc
    return normalized, str(channel_kind)


def cache_from_message(
    message: dict[str, Any], codec: Any, device: torch.device | str
) -> Any:
    """Restore the current native DynamicCache without any original prompt text."""

    _validate_layers(message, codec)
    destination = torch.device(device)
    dynamic_cache = __import__("transformers").DynamicCache()
    for layer_index, (key, value) in enumerate(message["layers"]):
        dynamic_cache.update(key.to(destination), value.to(destination), layer_index)
    return dynamic_cache


def transfer_message(
    message: dict[str, Any],
    target: str,
    adapter: DirectedAdapter,
    source_codec: Any,
    target_codec: Any,
    adapter_sha256: str,
    manifest: dict[str, Any],
    certification: dict[str, Any] | None = None,
    research: bool = False,
    alignment_backend: str = "reference",
) -> dict[str, Any]:
    """Translate one native cache hop and return a real target-native cache message."""

    if alignment_backend not in ALIGNMENT_BACKENDS:
        raise ValueError(f"alignment_backend must be one of {ALIGNMENT_BACKENDS}")
    if alignment_backend == "sparse" and not research:
        raise PermissionError(
            "sparse alignment construction is research-only until separately qualified"
        )
    metadata = _validate_message(message, manifest, source_codec)
    if target not in _manifest_models(manifest) or target == metadata["current_alias"]:
        raise ValueError("target must be a different member of the frozen roster")
    if not _is_sha256(adapter_sha256):
        raise ValueError("adapter_sha256 must be a SHA-256 digest")
    path = [*metadata["path"], target]
    if len(path) - 1 > int(manifest["maximum_hops"]):
        raise ValueError("transfer exceeds maximum_hops=2")
    mapper_hashes = [*metadata["mapper_hashes"], adapter_sha256]
    certificate, channel_kind = _certificate(
        certification,
        manifest_sha256=metadata["manifest_sha256"],
        path=path,
        adapter_hashes=mapper_hashes,
        research=research,
    )
    source_spec, target_spec = geometry(source_codec), geometry(target_codec)
    expected_dimensions = {
        "source_layers": source_spec.layers,
        "source_width": 2 * source_spec.kv_heads * source_spec.head_dim,
        "target_layers": target_spec.layers,
        "target_width": 2 * target_spec.kv_heads * target_spec.head_dim,
    }
    if any(adapter.dimensions[key] != value for key, value in expected_dimensions.items()):
        raise ValueError("adapter dimensions do not match source/target cache geometries")
    try:
        adapter_device = next(adapter.parameters()).device
    except StopIteration as exc:  # pragma: no cover - DirectedAdapter always has parameters
        raise ValueError("adapter has no parameters") from exc
    source_cache = cache_from_message(message, source_codec, adapter_device)
    source_content = cache_to_content(source_cache, source_codec)
    plan_builder = alignment_plan if alignment_backend == "reference" else sparse_alignment_plan
    plan = plan_builder(
        metadata["geometries"][metadata["current_alias"]],
        metadata["geometries"][target],
        device=adapter_device,
    )
    with torch.no_grad():
        target_content = map_content(adapter, source_content, plan)
    if not bool(torch.isfinite(target_content).all()):
        raise ValueError("adapter produced non-finite target content")
    target_cache = content_to_cache(target_content, target_codec)
    layers = _cpu_layers(target_cache)
    new_metadata = {
        **metadata,
        "current_alias": target,
        "path": path,
        "mapper_hashes": mapper_hashes,
        "channel_kinds": [*metadata["channel_kinds"], channel_kind],
        "certification": certificate,
    }
    result = {
        "schema_version": SCHEMA_VERSION,
        "prefix_tokens": int(layers[0][0].shape[2]),
        "tensor_dtype": str(layers[0][0].dtype),
        "layers": layers,
        "metadata": new_metadata,
    }
    _validate_message(result, manifest, target_codec)
    return result


def save_message(message: dict[str, Any], path: str | Path) -> Path:
    """Atomically serialize a fixed-schema message of CPU tensors and metadata."""

    if not isinstance(message, dict) or set(message) != _TOP_LEVEL_KEYS:
        raise ValueError("cache message does not match the fixed schema")
    metadata = message.get("metadata")
    if not isinstance(metadata, dict) or set(metadata) != _METADATA_KEYS:
        raise ValueError("cache message metadata does not match the fixed schema")
    _reject_content_leaks(metadata)
    _validate_layers(message)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(message, temporary)
    temporary.replace(destination)
    return destination


def load_message(path: str | Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Load with ``weights_only=True`` and validate the manifest-bound schema."""

    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(f"cannot load cache message: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("serialized cache message must be an object")
    _validate_message(payload, manifest)
    return payload


def make_codec(
    model_config: Any, dtype: torch.dtype | str, device: torch.device | str = "cpu"
) -> Any:
    """Construct only the architecture's RoPE codec, without loading LM weights."""

    from transformers import (
        GraniteConfig,
        LlamaConfig,
        Olmo2Config,
        Phi3Config,
        Qwen3Config,
        StableLmConfig,
    )
    from transformers.models.granite.modeling_granite import GraniteRotaryEmbedding
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
    from transformers.models.olmo2.modeling_olmo2 import Olmo2RotaryEmbedding
    from transformers.models.phi3.modeling_phi3 import Phi3RotaryEmbedding
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    from transformers.models.stablelm.modeling_stablelm import StableLmRotaryEmbedding

    if isinstance(model_config, dict):
        model_type = model_config.get("model_type")
        config_classes = {
            "granite": GraniteConfig,
            "llama": LlamaConfig,
            "olmo2": Olmo2Config,
            "qwen3": Qwen3Config,
            "phi3": Phi3Config,
            "stablelm": StableLmConfig,
        }
        if model_type not in config_classes:
            raise ValueError("unsupported codec model_type")
        model_config = config_classes[model_type](**model_config)
    model_type = getattr(model_config, "model_type", None)
    rotary_classes = {
        "granite": GraniteRotaryEmbedding,
        "llama": LlamaRotaryEmbedding,
        "olmo2": Olmo2RotaryEmbedding,
        "qwen3": Qwen3RotaryEmbedding,
        "phi3": Phi3RotaryEmbedding,
        "stablelm": StableLmRotaryEmbedding,
    }
    if model_type not in rotary_classes:
        raise ValueError("unsupported codec model_type")
    resolved_dtype: Any = getattr(torch, dtype, None) if isinstance(dtype, str) else dtype
    if not isinstance(resolved_dtype, torch.dtype) or not torch.empty(
        (), dtype=resolved_dtype
    ).is_floating_point():
        raise ValueError("codec dtype must be a floating torch dtype")
    destination = torch.device(device)
    rotary = rotary_classes[model_type](model_config, device=destination).to(destination)
    return SimpleNamespace(
        config=model_config,
        model=SimpleNamespace(rotary_emb=rotary),
        dtype=resolved_dtype,
    )


__all__ = [
    "SCHEMA_VERSION",
    "cache_digest",
    "cache_from_message",
    "load_message",
    "make_codec",
    "make_message",
    "save_message",
    "transfer_message",
]
