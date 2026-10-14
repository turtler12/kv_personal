"""Per-instance, reversible fixed-token chunking for Transformers Qwen2 MLPs.

This public-runtime capacity fix changes only sequence batching through each
Qwen2MLP.  It does not change attention, cache, masks, RoPE, parameters, layer
placement, or the Qwen2MLP class globally.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
from types import MethodType
from typing import Any, Callable, Mapping, cast

import torch
from torch import nn
from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP


SCHEMA = "qwen2-mlp-fixed-sequence-chunking/v1"
TRANSFORMERS_VERSION = "4.57.3"
CORE_FORWARD_SHA256 = "03df2d7685cf8446594448cbd33ef676a2b088779d99d9803abe3bed2ec7ad9b"
CLASS_SOURCE_SHA256 = "b730c73312e802d9d8b7234a5bf789ee8b1737bd85909f6d910550f51fcedbbf"
DEFAULT_CHUNK_TOKENS = 1024
_MARKER = "_qwen_mlp_chunk_v1"
_ORIGINAL = "_qwen_mlp_chunk_original_forward_v1"
_WRAPPER = "_qwen_mlp_chunk_wrapper_v1"
_FORWARD_DISPATCH = "_qwen_mlp_chunk_forward_dispatch_v1"
_COUNTERS = "_qwen_mlp_chunk_counters_v1"


def _sha_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _source_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _callable_source_sha256(callable_: Callable[..., Any]) -> str:
    subject = getattr(callable_, "__func__", callable_)
    try:
        return _sha_text(inspect.getsource(subject))
    except (OSError, TypeError) as error:
        raise ValueError("Qwen2MLP forward source is not inspectable") from error


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _parameter_metadata(module: Qwen2MLP) -> dict[str, Any]:
    return {
        name: {
            "shape": list(parameter.shape),
            "dtype": str(parameter.dtype),
            "device": str(parameter.device),
            "requires_grad": parameter.requires_grad,
            "data_ptr": parameter.data_ptr(),
            "version": parameter._version,
        }
        for name, parameter in module.named_parameters()
    }


def _validate_core_installation() -> None:
    if importlib.metadata.version("transformers") != TRANSFORMERS_VERSION:
        raise ValueError("Qwen MLP chunking requires Transformers 4.57.3 exactly")
    if (
        _callable_source_sha256(Qwen2MLP.forward) != CORE_FORWARD_SHA256
        or _sha_text(inspect.getsource(Qwen2MLP)) != CLASS_SOURCE_SHA256
    ):
        raise ValueError("installed Qwen2MLP implementation differs from the admitted core")


def _validate_module_shape(module: Qwen2MLP) -> None:
    if (
        type(module) is not Qwen2MLP
        or not isinstance(module.hidden_size, int)
        or not isinstance(module.intermediate_size, int)
        or module.hidden_size <= 0
        or module.intermediate_size <= 0
        or not isinstance(module.gate_proj, nn.Linear)
        or not isinstance(module.up_proj, nn.Linear)
        or not isinstance(module.down_proj, nn.Linear)
        or module.gate_proj.bias is not None
        or module.up_proj.bias is not None
        or module.down_proj.bias is not None
        or tuple(module.gate_proj.weight.shape)
        != (module.intermediate_size, module.hidden_size)
        or tuple(module.up_proj.weight.shape)
        != (module.intermediate_size, module.hidden_size)
        or tuple(module.down_proj.weight.shape)
        != (module.hidden_size, module.intermediate_size)
    ):
        raise ValueError("Qwen2MLP parameter/module shape differs")
    parameters = tuple(module.parameters())
    if (
        len(parameters) != 3
        or len({parameter.device for parameter in parameters}) != 1
        or len({parameter.dtype for parameter in parameters}) != 1
    ):
        raise ValueError("Qwen2MLP parameter placement or dtype differs")


def _modules(model: nn.Module) -> list[Qwen2MLP]:
    modules = [module for module in model.modules() if type(module) is Qwen2MLP]
    if not modules:
        raise ValueError("model contains no exact Qwen2MLP instances")
    return modules


def _new_counters() -> dict[str, int]:
    return {
        "calls": 0,
        "delegated_short_calls": 0,
        "chunked_no_grad_calls": 0,
        "chunked_grad_calls": 0,
        "original_forward_calls": 0,
        "tokens": 0,
        "max_sequence_tokens": 0,
    }


def _make_wrapper(
    module: Qwen2MLP,
    original: Callable[[torch.Tensor], torch.Tensor],
    *,
    chunk_tokens: int,
) -> MethodType:
    def chunked_forward(_self: Qwen2MLP, x: torch.Tensor) -> torch.Tensor:
        _validate_module_shape(_self)
        if x.ndim != 3 or x.shape[-1] != _self.hidden_size or x.shape[-2] <= 0:
            raise ValueError("Qwen2MLP input must be nonempty [batch, sequence, hidden]")
        counters: dict[str, int] = getattr(_self, _COUNTERS)
        sequence_tokens = int(x.shape[-2])
        counters["calls"] += 1
        counters["tokens"] += sequence_tokens
        counters["max_sequence_tokens"] = max(
            counters["max_sequence_tokens"], sequence_tokens
        )
        if sequence_tokens <= chunk_tokens:
            counters["delegated_short_calls"] += 1
            counters["original_forward_calls"] += 1
            return original(x)
        chunks = range(0, sequence_tokens, chunk_tokens)
        grad_required = torch.is_grad_enabled() and (
            x.requires_grad or any(parameter.requires_grad for parameter in _self.parameters())
        )
        if grad_required:
            counters["chunked_grad_calls"] += 1
            outputs = []
            for start in chunks:
                counters["original_forward_calls"] += 1
                outputs.append(original(x[..., start : start + chunk_tokens, :]))
            return torch.cat(outputs, dim=-2)
        counters["chunked_no_grad_calls"] += 1
        first_end = min(chunk_tokens, sequence_tokens)
        counters["original_forward_calls"] += 1
        first = original(x[..., :first_end, :])
        if (
            first.ndim != 3
            or first.shape[:-2] != x.shape[:-2]
            or first.shape[-2] != first_end
            or first.shape[-1] != _self.hidden_size
        ):
            raise ValueError("Qwen2MLP original forward output shape differs")
        output = first.new_empty((*x.shape[:-2], sequence_tokens, _self.hidden_size))
        output[..., :first_end, :] = first
        del first
        for start in range(first_end, sequence_tokens, chunk_tokens):
            end = min(start + chunk_tokens, sequence_tokens)
            counters["original_forward_calls"] += 1
            chunk = original(x[..., start:end, :])
            if chunk.shape != output[..., start:end, :].shape:
                raise ValueError("Qwen2MLP original forward chunk shape differs")
            output[..., start:end, :] = chunk
            del chunk
        return output

    return MethodType(chunked_forward, module)


def install_qwen_mlp_chunking(
    model: nn.Module, *, chunk_tokens: int = DEFAULT_CHUNK_TOKENS
) -> dict[str, Any]:
    """Install fixed sequence chunking on every exact Qwen2MLP instance."""

    _validate_core_installation()
    if type(chunk_tokens) is not int or chunk_tokens != DEFAULT_CHUNK_TOKENS:
        raise ValueError("Qwen2MLP chunk size must be exactly 1024 tokens")
    modules = _modules(model)
    installed = [hasattr(module, _MARKER) for module in modules]
    if any(installed):
        if not all(installed):
            raise ValueError("mixed Qwen2MLP chunk installation is forbidden")
        raise ValueError("Qwen2MLP chunking is already installed")
    before = [_parameter_metadata(module) for module in modules]
    for index, module in enumerate(modules):
        _validate_module_shape(module)
        has_hook = hasattr(module, "_hf_hook") or hasattr(module, "_old_forward")
        if has_hook and not (
            hasattr(module, "_hf_hook") and hasattr(module, "_old_forward")
        ):
            raise ValueError("partial/unexpected Accelerate hook installation")
        target_attribute = "_old_forward" if has_hook else "forward"
        original_value = getattr(module, target_attribute)
        if (
            not callable(original_value)
            or getattr(original_value, "__func__", None) is not Qwen2MLP.forward
            or _callable_source_sha256(original_value) != CORE_FORWARD_SHA256
        ):
            raise ValueError("Qwen2MLP bound core forward differs")
        original = cast(Callable[[torch.Tensor], torch.Tensor], original_value)
        dispatch = module.forward if has_hook else None
        wrapper = _make_wrapper(module, original, chunk_tokens=chunk_tokens)
        setattr(module, _ORIGINAL, original)
        setattr(module, _WRAPPER, wrapper)
        setattr(module, _FORWARD_DISPATCH, dispatch)
        setattr(module, _COUNTERS, _new_counters())
        setattr(
            module,
            _MARKER,
            {
                "index": index,
                "chunk_tokens": chunk_tokens,
                "hooked": has_hook,
                "target_attribute": target_attribute,
                "core_forward_sha256": CORE_FORWARD_SHA256,
                "parameter_metadata_sha256": _digest(before[index]),
            },
        )
        setattr(module, target_attribute, wrapper)
        if has_hook:
            if module.forward is not dispatch:
                raise RuntimeError("Accelerate forward dispatcher changed during installation")
        if _parameter_metadata(module) != before[index]:
            raise RuntimeError("Qwen2MLP parameters changed during chunk installation")
    result = verify_qwen_mlp_chunking(model)
    if result["parameter_metadata_sha256"] != _digest(before):
        raise RuntimeError("Qwen2MLP parameter metadata changed")
    return result


def verify_qwen_mlp_chunking(model: nn.Module) -> dict[str, Any]:
    """Verify installation, source, shapes, placement, and hook dispatchers."""

    _validate_core_installation()
    modules = _modules(model)
    installed = [hasattr(module, _MARKER) for module in modules]
    if not any(installed):
        raise ValueError("Qwen2MLP chunking is not installed")
    if not all(installed):
        raise ValueError("mixed Qwen2MLP chunk installation is forbidden")
    hooked = 0
    metadata = []
    for index, module in enumerate(modules):
        _validate_module_shape(module)
        marker = getattr(module, _MARKER)
        wrapper = getattr(module, _WRAPPER, None)
        original = getattr(module, _ORIGINAL, None)
        dispatch = getattr(module, _FORWARD_DISPATCH, None)
        counters = getattr(module, _COUNTERS, None)
        if (
            not isinstance(marker, Mapping)
            or marker.get("index") != index
            or marker.get("chunk_tokens") != DEFAULT_CHUNK_TOKENS
            or marker.get("core_forward_sha256") != CORE_FORWARD_SHA256
            or marker.get("parameter_metadata_sha256") != _digest(_parameter_metadata(module))
            or not callable(wrapper)
            or not callable(original)
            or _callable_source_sha256(original) != CORE_FORWARD_SHA256
            or not isinstance(counters, dict)
            or set(counters) != set(_new_counters())
            or any(type(value) is not int or value < 0 for value in counters.values())
        ):
            raise ValueError("Qwen2MLP chunk installation metadata differs")
        target_attribute = marker.get("target_attribute")
        if target_attribute not in {"forward", "_old_forward"}:
            raise ValueError("Qwen2MLP chunk target differs")
        if getattr(module, target_attribute) is not wrapper:
            raise ValueError("Qwen2MLP installed wrapper was replaced")
        if marker.get("hooked") is True:
            hooked += 1
            if not hasattr(module, "_hf_hook") or module.forward is not dispatch:
                raise ValueError("Accelerate hook dispatcher changed")
        elif marker.get("hooked") is not False or dispatch is not None:
            raise ValueError("Qwen2MLP hook provenance differs")
        metadata.append(_parameter_metadata(module))
    return {
        "schema": SCHEMA,
        "status": "verified",
        "transformers_version": TRANSFORMERS_VERSION,
        "chunk_tokens": DEFAULT_CHUNK_TOKENS,
        "modules": len(modules),
        "hooked_modules": hooked,
        "core_forward_sha256": CORE_FORWARD_SHA256,
        "core_class_source_sha256": CLASS_SOURCE_SHA256,
        "installed_forward_sha256": _callable_source_sha256(getattr(modules[0], _WRAPPER)),
        "module_source_sha256": _source_sha256(),
        "parameter_metadata_sha256": _digest(metadata),
        "parameters_unchanged": True,
        "placement_unchanged": True,
        "class_patch_used": False,
        "gradient_long_sequence_mode": "chunk outputs concatenated to retain autograd",
        "no_grad_long_sequence_mode": "one full output preallocated; chunk outputs filled then released",
        "scientific_tuning": False,
        "public_runtime_memory_fix": True,
    }


def reset_qwen_mlp_chunk_counters(model: nn.Module) -> None:
    verify_qwen_mlp_chunking(model)
    for module in _modules(model):
        setattr(module, _COUNTERS, _new_counters())


def qwen_mlp_chunk_counters(model: nn.Module) -> dict[str, int]:
    verify_qwen_mlp_chunking(model)
    result = _new_counters()
    for module in _modules(model):
        counters = getattr(module, _COUNTERS)
        for name, value in counters.items():
            if name == "max_sequence_tokens":
                result[name] = max(result[name], value)
            else:
                result[name] += value
    return result


def remove_qwen_mlp_chunking(model: nn.Module) -> dict[str, Any]:
    """Restore every instance's exact pre-install bound forward."""

    verification = verify_qwen_mlp_chunking(model)
    modules = _modules(model)
    before = [_parameter_metadata(module) for module in modules]
    for module in modules:
        marker = getattr(module, _MARKER)
        target_attribute = marker["target_attribute"]
        original = getattr(module, _ORIGINAL)
        dispatch = getattr(module, _FORWARD_DISPATCH)
        setattr(module, target_attribute, original)
        if marker["hooked"] is True and module.forward is not dispatch:
            raise RuntimeError("Accelerate dispatcher changed during restoration")
        for attribute in (_MARKER, _ORIGINAL, _WRAPPER, _FORWARD_DISPATCH, _COUNTERS):
            delattr(module, attribute)
    after = [_parameter_metadata(module) for module in modules]
    if after != before:
        raise RuntimeError("Qwen2MLP parameters changed during restoration")
    return {
        "schema": SCHEMA,
        "status": "removed",
        "modules": len(modules),
        "hooked_modules": verification["hooked_modules"],
        "parameter_metadata_sha256": _digest(after),
        "parameters_unchanged": True,
        "class_patch_used": False,
    }
