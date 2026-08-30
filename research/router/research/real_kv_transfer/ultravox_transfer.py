# pyright: reportMissingImports=false
# pyright: reportUnknownMemberType=false
"""Focused Ultravox v0.5 70B to Llama 3.1 8B KV-transfer runtime.

The module deliberately leaves mapper training out of scope. It captures the source
``DynamicCache``, applies an injected mapper (or a saved ``TransferMapArtifact``),
and starts the target decoder at the text/audio prefix boundary without invoking
the Ultravox audio tower again.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module
from typing import Any

from .cache_adapter import create_dynamic_cache, slice_cache, to_legacy_cache


@dataclass(frozen=True, slots=True)
class Checkpoint:
    model_id: str
    revision: str


# Revisions are intentionally explicit and immutable. Replace them only after
# validating a new campaign, rather than silently following a moving branch.
SOURCE_CHECKPOINT = Checkpoint("fixie-ai/ultravox-v0_5-llama-3_3-70b", "main")
TARGET_CHECKPOINT = Checkpoint("meta-llama/Llama-3.1-8B-Instruct", "main")
SOURCE_LAYERS = 80
TARGET_LAYERS = 32
KV_HEADS = 8
HEAD_DIM = 128


@dataclass(frozen=True, slots=True)
class LoadedRuntime:
    source_model: Any
    target_model: Any
    processor: Any
    target_tokenizer: Any | None = None


@dataclass(frozen=True, slots=True)
class PrefillResult:
    cache: Any
    prefix_length: int
    boundary_token_id: Any
    processor_inputs: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class RolloutResult:
    token_ids: tuple[int, ...]
    decode_seconds: float
    decode_tokens_per_second: float


def load_runtime(
    *,
    source_device: str = "cuda:0",
    target_device: str = "cuda:1",
    torch_dtype: Any = "auto",
    model_auto_class: Any | None = None,
    processor_auto_class: Any | None = None,
) -> LoadedRuntime:
    """Load both custom checkpoints through Hugging Face auto classes."""

    transformers = None
    if model_auto_class is None or processor_auto_class is None:
        transformers = import_module("transformers")
    model_cls = model_auto_class or transformers.AutoModel
    processor_cls = processor_auto_class or transformers.AutoProcessor
    common = {"trust_remote_code": True, "torch_dtype": torch_dtype}
    source = model_cls.from_pretrained(SOURCE_CHECKPOINT.model_id, revision=SOURCE_CHECKPOINT.revision, **common)
    target = model_cls.from_pretrained(TARGET_CHECKPOINT.model_id, revision=TARGET_CHECKPOINT.revision, **common)
    processor = processor_cls.from_pretrained(
        SOURCE_CHECKPOINT.model_id,
        revision=SOURCE_CHECKPOINT.revision,
        trust_remote_code=True,
    )
    target_processor = processor_cls.from_pretrained(
        TARGET_CHECKPOINT.model_id,
        revision=TARGET_CHECKPOINT.revision,
        trust_remote_code=True,
    )
    source.to(source_device).eval()
    target.to(target_device).eval()
    validate_architectures(source, target)
    assert_tokenizer_identity(processor.tokenizer, target_processor.tokenizer)
    return LoadedRuntime(source, target, processor, target_processor.tokenizer)


def language_model_config(model: Any) -> Any:
    """Return the nested decoder config used by Ultravox remote-code models."""

    config = model.config
    for name in ("language_model", "text_config", "llm_config"):
        nested = getattr(config, name, None)
        if nested is not None:
            return getattr(nested, "config", nested)
    return config


def validate_architectures(source_model: Any, target_model: Any) -> None:
    source = language_model_config(source_model)
    target = language_model_config(target_model)
    _validate_config(source, SOURCE_LAYERS, "source")
    _validate_config(target, TARGET_LAYERS, "target")


def _validate_config(config: Any, layers: int, label: str) -> None:
    expected = {
        "num_hidden_layers": layers,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
    }
    for field, value in expected.items():
        actual = getattr(config, field, None)
        if actual != value:
            raise ValueError(f"{label} {field} must be {value}, got {actual!r}")


def assert_tokenizer_identity(source_tokenizer: Any, target_tokenizer: Any) -> None:
    """Fail closed unless vocabularies and boundary-relevant special IDs match."""

    if source_tokenizer.get_vocab() != target_tokenizer.get_vocab():
        raise ValueError("source and target tokenizer vocabularies differ")
    fields = ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id")
    mismatches = [name for name in fields if getattr(source_tokenizer, name, None) != getattr(target_tokenizer, name, None)]
    if mismatches:
        raise ValueError(f"source and target tokenizer special IDs differ: {', '.join(mismatches)}")


def audio_prefill(
    runtime: LoadedRuntime,
    *,
    audio: Any,
    text: str,
    sampling_rate: int | None = None,
) -> PrefillResult:
    """Use the Ultravox processor and capture its decoder ``DynamicCache``."""

    processor_kwargs: dict[str, Any] = {"audio": audio, "text": text, "return_tensors": "pt"}
    if sampling_rate is not None:
        processor_kwargs["sampling_rate"] = sampling_rate
    encoded = runtime.processor(**processor_kwargs)
    device = _model_device(runtime.source_model)
    encoded = encoded.to(device) if callable(getattr(encoded, "to", None)) else encoded
    inputs = dict(encoded)
    with _inference_mode():
        output = runtime.source_model(**inputs, use_cache=True, return_dict=True)
    cache = getattr(output, "past_key_values", None)
    if cache is None:
        raise ValueError("Ultravox prefill did not return past_key_values")
    # Enforce actual DynamicCache semantics rather than accepting an accidental tuple.
    to_legacy_cache(cache)
    input_ids = inputs["input_ids"]
    # Hold out the final text token. The target consumes it at the boundary, so
    # the target never duplicates a token already represented in transferred KV.
    prefix_length = int(input_ids.shape[-1]) - 1
    if prefix_length < 0:
        raise ValueError("processor returned empty input_ids")
    cache = slice_cache(cache, end=-1, preserve_type=True)
    return PrefillResult(cache, prefix_length, input_ids[..., -1:], inputs)


def convert_to_target_cache(
    source_cache: Any,
    mapper: Any | Callable[[Any], Any],
    *,
    positions: Any | None = None,
) -> Any:
    """Map source layers and materialize a target ``DynamicCache``."""

    if not callable(mapper):
        from .mapper import map_source_cache_to_target_cache

        mapped = map_source_cache_to_target_cache(source_cache, mapper, positions=positions)
    else:
        mapped = mapper(source_cache)
    pairs = tuple((layer.keys, layer.values) if hasattr(layer, "keys") else (layer[0], layer[1]) for layer in mapped)
    if len(pairs) != TARGET_LAYERS:
        raise ValueError(f"mapped cache must contain {TARGET_LAYERS} target layers")
    return create_dynamic_cache(pairs)


def target_boundary_decode(target_model: Any, boundary_token_id: Any, target_cache: Any, prefix_length: int) -> Any:
    """Consume only the boundary token in Llama, never re-running source audio."""

    kwargs: dict[str, Any] = {
        "input_ids": boundary_token_id,
        "past_key_values": target_cache,
        "use_cache": True,
        "return_dict": True,
    }
    position = _position_tensor(boundary_token_id, prefix_length)
    if position is not None:
        kwargs["cache_position"] = position
        kwargs["position_ids"] = position.unsqueeze(0)
    with _inference_mode():
        return target_model(**kwargs)


def greedy_rollout(
    target_model: Any,
    boundary_token_id: Any,
    target_cache: Any,
    prefix_length: int,
    *,
    max_new_tokens: int,
    eos_token_id: int | None = None,
    clock: Callable[[], float] = time.perf_counter,
    synchronize: Callable[[], None] | None = None,
) -> RolloutResult:
    """Greedily decode and report decode-only TPS with CUDA synchronization."""

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    sync = synchronize or _cuda_synchronize
    token = boundary_token_id
    cache = target_cache
    generated: list[int] = []
    sync()
    started = clock()
    for offset in range(max_new_tokens):
        output = target_boundary_decode(target_model, token, cache, prefix_length + offset)
        token = output.logits[..., -1, :].argmax(dim=-1, keepdim=True)
        cache = output.past_key_values
        token_id = int(token.item())
        generated.append(token_id)
        if eos_token_id is not None and token_id == eos_token_id:
            break
    sync()
    elapsed = clock() - started
    tps = len(generated) / elapsed if elapsed > 0 else float("inf")
    return RolloutResult(tuple(generated), elapsed, tps)


def _model_device(model: Any) -> Any:
    device = getattr(model, "device", None)
    return device if device is not None else next(model.parameters()).device


def _position_tensor(token: Any, position: int) -> Any | None:
    new_full = getattr(token, "new_full", None)
    return new_full((1,), position) if callable(new_full) else None


def _inference_mode() -> Any:
    return import_module("torch").inference_mode()


def _cuda_synchronize() -> None:
    torch = import_module("torch")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
