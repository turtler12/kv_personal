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
import json
import shutil
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

from .cache_adapter import create_dynamic_cache, slice_cache, to_legacy_cache


@dataclass(frozen=True, slots=True)
class Checkpoint:
    model_id: str
    revision: str


# Revisions are intentionally explicit and immutable. Replace them only after
# validating a new campaign, rather than silently following a moving branch.
SOURCE_CHECKPOINT = Checkpoint(
    "fixie-ai/ultravox-v0_5-llama-3_3-70b",
    "adbc4202680235e7d9b7666a5a6de3e666c36eec",
)
TARGET_CHECKPOINT = Checkpoint(
    "fixie-ai/ultravox-v0_5-llama-3_1-8b",
    "94aa77f70ca548e669ea61f737e159b2fddbb7f7",
)
SOURCE_LAYERS = 80
TARGET_LAYERS = 32
KV_HEADS = 8
HEAD_DIM = 128

_ORIGINAL_FROM_PRETRAINED = """    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        global FROM_PRETRAINED_KWARGS
        FROM_PRETRAINED_KWARGS = {
            k: v for k, v in kwargs.items() if k in SHARED_PRETRAINED_KWARGS
        }
        model = super().from_pretrained(*args, **kwargs)
        FROM_PRETRAINED_KWARGS = {}
        return model
"""

_NESTED_DEVICE_MAP_FROM_PRETRAINED = """    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        global FROM_PRETRAINED_KWARGS
        FROM_PRETRAINED_KWARGS = {
            k: v for k, v in kwargs.items() if k in SHARED_PRETRAINED_KWARGS
        }
        # Dispatch the nested language model exactly once. Forwarding device_map
        # to the outer wrapper as well installs conflicting Accelerate hooks.
        outer_kwargs = dict(kwargs)
        nested_device_map = outer_kwargs.pop("device_map", None)
        outer_kwargs.pop("max_memory", None)
        model = super().from_pretrained(*args, **outer_kwargs)
        FROM_PRETRAINED_KWARGS = {}
        if nested_device_map is not None:
            first_device = next(model.language_model.parameters()).device
            model.audio_tower.to(first_device)
            model.multi_modal_projector.to(first_device)
        return model
"""

_NESTED_QUANTIZATION_FROM_PRETRAINED = """    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        global FROM_PRETRAINED_KWARGS
        FROM_PRETRAINED_KWARGS = {
            k: v for k, v in kwargs.items() if k in SHARED_PRETRAINED_KWARGS
        }
        # Quantize the nested language model, not the outer multimodal wrapper.
        # Ultravox v0.5 does not include quantization_config in its shared allowlist.
        outer_kwargs = dict(kwargs)
        nested_quantization = outer_kwargs.pop("quantization_config", None)
        if nested_quantization is not None:
            FROM_PRETRAINED_KWARGS["quantization_config"] = nested_quantization
        model = super().from_pretrained(*args, **outer_kwargs)
        FROM_PRETRAINED_KWARGS = {}
        return model
"""


@dataclass(frozen=True, slots=True)
class LoadedRuntime:
    source_model: Any
    target_model: Any
    processor: Any
    target_tokenizer: Any | None = None


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    """One independently loaded Ultravox checkpoint.

    Keeping this separate from ``LoadedRuntime`` lets callers prefill with the
    70B source, release it, and only then load the 8B target.
    """

    role: str
    checkpoint: Checkpoint
    model: Any
    processor: Any
    wrapper_path: Path
    patched_wrapper_path: Path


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


def materialize_patched_wrapper_config(
    wrapper_path: str | Path,
    backbone_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    patch_nested_device_map: bool = False,
    patch_nested_quantization: bool = False,
) -> Path:
    """Copy an Ultravox wrapper snapshot and pin its dynamic text model locally.

    The downloaded snapshot is never edited.  The returned directory owns a
    copied ``config.json`` whose ``text_model_id`` points at ``backbone_path``.
    """

    source = Path(wrapper_path).expanduser().resolve()
    config_path = source / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Ultravox wrapper config not found: {config_path}")
    destination = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else Path(tempfile.mkdtemp(prefix="ultravox-wrapper-"))
    )
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"patched wrapper destination is not empty: {destination}")
    shutil.copytree(source, destination, dirs_exist_ok=True)
    copied_config = destination / "config.json"
    config = json.loads(copied_config.read_text())
    config["text_model_id"] = str(Path(backbone_path).expanduser().resolve())
    copied_config.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    if patch_nested_device_map:
        patch_ultravox_nested_device_map(destination)
    if patch_nested_quantization:
        patch_ultravox_nested_quantization(destination)
    return destination


def patch_ultravox_nested_device_map(wrapper_path: str | Path) -> Path:
    """Patch v0.5 remote code so a sharded Llama is dispatched only once.

    Ultravox v0.5 forwards ``device_map`` both to its nested Llama loader and to
    the outer ``PreTrainedModel`` loader. On a multi-GPU 70B load this creates
    overlapping Accelerate hooks. The replacement is fail-closed and only
    accepts the exact pinned wrapper method or its already-patched form.
    """

    model_path = Path(wrapper_path).expanduser().resolve() / "ultravox_model.py"
    if not model_path.is_file():
        raise FileNotFoundError(f"Ultravox remote-code file not found: {model_path}")
    source = model_path.read_text()
    if _NESTED_DEVICE_MAP_FROM_PRETRAINED in source:
        return model_path
    occurrences = source.count(_ORIGINAL_FROM_PRETRAINED)
    if occurrences != 1:
        raise ValueError(
            "pinned Ultravox from_pretrained implementation did not match exactly; "
            f"found {occurrences} patchable methods"
        )
    model_path.write_text(
        source.replace(
            _ORIGINAL_FROM_PRETRAINED,
            _NESTED_DEVICE_MAP_FROM_PRETRAINED,
            1,
        )
    )
    return model_path


def patch_ultravox_nested_quantization(wrapper_path: str | Path) -> Path:
    """Forward quantization exclusively to the nested v0.5 language model.

    Applying ``quantization_config`` only to the outer remote-code loader leaves
    the separately loaded 70B Llama in BF16. Applying it to both loaders risks
    quantizing an already-quantized nested module. This fail-closed patch captures
    the option for ``_create_language_model`` and removes it from the outer load.
    """

    model_path = Path(wrapper_path).expanduser().resolve() / "ultravox_model.py"
    if not model_path.is_file():
        raise FileNotFoundError(f"Ultravox remote-code file not found: {model_path}")
    source = model_path.read_text()
    if _NESTED_QUANTIZATION_FROM_PRETRAINED in source:
        return model_path
    occurrences = source.count(_ORIGINAL_FROM_PRETRAINED)
    if occurrences != 1:
        raise ValueError(
            "pinned Ultravox from_pretrained implementation did not match exactly; "
            f"found {occurrences} patchable methods"
        )
    model_path.write_text(
        source.replace(
            _ORIGINAL_FROM_PRETRAINED,
            _NESTED_QUANTIZATION_FROM_PRETRAINED,
            1,
        )
    )
    return model_path


def load_ultravox_checkpoint(
    role: str,
    checkpoint: Checkpoint,
    wrapper_path_or_id: str | Path,
    *,
    local_patched_wrapper: str | Path | None = None,
    backbone_path: str | Path,
    device_map: Any = None,
    max_memory: Mapping[Any, Any] | None = None,
    torch_dtype: Any = "auto",
    attn_implementation: str | None = None,
    local_files_only: bool = False,
    low_cpu_mem_usage: bool | None = None,
    model_auto_class: Any | None = None,
    processor_auto_class: Any | None = None,
    snapshot_download: Callable[..., str] | None = None,
) -> LoadedCheckpoint:
    """Load exactly one pinned Ultravox wrapper for sequential source/target use."""

    if role not in {"source", "target"}:
        raise ValueError("role must be 'source' or 'target'")
    if checkpoint != (SOURCE_CHECKPOINT if role == "source" else TARGET_CHECKPOINT):
        raise ValueError(f"{role} checkpoint must use the pinned model id and revision")

    wrapper = Path(wrapper_path_or_id).expanduser()
    if not wrapper.is_dir():
        downloader = snapshot_download
        if downloader is None:
            downloader = import_module("huggingface_hub").snapshot_download
        wrapper = Path(downloader(repo_id=str(wrapper_path_or_id), revision=checkpoint.revision))
    wrapper = wrapper.resolve()
    patched = (
        Path(local_patched_wrapper).expanduser().resolve()
        if local_patched_wrapper is not None
        else materialize_patched_wrapper_config(wrapper, backbone_path)
    )

    transformers = None
    if model_auto_class is None or processor_auto_class is None:
        transformers = import_module("transformers")
    model_cls = model_auto_class or transformers.AutoModel
    processor_cls = processor_auto_class or transformers.AutoProcessor
    load_kwargs: dict[str, Any] = {"trust_remote_code": True, "torch_dtype": torch_dtype}
    if device_map is not None:
        load_kwargs["device_map"] = device_map
    if max_memory is not None:
        load_kwargs["max_memory"] = max_memory
    if attn_implementation is not None:
        load_kwargs["attn_implementation"] = attn_implementation
    if local_files_only:
        load_kwargs["local_files_only"] = True
    if low_cpu_mem_usage is not None:
        load_kwargs["low_cpu_mem_usage"] = low_cpu_mem_usage
    model = model_cls.from_pretrained(str(patched), **load_kwargs).eval()
    processor_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if local_files_only:
        processor_kwargs["local_files_only"] = True
    processor = processor_cls.from_pretrained(str(patched), **processor_kwargs)
    return LoadedCheckpoint(role, checkpoint, model, processor, wrapper, patched)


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
    source_rotary_adapter: Any | None = None,
    target_rotary_adapter: Any | None = None,
) -> Any:
    """Map source layers and materialize a target ``DynamicCache``."""

    if not callable(mapper):
        from .mapper import map_source_cache_to_target_cache

        mapped = map_source_cache_to_target_cache(
            source_cache,
            mapper,
            positions=positions,
            source_rope=source_rotary_adapter,
            target_rope=target_rotary_adapter,
        )
    else:
        mapped = mapper(source_cache)
    pairs = tuple((layer.keys, layer.values) if hasattr(layer, "keys") else (layer[0], layer[1]) for layer in mapped)
    if len(pairs) != TARGET_LAYERS:
        raise ValueError(f"mapped cache must contain {TARGET_LAYERS} target layers")
    return create_dynamic_cache(pairs)


def language_model_rotary_adapter(model: Any) -> Any:
    """Adapt Ultravox's nested Llama RoPE module to the mapper interface."""

    language_model = getattr(model, "language_model", None)
    llama_model = getattr(language_model, "model", None)
    rotary = getattr(llama_model, "rotary_emb", None)
    if rotary is None or not callable(rotary):
        raise ValueError(
            "model has no callable language_model.model.rotary_emb"
        )

    # The cache mapper expects ``strip_keys`` and ``apply_keys`` methods, not a
    # raw Transformers rotary module.  The existing adapter is equally valid
    # for Llama because both families use the same half-split RoPE convention.
    from .modeling import QwenRotaryAdapter

    return QwenRotaryAdapter(language_model)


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
