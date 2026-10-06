"""Mathematical core for real KV-transfer experiments.

The package intentionally imports no heavy optional dependencies at module import time.
Functions that need PyTorch import it lazily when called.
"""

from __future__ import annotations

from .artifacts import (
    verify_checksum_manifest,
    write_artifact_json,
    write_checksum_manifest,
)
from .cache_capture import (
    CacheLayer,
    CaptureSpec,
    load_cache_safetensors,
    normalise_cache_layers,
    shard_cache_safetensors,
    strip_rope_from_cache,
)
from .mapper import (
    PackedLinearMapperRuntime,
    load_mapper_artifact,
    map_source_cache_to_target_cache,
    map_source_cache_to_target_cache_packed,
    pack_linear_mapper,
)
from .ultravox_transfer import (
    LoadedRuntime,
    SOURCE_CHECKPOINT,
    TARGET_CHECKPOINT,
    audio_prefill,
    convert_to_target_cache,
    greedy_rollout,
    language_model_rotary_adapter,
    load_ultravox_checkpoint,
)

__all__ = [
    "CacheLayer",
    "CaptureSpec",
    "LoadedRuntime",
    "PackedLinearMapperRuntime",
    "SOURCE_CHECKPOINT",
    "TARGET_CHECKPOINT",
    "audio_prefill",
    "convert_to_target_cache",
    "greedy_rollout",
    "language_model_rotary_adapter",
    "load_cache_safetensors",
    "load_mapper_artifact",
    "load_ultravox_checkpoint",
    "map_source_cache_to_target_cache",
    "map_source_cache_to_target_cache_packed",
    "normalise_cache_layers",
    "pack_linear_mapper",
    "shard_cache_safetensors",
    "strip_rope_from_cache",
    "verify_checksum_manifest",
    "write_artifact_json",
    "write_checksum_manifest",
    "__version__",
]

__version__ = "0.1.0"
