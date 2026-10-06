"""Production Qwen cache-translator checkpoint loader.

The mapper consumes post-RoPE Hugging Face K/V pairs, removes the source
model's actual rotary embedding, runs a folded BF16 translator in target-layer
chunks, then reapplies the target model's actual RoPE on each target layer
device. Language-model weights never enter the mapper checkpoint.
"""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "research") not in sys.path:
    sys.path.insert(0, str(_ROOT / "research"))

from router.research.real_kv_transfer.cross_family_multigpu import (  # noqa: E402
    _capture_content_to_device,
    _head_dim,
    _validate_target_cache_layout,
)
from router.research.real_kv_transfer.cross_family_optimized import (  # noqa: E402
    build_cache_batched,
    fold_mapper,
)
from router.research.real_kv_transfer.cross_family_prefill import (  # noqa: E402
    CacheTranslator,
    pairs,
)


SCHEMA = "onetriangle.qwen-cache-translator.v1"
_REQUIRED_METADATA = {
    "schema",
    "source_model_id",
    "source_revision",
    "target_model_id",
    "target_revision",
    "source_layers",
    "source_width",
    "target_layers",
    "target_width",
    "rank",
}


class LoadedMapper:
    """Strict, inference-only wrapper for one learned source-to-target edge."""

    def __init__(
        self,
        path: str | Path,
        source_model: Any,
        target_model: Any,
        device: str | torch.device = "cuda:1",
        *,
        source_identity: tuple[str, str],
        target_identity: tuple[str, str],
        layer_chunk_size: int = 8,
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError("mapper checkpoint must contain an object")
        state_dict = payload.get("state_dict")
        metadata = payload.get("metadata")
        if not isinstance(state_dict, dict) or not isinstance(metadata, dict):
            raise ValueError(
                "mapper checkpoint requires state_dict and metadata objects"
            )
        self.metadata = _validate_metadata(
            metadata,
            source_model,
            target_model,
            source_identity=source_identity,
            target_identity=target_identity,
        )
        if layer_chunk_size <= 0:
            raise ValueError("layer_chunk_size must be positive")
        self.device = torch.device(device)
        self.source_model = source_model
        self.target_model = target_model
        base = CacheTranslator(
            self.metadata["source_layers"],
            self.metadata["source_width"],
            self.metadata["target_layers"],
            self.metadata["target_width"],
            self.metadata["rank"],
        )
        base.load_state_dict(state_dict, strict=True)
        base.to(self.device).eval()
        self.mapper = fold_mapper(
            base, torch.bfloat16, layer_chunk_size=layer_chunk_size
        ).eval()
        del base
        self.digest = sha256_file(self.path)
        expected_digest = self.metadata.get("checkpoint_sha256")
        if expected_digest is not None and expected_digest != self.digest:
            raise ValueError("mapper checkpoint SHA-256 does not match metadata")

    @torch.inference_mode()
    def map(self, source_cache: Any) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Translate legacy pairs or DynamicCache into target-layer K/V pairs."""

        source_pairs = tuple(pairs(source_cache))
        if len(source_pairs) != self.metadata["source_layers"]:
            raise ValueError("source cache layer count does not match mapper metadata")
        if not source_pairs:
            raise ValueError("source cache must not be empty")
        expected_heads = int(self.source_model.config.num_key_value_heads)
        expected_dim = _head_dim(self.source_model.config)
        lengths = {int(key.shape[-2]) for key, _ in source_pairs}
        if len(lengths) != 1:
            raise ValueError("source cache layers have inconsistent sequence lengths")
        for key, value in source_pairs:
            if key.ndim != 4 or key.shape != value.shape:
                raise ValueError(
                    "source cache must contain matching rank-four K/V tensors"
                )
            if key.shape[0] != 1:
                raise ValueError("learned mapper currently supports batch size one")
            if key.shape[1] != expected_heads or key.shape[-1] != expected_dim:
                raise ValueError("source cache geometry does not match source model")

        content = _capture_content_to_device(
            source_pairs, self.source_model, self.device
        )
        if content.shape[-1] != self.metadata["source_width"]:
            raise ValueError(
                "captured source content width does not match mapper metadata"
            )
        prediction = self.mapper(content)
        cache = build_cache_batched(
            prediction,
            self.target_model,
            normalize_keys=bool(self.metadata.get("normalize_keys", False)),
            batch_size=1,
            layer_chunk_size=int(self.mapper.layer_chunk_size),
        )
        return tuple((key, value) for key, value in pairs(cache))


def _validate_metadata(
    raw: Mapping[str, Any],
    source_model: Any,
    target_model: Any,
    *,
    source_identity: tuple[str, str],
    target_identity: tuple[str, str],
) -> dict[str, Any]:
    missing = sorted(_REQUIRED_METADATA - set(raw))
    if missing:
        raise ValueError(f"mapper metadata is missing fields: {missing}")
    if raw["schema"] != SCHEMA:
        raise ValueError(f"unsupported mapper schema: {raw['schema']!r}")
    for prefix, actual, expected in (
        ("source", source_identity, (raw["source_model_id"], raw["source_revision"])),
        ("target", target_identity, (raw["target_model_id"], raw["target_revision"])),
    ):
        if actual != expected:
            raise ValueError(
                f"{prefix} checkpoint identity mismatch: configured {actual}, mapper {expected}"
            )

    source_geometry = _geometry(source_model)
    target_geometry = _geometry(target_model)
    claimed_source = (int(raw["source_layers"]), int(raw["source_width"]))
    claimed_target = (int(raw["target_layers"]), int(raw["target_width"]))
    if claimed_source != source_geometry:
        raise ValueError(
            f"source geometry mismatch: model {source_geometry}, mapper {claimed_source}"
        )
    if claimed_target != target_geometry:
        raise ValueError(
            f"target geometry mismatch: model {target_geometry}, mapper {claimed_target}"
        )
    rank = int(raw["rank"])
    if rank <= 0:
        raise ValueError("mapper rank must be positive")
    if raw.get("inference_dtype", "bfloat16") not in {"bfloat16", "bf16"}:
        raise ValueError("mapper inference_dtype must be bfloat16")
    if "training_dtype" in raw and (
        not isinstance(raw["training_dtype"], str) or not raw["training_dtype"]
    ):
        raise ValueError("mapper training_dtype must be a non-empty string")
    _validate_qwen_source(source_model)
    _validate_target_cache_layout(target_model)
    result = dict(raw)
    result.update(
        source_layers=claimed_source[0],
        source_width=claimed_source[1],
        target_layers=claimed_target[0],
        target_width=claimed_target[1],
        rank=rank,
    )
    return result


def _geometry(model: Any) -> tuple[int, int]:
    config = model.config
    return (
        int(config.num_hidden_layers),
        2 * int(config.num_key_value_heads) * _head_dim(config),
    )


def _validate_qwen_source(model: Any) -> None:
    config = model.config
    if getattr(config, "model_type", None) not in {"qwen2", "qwen3"}:
        raise ValueError("source model must use Qwen2 or Qwen3 cache geometry")
    if float(getattr(config, "partial_rotary_factor", 1.0) or 1.0) != 1.0:
        raise ValueError("source partial rotary embeddings are unsupported")


def checkpoint_metadata(**values: Any) -> dict[str, Any]:
    """Build canonical checkpoint metadata for the trainer."""

    return {
        "schema": SCHEMA,
        "training_dtype": "float32",
        "inference_dtype": "bfloat16",
        **values,
    }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = ["LoadedMapper", "SCHEMA", "checkpoint_metadata", "sha256_file"]
