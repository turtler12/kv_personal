"""CPU tensor, content, norm, and immutable cache utilities for the runtime."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Iterable, Sequence, cast

import torch
from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]


GIB = 1024**3
RESIDENT_COPY_LIMIT = 2 * GIB
SPOOL_LIMIT = 4 * GIB
SOURCE_IDENTITY = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
TARGET_IDENTITY = (
    "microsoft/Phi-3.5-mini-instruct@2fe192450127e6a83f7441aef6e3ca586c338b77"
)
DOMAIN_SPECS = {
    "source": (SOURCE_IDENTITY, 36, 2048),
    "mapped": (TARGET_IDENTITY, 32, 6144),
    "zero": (TARGET_IDENTITY, 32, 6144),
}
CONTENT_DERIVATION_METHODS = {
    "source": "source-prefill-content",
    "mapped": "adapter-map-content",
    "zero": "zero-source-adapter-map-content",
}
CACHE_DERIVATION_METHODS = {
    "split_native": "native-prefill-kv",
    "mapped": "mapped-content-to-cache",
    "source_zero": "zero-source-mapped-content-to-cache",
    "zero_target": "zero-target-content-to-cache",
}
HASH_CHUNK_BYTES = 1024 * 1024
SERIALIZATION_OVERHEAD_BYTES = 1024 * 1024


class RuntimeEvidenceError(ValueError):
    """Raised before invalid tensor evidence can be recorded or allocated."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dtype_nbytes(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def predict_nbytes(shape: Sequence[int], dtype: torch.dtype) -> int:
    if not shape or any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in shape
    ):
        raise RuntimeEvidenceError(
            "tensor shape must contain positive integer dimensions"
        )
    return math.prod(shape) * _dtype_nbytes(dtype)


def _check_budget(required: Iterable[int], limit: int, label: str) -> int:
    values = list(required)
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in values
    ):
        raise RuntimeEvidenceError(
            f"{label} byte estimates must be nonnegative integers"
        )
    if not isinstance(limit, int) or limit <= 0:
        raise RuntimeEvidenceError(f"{label} limit must be positive")
    total = sum(values)
    if total > limit:
        raise RuntimeEvidenceError(
            f"{label} budget exceeded before allocation: {total} > {limit}"
        )
    return total


def check_resident_budget(*required: int, limit: int = RESIDENT_COPY_LIMIT) -> int:
    return _check_budget(required, limit, "resident copy")


def check_spool_budget(*required: int, limit: int = SPOOL_LIMIT) -> int:
    return _check_budget(required, limit, "spool")


def _cpu_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.layout != torch.strided:
        raise RuntimeEvidenceError("only strided dense tensors are supported")
    return tensor.detach().to(device="cpu").contiguous()


def _cpu_clone(tensor: torch.Tensor) -> torch.Tensor:
    """Make one independent canonical CPU allocation without a second clone."""
    if tensor.layout != torch.strided:
        raise RuntimeEvidenceError("only strided dense tensors are supported")
    clone = torch.empty(tuple(tensor.shape), dtype=tensor.dtype, device="cpu")
    clone.copy_(tensor.detach())
    return clone


def _validate_finite(tensor: torch.Tensor, label: str) -> None:
    if not tensor.is_floating_point():
        raise RuntimeEvidenceError(f"{label} must be floating point")
    flat = tensor.reshape(-1)
    values_per_chunk = max(1, HASH_CHUNK_BYTES // tensor.element_size())
    for offset in range(0, flat.numel(), values_per_chunk):
        if not bool(torch.isfinite(flat[offset : offset + values_per_chunk]).all().item()):
            raise RuntimeEvidenceError(f"{label} contains nonfinite values")


def tensor_digest(tensor: torch.Tensor) -> str:
    cpu = _cpu_contiguous(tensor)
    _validate_finite(cpu, "tensor")
    header = {
        "dtype": str(cpu.dtype),
        "shape": list(cpu.shape),
    }
    digest = hashlib.sha256(_canonical_bytes(header))
    raw = memoryview(cast(Any, cpu.view(torch.uint8).numpy())).cast("B")
    for offset in range(0, len(raw), HASH_CHUNK_BYTES):
        digest.update(raw[offset : offset + HASH_CHUNK_BYTES])
    return digest.hexdigest()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_torch_save(path: Path, tensor: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(tensor, temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.link(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(_canonical_bytes(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _record_path(path: Path) -> Path:
    return path.with_name(path.name + ".json")


def save_content(
    path: str | Path,
    tensor: torch.Tensor,
    metadata: dict[str, Any],
    *,
    spool_limit: int = SPOOL_LIMIT,
    committed_bytes: int = 0,
) -> dict[str, Any]:
    destination = Path(path).resolve()
    sidecar = _record_path(destination)
    if destination.exists() or sidecar.exists():
        raise RuntimeEvidenceError("content artifact destination already exists")
    if tensor.ndim != 3:
        raise RuntimeEvidenceError(
            "content tensor must have [layer, token, width] shape"
        )
    if tensor.dtype != torch.float32:
        raise RuntimeEvidenceError("content tensor must be float32")
    provenance = _validate_content_metadata(metadata)
    predicted = predict_nbytes(list(tensor.shape), tensor.dtype)
    check_spool_budget(
        committed_bytes, predicted, SERIALIZATION_OVERHEAD_BYTES, limit=spool_limit
    )
    cpu = _cpu_contiguous(tensor)
    _validate_finite(cpu, "content tensor")
    try:
        _atomic_torch_save(destination, cpu)
        record = {
            "schema": "counterfactual-content-artifact/v2",
            "path": str(destination),
            "file_sha256": _file_digest(destination),
            "content_sha256": tensor_digest(cpu),
            "shape": list(cpu.shape),
            "dtype": str(cpu.dtype),
            "bytes": predicted,
            "serialized_bytes": destination.stat().st_size,
            "metadata": metadata,
            "provenance": provenance,
            "committed_bytes": 0,
        }
        while True:
            sidecar_bytes = len(_canonical_bytes(record)) + 1
            total = committed_bytes + record["serialized_bytes"] + sidecar_bytes
            if record["committed_bytes"] == total:
                break
            record["committed_bytes"] = total
        check_spool_budget(record["committed_bytes"], limit=spool_limit)
        _atomic_json(sidecar, record)
        return record
    except Exception:
        destination.unlink(missing_ok=True)
        sidecar.unlink(missing_ok=True)
        raise


def _is_hash(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_content_metadata(metadata: Any) -> dict[str, Any]:
    if not isinstance(metadata, dict):
        raise RuntimeEvidenceError("content metadata must be an object")
    domain = metadata.get("domain")
    if domain not in DOMAIN_SPECS:
        raise RuntimeEvidenceError("content metadata has unknown domain")
    required_strings = ("case_id", "variant", "model_identity", "geometry_sha256")
    if any(not isinstance(metadata.get(key), str) or not metadata[key] for key in required_strings):
        raise RuntimeEvidenceError("content metadata provenance strings are required")
    if metadata["variant"] not in {"original", "counterfactual"}:
        raise RuntimeEvidenceError("content metadata variant is invalid")
    model, _, _ = DOMAIN_SPECS[domain]
    if metadata["model_identity"] != model or not _is_hash(metadata["geometry_sha256"]):
        raise RuntimeEvidenceError("content metadata model or geometry hash is invalid")
    derivation = metadata.get("derivation")
    if not isinstance(derivation, dict) or derivation.get("method") != CONTENT_DERIVATION_METHODS[domain]:
        raise RuntimeEvidenceError("content derivation method is invalid")
    derivation_hashes = (
        ("prefix_ids_sha256", "model_artifacts_sha256")
        if domain == "source"
        else ("source_file_sha256", "source_content_sha256", "checkpoint_sha256")
    )
    if any(not _is_hash(derivation.get(key)) for key in derivation_hashes):
        raise RuntimeEvidenceError("content derivation hashes are incomplete")
    return {
        "case_id": metadata["case_id"],
        "variant": metadata["variant"],
        "domain": domain,
        "model_identity": model,
        "geometry_sha256": metadata["geometry_sha256"],
        "derivation": json.loads(json.dumps(derivation, sort_keys=True)),
    }


def _load_record(path: Path) -> dict[str, Any]:
    sidecar = _record_path(path)
    value = json.loads(sidecar.read_text())
    if not isinstance(value, dict):
        raise RuntimeEvidenceError("content sidecar must be an object")
    return value


def load_content(
    path: str | Path,
    expected_record: dict[str, Any] | None = None,
    *,
    mmap: bool = True,
) -> torch.Tensor:
    source = Path(path).resolve()
    record = _load_record(source) if expected_record is None else expected_record
    if record.get("schema") != "counterfactual-content-artifact/v2" or record.get(
        "path"
    ) != str(source):
        raise RuntimeEvidenceError("content artifact record mismatch")
    if _file_digest(source) != record.get("file_sha256"):
        raise RuntimeEvidenceError("content artifact file hash mismatch")
    tensor = torch.load(source, map_location="cpu", weights_only=True, mmap=mmap)
    if not isinstance(tensor, torch.Tensor):
        raise RuntimeEvidenceError("content artifact does not contain one tensor")
    if list(tensor.shape) != record.get("shape") or str(tensor.dtype) != record.get(
        "dtype"
    ):
        raise RuntimeEvidenceError("content artifact shape or dtype mismatch")
    if tensor.numel() * tensor.element_size() != record.get("bytes"):
        raise RuntimeEvidenceError("content artifact byte count mismatch")
    _validate_finite(tensor, "loaded content")
    if tensor_digest(tensor) != record.get("content_sha256"):
        raise RuntimeEvidenceError("content artifact tensor hash mismatch")
    if record.get("provenance") != _validate_content_metadata(record.get("metadata")):
        raise RuntimeEvidenceError("content artifact provenance mismatch")
    return tensor


def zero_content(
    tensor: torch.Tensor, *, resident_limit: int = RESIDENT_COPY_LIMIT
) -> tuple[torch.Tensor, dict[str, Any]]:
    if tensor.dtype != torch.float32 or tensor.ndim != 3:
        raise RuntimeEvidenceError(
            "zero-source input must be float32 [layer, token, width]"
        )
    required = predict_nbytes(list(tensor.shape), tensor.dtype)
    check_resident_budget(required, limit=resident_limit)
    _validate_finite(tensor, "zero-source input")
    zero = torch.zeros_like(tensor, memory_format=torch.contiguous_format)
    evidence = {
        "applied": True,
        "accumulation_dtype": "float32",
        "post_zero_frobenius_norm": float(
            torch.linalg.vector_norm(zero.float()).item()
        ),
        "frobenius_norm": float(torch.linalg.vector_norm(zero.float()).item()),
        "max_abs": float(zero.abs().max().item()) if zero.numel() else 0.0,
        "nonzero_count": int(torch.count_nonzero(zero).item()),
    }
    if (
        evidence["post_zero_frobenius_norm"] != 0.0
        or evidence["max_abs"] != 0.0
        or evidence["nonzero_count"] != 0
    ):
        raise RuntimeEvidenceError("zero-source intervention is not exactly zero")
    return zero, evidence


def _relative_norm(diff_norm: float, a_norm: float, b_norm: float) -> float:
    return diff_norm / max((a_norm + b_norm) / 2.0, 1e-12)


def _validate_triangle(values: dict[str, float], label: str) -> None:
    diff_norm = values["diff_norm"]
    a_norm = values["a_norm"]
    b_norm = values["b_norm"]
    if a_norm == 0.0 and b_norm == 0.0:
        if diff_norm != 0.0:
            raise RuntimeEvidenceError(f"{label} zero norms require zero difference")
        return
    tolerance = 1e-5 * max(a_norm + b_norm, diff_norm, 1e-12)
    if diff_norm + tolerance < abs(a_norm - b_norm):
        raise RuntimeEvidenceError(f"{label} violates lower Frobenius bound")
    if diff_norm > a_norm + b_norm + tolerance:
        raise RuntimeEvidenceError(f"{label} violates upper Frobenius bound")


def _norm_components(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    a32 = a.to(dtype=torch.float32)
    b32 = b.to(dtype=torch.float32)
    diff_norm = float(torch.linalg.vector_norm(a32 - b32).item())
    a_norm = float(torch.linalg.vector_norm(a32).item())
    b_norm = float(torch.linalg.vector_norm(b32).item())
    values = {
        "diff_norm": diff_norm,
        "a_norm": a_norm,
        "b_norm": b_norm,
        "r": _relative_norm(diff_norm, a_norm, b_norm),
    }
    _validate_triangle(values, "layer norm")
    return values


def norm_block(
    a_path: str | Path,
    b_path: str | Path,
    domain: str,
    *,
    _test_layer_count_override: int | None = None,
    _test_width_override: int | None = None,
) -> dict[str, Any]:
    if domain not in DOMAIN_SPECS:
        raise RuntimeEvidenceError(f"unknown norm domain: {domain}")
    model, production_count, production_width = DOMAIN_SPECS[domain]
    expected_count = (
        production_count
        if _test_layer_count_override is None
        else _test_layer_count_override
    )
    expected_width = (
        production_width if _test_width_override is None else _test_width_override
    )
    if not isinstance(expected_count, int) or expected_count <= 0:
        raise RuntimeEvidenceError("norm layer count must be positive")
    a = load_content(a_path, mmap=True)
    b = load_content(b_path, mmap=True)
    a_record = _load_record(Path(a_path).resolve())
    b_record = _load_record(Path(b_path).resolve())
    if a.shape != b.shape or a.dtype != torch.float32 or a.ndim != 3:
        raise RuntimeEvidenceError(
            "norm inputs must be equal-shape float32 content tensors"
        )
    if a.shape[0] != expected_count:
        raise RuntimeEvidenceError(f"norm domain requires {expected_count} layers")
    if a.shape[2] != expected_width:
        raise RuntimeEvidenceError(f"norm domain requires content width {expected_width}")
    a_provenance = a_record.get("provenance")
    b_provenance = b_record.get("provenance")
    if not isinstance(a_provenance, dict) or not isinstance(b_provenance, dict):
        raise RuntimeEvidenceError("norm inputs lack content provenance")
    for provenance, variant in (
        (a_provenance, "original"),
        (b_provenance, "counterfactual"),
    ):
        if (
            provenance.get("domain") != domain
            or provenance.get("model_identity") != model
            or provenance.get("variant") != variant
        ):
            raise RuntimeEvidenceError("norm input domain/model/variant mismatch")
    if a_provenance.get("case_id") != b_provenance.get("case_id"):
        raise RuntimeEvidenceError("norm inputs belong to different cases")
    ordered_layers = []
    squared = {key: [] for key in ("diff_norm", "a_norm", "b_norm")}
    for index in range(expected_count):
        values = _norm_components(a[index], b[index])
        ordered_layers.append({"layer": index, **values})
        for key in squared:
            squared[key].append(values[key] * values[key])
    aggregate_components = {
        key: math.sqrt(math.fsum(values)) for key, values in squared.items()
    }
    aggregate = {
        **aggregate_components,
        "r": _relative_norm(
            aggregate_components["diff_norm"],
            aggregate_components["a_norm"],
            aggregate_components["b_norm"],
        ),
    }
    _validate_triangle(aggregate, "aggregate norm")
    return {
        "model": model,
        "layer_count": expected_count,
        "accumulation_dtype": "float32",
        "ordered_layers": ordered_layers,
        "aggregate": aggregate,
        "provenance": {
            "case_id": a_provenance["case_id"],
            "domain": domain,
            "model": model,
            "geometry": {
                "original": a_provenance["geometry_sha256"],
                "counterfactual": b_provenance["geometry_sha256"],
            },
            "inputs": {
                "original": _norm_input_provenance(a_record),
                "counterfactual": _norm_input_provenance(b_record),
            },
        },
    }


def _norm_input_provenance(record: dict[str, Any]) -> dict[str, Any]:
    provenance = record["provenance"]
    return {
        "path": record["path"],
        "file_sha256": record["file_sha256"],
        "content_sha256": record["content_sha256"],
        "geometry_sha256": provenance["geometry_sha256"],
        "derivation": provenance["derivation"],
    }


def _pairs_digest(pairs: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> str:
    records = [
        {
            "layer": index,
            "key_sha256": tensor_digest(key),
            "value_sha256": tensor_digest(value),
        }
        for index, (key, value) in enumerate(pairs)
    ]
    return hashlib.sha256(_canonical_bytes(records)).hexdigest()


def _validate_cache_provenance(provenance: Any) -> dict[str, Any]:
    if not isinstance(provenance, dict):
        raise RuntimeEvidenceError("cache provenance must be an object")
    required = {
        "case_id",
        "variant",
        "kind",
        "target_identity",
        "geometry_sha256",
        "prefix_ids_sha256",
        "derivation",
    }
    if set(provenance) != required:
        raise RuntimeEvidenceError("cache provenance has an invalid key inventory")
    if not isinstance(provenance["case_id"], str) or not provenance["case_id"]:
        raise RuntimeEvidenceError("cache provenance case_id is required")
    if provenance["variant"] not in {"original", "counterfactual"}:
        raise RuntimeEvidenceError("cache provenance variant is invalid")
    kind = provenance["kind"]
    if kind not in CACHE_DERIVATION_METHODS:
        raise RuntimeEvidenceError("cache provenance kind is invalid")
    if provenance["target_identity"] != TARGET_IDENTITY:
        raise RuntimeEvidenceError("cache provenance target identity is invalid")
    if not _is_hash(provenance["geometry_sha256"]) or not _is_hash(
        provenance["prefix_ids_sha256"]
    ):
        raise RuntimeEvidenceError("cache provenance hashes are invalid")
    derivation = provenance["derivation"]
    if (
        not isinstance(derivation, dict)
        or derivation.get("method") != CACHE_DERIVATION_METHODS[kind]
    ):
        raise RuntimeEvidenceError("cache derivation method is invalid")
    hash_keys = {
        "split_native": ("model_artifacts_sha256",),
        "mapped": (
            "source_file_sha256",
            "source_content_sha256",
            "checkpoint_sha256",
            "content_sha256",
        ),
        "source_zero": (
            "source_file_sha256",
            "source_content_sha256",
            "checkpoint_sha256",
            "content_sha256",
        ),
        "zero_target": ("parent_content_sha256",),
    }[kind]
    if any(not _is_hash(derivation.get(key)) for key in hash_keys):
        raise RuntimeEvidenceError("cache derivation hashes are incomplete")
    # A canonical copy prevents caller mutation from changing the descriptor later.
    return json.loads(json.dumps(provenance, sort_keys=True))


class CacheArtifact:
    """Immutable CPU FP16 K/V prefix with a fresh DynamicCache factory."""

    def __init__(
        self,
        pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
        *,
        provenance: dict[str, Any],
        artifact_id: str | None = None,
        resident_limit: int = RESIDENT_COPY_LIMIT,
    ) -> None:
        if not pairs:
            raise RuntimeEvidenceError("cache artifact needs at least one layer")
        total_bytes = 0
        prefix_length: int | None = None
        validated = []
        for index, pair in enumerate(pairs):
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise RuntimeEvidenceError(f"cache layer {index} must be a K/V pair")
            key, value = pair
            if key.dtype != torch.float16 or value.dtype != torch.float16:
                raise RuntimeEvidenceError("cache K/V tensors must be float16")
            if key.ndim != 4 or key.shape != value.shape:
                raise RuntimeEvidenceError(
                    "cache K/V tensors must share [batch, head, token, dim] shape"
                )
            if key.shape[-2] <= 0:
                raise RuntimeEvidenceError("cache token dimension must be nonempty")
            if prefix_length is None:
                prefix_length = int(key.shape[-2])
            elif key.shape[-2] != prefix_length:
                raise RuntimeEvidenceError(
                    "cache layers disagree on prefix token length"
                )
            _validate_finite(key, f"cache layer {index} key")
            _validate_finite(value, f"cache layer {index} value")
            total_bytes += (
                key.numel() * key.element_size() + value.numel() * value.element_size()
            )
            validated.append((key, value))
        check_resident_budget(total_bytes * 2, limit=resident_limit)
        self._pairs = tuple(
            (_cpu_clone(key), _cpu_clone(value))
            for key, value in validated
        )
        self._resident_limit = resident_limit
        self._bytes = total_bytes
        self._prefix_length = int(prefix_length or 0)
        self._artifact_id = artifact_id or f"cache-{uuid.uuid4()}"
        if not self._artifact_id:
            raise RuntimeEvidenceError("artifact ID must be nonempty")
        self._prefix_sha256 = _pairs_digest(self._pairs)
        self._provenance = _validate_cache_provenance(provenance)
        artifact_body = {
            "artifact_id": self._artifact_id,
            "prefix_sha256": self._prefix_sha256,
            "layer_count": len(self._pairs),
            "prefix_length": self._prefix_length,
            "bytes": self._bytes,
            "dtype": "torch.float16",
            "shapes": [list(key.shape) for key, _ in self._pairs],
            "provenance": self._provenance,
        }
        self._artifact_sha256 = hashlib.sha256(
            _canonical_bytes(artifact_body)
        ).hexdigest()

    @classmethod
    def from_pairs(
        cls,
        pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
        *,
        provenance: dict[str, Any],
        artifact_id: str | None = None,
        resident_limit: int = RESIDENT_COPY_LIMIT,
    ) -> CacheArtifact:
        return cls(
            pairs,
            provenance=provenance,
            artifact_id=artifact_id,
            resident_limit=resident_limit,
        )

    @property
    def provenance(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._provenance))

    @property
    def descriptor(self) -> dict[str, Any]:
        return {
            "artifact_id": self._artifact_id,
            "artifact_sha256": self._artifact_sha256,
            "prefix_sha256": self._prefix_sha256,
            "prefix_length": self._prefix_length,
            "layer_count": len(self._pairs),
            "bytes": self._bytes,
            "dtype": "torch.float16",
            "shapes": [list(key.shape) for key, _ in self._pairs],
            "provenance": self.provenance,
        }

    @property
    def row_descriptor(self) -> dict[str, str]:
        """The exact three-key scorer `row_cache_artifact` record."""
        return {
            "artifact_id": self._artifact_id,
            "artifact_sha256": self._artifact_sha256,
            "prefix_sha256": self._prefix_sha256,
        }

    def _verify_stored_artifact(self) -> None:
        if _pairs_digest(self._pairs) != self._prefix_sha256:
            raise RuntimeEvidenceError("stored cache artifact mutated")

    def new_cache(self, device: str | torch.device = "cpu") -> tuple[str, DynamicCache]:
        self._verify_stored_artifact()
        check_resident_budget(self._bytes * 2, limit=self._resident_limit)
        copied = [
            (
                key.to(device=device, copy=True),
                value.to(device=device, copy=True),
            )
            for key, value in self._pairs
        ]
        cache = DynamicCache(ddp_cache_data=copied)
        instance_id = f"fresh-cache-{uuid.uuid4()}"
        setattr(cache, "counterfactual_instance_id", instance_id)
        self.verify_instance_prefix(cache)
        return instance_id, cache

    def _instance_prefix_pairs(
        self, cache: DynamicCache
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        if len(cache.layers) != len(self._pairs):
            raise RuntimeEvidenceError("cache instance layer count changed")
        pairs = []
        for index, layer in enumerate(cache.layers):
            keys = getattr(layer, "keys", None)
            values = getattr(layer, "values", None)
            if not isinstance(keys, torch.Tensor) or not isinstance(
                values, torch.Tensor
            ):
                raise RuntimeEvidenceError(
                    f"cache instance layer {index} is uninitialized"
                )
            if (
                keys.shape[:-2] != self._pairs[index][0].shape[:-2]
                or keys.shape[-1] != self._pairs[index][0].shape[-1]
            ):
                raise RuntimeEvidenceError("cache instance non-token geometry changed")
            if (
                keys.shape[-2] < self._prefix_length
                or values.shape[-2] < self._prefix_length
            ):
                raise RuntimeEvidenceError("cache instance lost stored prefix tokens")
            pairs.append(
                (
                    keys[..., : self._prefix_length, :],
                    values[..., : self._prefix_length, :],
                )
            )
        return pairs

    def verify_instance_prefix(self, cache: DynamicCache) -> str:
        self._verify_stored_artifact()
        observed = _pairs_digest(self._instance_prefix_pairs(cache))
        if observed != self._prefix_sha256:
            raise RuntimeEvidenceError(
                "cache instance prefix differs from immutable artifact"
            )
        return observed

    def cache_snapshot(self, cache: DynamicCache) -> dict[str, Any]:
        observed = self.verify_instance_prefix(cache)
        return {
            "artifact_id": self._artifact_id,
            "artifact_sha256": self._artifact_sha256,
            "prefix_sha256": self._prefix_sha256,
            "observed_prefix_sha256": observed,
            "prefix_length": self._prefix_length,
            "sequence_length": int(cache.get_seq_length()),
            "fresh_cache_id": getattr(cache, "counterfactual_instance_id", None),
        }

    def evidence(
        self, cache: DynamicCache, before: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        after = self.cache_snapshot(cache)
        prior = after if before is None else before
        for key in (
            "artifact_id",
            "artifact_sha256",
            "prefix_sha256",
            "observed_prefix_sha256",
            "prefix_length",
        ):
            if prior.get(key) != after.get(key):
                raise RuntimeEvidenceError(f"cache evidence changed across call: {key}")
        return {
            "artifact_id_before": prior["artifact_id"],
            "artifact_id_after": after["artifact_id"],
            "artifact_sha256_before": prior["artifact_sha256"],
            "artifact_sha256_after": after["artifact_sha256"],
            "prefix_sha256_before": prior["prefix_sha256"],
            "prefix_sha256_after": after["prefix_sha256"],
            "observed_prefix_sha256_before": prior["observed_prefix_sha256"],
            "observed_prefix_sha256_after": after["observed_prefix_sha256"],
            "prefix_length": self._prefix_length,
            "sequence_length_before": prior["sequence_length"],
            "sequence_length_after": after["sequence_length"],
            "fresh_cache_id": after["fresh_cache_id"],
        }
