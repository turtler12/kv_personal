"""On-disk mapper store: cache learned ridge mappers keyed by (A,B,k,lambda,stride,calib)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from .artifacts import sha256_file, write_json_atomic

MAPPER_ROOT = Path(os.environ.get("KVT_MAPPER_ROOT", "/workspace/kvt/mappers"))


@dataclass(frozen=True, slots=True)
class MapperRecord:
    prefill: str
    decode: str
    k: int
    ridge_lambda: float
    capture_stride: int
    standardize: bool
    calib_key: str
    source_model_id: str
    source_revision: str
    target_model_id: str
    target_revision: str
    path: str
    sha256: str
    digest: str


def _pair(prefill: str, decode: str) -> str:
    safe = lambda s: s.replace("/", "_")  # noqa: E731
    return f"{safe(prefill)}-to-{safe(decode)}"


def pair_dir(prefill: str, decode: str) -> Path:
    return MAPPER_ROOT / _pair(prefill, decode)


def mapper_path(
    prefill: str, decode: str, *, k: int, lam: float, stride: int, standardize: bool, calib_key: str
) -> Path:
    std = "std1" if standardize else "std0"
    name = f"mapper-k{k}-l{lam}-s{stride}-{std}-{calib_key}.safetensors"
    return pair_dir(prefill, decode) / name


def manifest_path(prefill: str, decode: str) -> Path:
    return pair_dir(prefill, decode) / "manifest.json"


def _load_manifest(prefill: str, decode: str) -> list[dict]:
    path = manifest_path(prefill, decode)
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return []


def find(
    prefill: str, decode: str, *, k: int, lam: float, stride: int, standardize: bool, calib_key: str
) -> MapperRecord | None:
    """Return a validated matching record, or None (also None if the file is missing)."""

    for row in _load_manifest(prefill, decode):
        if (
            row.get("k") == k
            and float(row.get("ridge_lambda", -1)) == float(lam)
            and row.get("capture_stride") == stride
            and bool(row.get("standardize")) == standardize
            and row.get("calib_key") == calib_key
        ):
            path = Path(row["path"])
            if not path.exists():
                return None
            if sha256_file(path) != row.get("sha256"):
                return None
            return MapperRecord(**{key: row[key] for key in MapperRecord.__dataclass_fields__})
    return None


def record(rec: MapperRecord) -> None:
    """Append a record to the pair manifest (dedup by filename), atomically."""

    rows = [r for r in _load_manifest(rec.prefill, rec.decode) if r.get("path") != rec.path]
    rows.append(asdict(rec))
    write_json_atomic(manifest_path(rec.prefill, rec.decode), rows)
