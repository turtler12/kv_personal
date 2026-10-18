"""On-disk mapper store: cache learned ridge mappers keyed by (A,B,k,lambda,stride,calib)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .artifacts import cached_sha256, write_json_atomic

# Artifact roots: $KVT_<X>_ROOT, else $KVT_ROOT/<x> (KVT_ROOT default = the campaign volume layout on RunPod).
KVT_ROOT = Path(os.environ.get("KVT_ROOT", "/workspace/lambda_OT/kvt"))
MAPPER_ROOT = Path(os.environ.get("KVT_MAPPER_ROOT", str(KVT_ROOT / "mappers")))


@dataclass(frozen=True, slots=True)
class MapperRecord:
    prefill: str
    decode: str
    k: int
    nrmse: float  # held-out reconstruction NRMSE (lower = better; selection picks the min)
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
    method: str = "ridge"  # mapping method: "ridge" (default) or "heterofold"


def _pair(prefill: str, decode: str) -> str:
    safe = lambda s: s.replace("/", "_")  # noqa: E731
    return f"{safe(prefill)}-to-{safe(decode)}"


def pair_dir(prefill: str, decode: str) -> Path:
    return MAPPER_ROOT / _pair(prefill, decode)


def _method_suffix(method: str) -> str:
    # "ridge" is the historical default; it keeps bare filenames so existing records resolve.
    return "" if method == "ridge" else f"-{method}"


def mapper_path(
    prefill: str, decode: str, *, k: int, lam: float, stride: int, standardize: bool, calib_key: str,
    method: str = "ridge",
) -> Path:
    # Every fitted k is cached; the canonical selection (kvt.select_k) picks among them.
    std = "std1" if standardize else "std0"
    name = f"mapper-k{k}-l{lam}-s{stride}-{std}-{calib_key}{_method_suffix(method)}.safetensors"
    return pair_dir(prefill, decode) / name


def selection_path(prefill: str, decode: str, *, lam: float, stride: int, standardize: bool, calib_key: str,
                   method: str = "ridge") -> Path:
    """Canonical k decision (kvt.select_k: lowest held-out boundary NLL, ...) for these settings."""
    std = "std1" if standardize else "std0"
    return pair_dir(prefill, decode) / f"selection-l{lam}-s{stride}-{std}-{calib_key}{_method_suffix(method)}.json"


def config_path(prefill: str, decode: str, *, lam: float, stride: int, standardize: bool, calib_key: str,
                method: str = "ridge") -> Path:
    """<selection>.config.json: the full typed run config (kvt/runconfig.py) of the mapper(s) under these settings."""
    sel = selection_path(prefill, decode, lam=lam, stride=stride, standardize=standardize, calib_key=calib_key,
                         method=method)
    return sel.with_name(sel.stem + ".config.json")


def slot_key(prefill: str, decode: str, spec: Any) -> str:
    """The calib_key of a pair's store slot: ``spec.key()``, or for the GLM-5 pair that key + its chat family
    (kvt.glm5_map.calib_key)."""
    from .glm5_map import calib_key, is_glm5_pair

    return calib_key(spec) if is_glm5_pair(prefill, decode) else spec.key()


def read_run_config(prefill: str, decode: str, rc: Any) -> dict | None:
    """The stored config record for the store slot ``rc`` resolves to (None if no record)."""
    spec = rc.calibration_spec()
    path = config_path(prefill, decode, lam=rc.ridge_lambda, stride=spec.capture_stride, standardize=False,
                       calib_key=slot_key(prefill, decode, spec), method=rc.method)
    try:
        return json.loads(path.read_text()) if path.exists() else None
    except (OSError, json.JSONDecodeError):
        return None


class StoreCollisionError(RuntimeError):
    """A requested run resolves to a store slot whose recorded config differs (same key, different settings)."""


def check_run_config(prefill: str, decode: str, rc: Any) -> dict | None:
    """Raise StoreCollisionError if the slot's recorded config differs from ``rc`` (run_hash); return the record."""
    rec = read_run_config(prefill, decode, rc)
    if rec is not None and rec.get("run_hash") and rec["run_hash"] != rc.run_hash():
        raise StoreCollisionError(
            f"store slot {rc.calib_key()} ({rc.method}, {prefill}->{decode}) already holds a DIFFERENT run:\n"
            f"  stored:    {rec.get('slug')}\n  requested: {rc.slug()}\n"
            "Same key, different settings (a learned-stage knob, scan_limit, ... not in the legacy key). Use a new "
            "config (typed RunConfig -> collision-proof tag) instead of reusing this preset/tag.")
    return rec


def write_run_config(prefill: str, decode: str, rc: Any, *, extra: dict | None = None) -> Path:
    """Save the run config next to the selection file (atomic). ``rc`` is a kvt.runconfig.RunConfig."""
    spec = rc.calibration_spec()
    path = config_path(prefill, decode, lam=rc.ridge_lambda, stride=spec.capture_stride, standardize=False,
                       calib_key=slot_key(prefill, decode, spec), method=rc.method)
    write_json_atomic(path, {**rc.to_dict(), "pair": f"{prefill}->{decode}", **(extra or {})})
    return path


def manifest_path(prefill: str, decode: str) -> Path:
    return pair_dir(prefill, decode) / "manifest.json"


def _load_manifest(prefill: str, decode: str, *, strict: bool = False) -> list[dict]:
    """The pair manifest rows ([] if absent/unparseable). Transient read errors on the network volume are retried
    (kvt.artifacts.read_text_robust); ``strict`` (read-modify-write in :func:`record`) re-raises a read that still
    fails instead of returning [] -- an unreadable manifest must never be overwritten by a one-row manifest."""
    from .artifacts import read_text_robust

    path = manifest_path(prefill, decode)
    if not path.exists():
        return []
    try:
        return json.loads(read_text_robust(path))
    except json.JSONDecodeError:
        return []
    except OSError:
        if strict:
            raise
        return []


def _row_to_record(row: dict) -> MapperRecord | None:
    path = Path(row["path"])
    if not path.exists():  # rows store absolute paths; a store copied to another machine/root re-roots here
        path = MAPPER_ROOT / path.parent.name / path.name
    if not path.exists() or cached_sha256(path) != row.get("sha256"):
        return None
    # ``method`` was added later; rows written before it default to the dataclass's "ridge".
    fields = {key: row[key] for key in MapperRecord.__dataclass_fields__ if key in row}
    return MapperRecord(**{**fields, "path": str(path)})


def find(
    prefill: str, decode: str, *, lam: float, stride: int, standardize: bool, calib_key: str,
    method: str = "ridge", k: int | None = None,
) -> MapperRecord | None:
    """Return a cached mapper for this pair+settings.

    With ``k`` -> that specific candidate. Without ``k`` -> the CANONICALLY selected one
    (selection-*.json written by kvt.select_k: lowest held-out boundary NLL, ...). None if that
    selection has not been made yet -- there is no other selection rule.
    """

    if k is None:
        sel = selection_path(prefill, decode, lam=lam, stride=stride, standardize=standardize,
                             calib_key=calib_key, method=method)
        if sel.exists():
            from .artifacts import read_text_robust

            try:
                k = int(json.loads(read_text_robust(sel))["selected_k"])
            except (json.JSONDecodeError, OSError, KeyError, ValueError):
                return None
        else:
            return None

    matches = [
        row for row in _load_manifest(prefill, decode)
        if float(row.get("ridge_lambda", -1)) == float(lam)
        and row.get("capture_stride") == stride
        and bool(row.get("standardize")) == standardize
        and row.get("calib_key") == calib_key
        and row.get("method", "ridge") == method
    ]
    matches = [row for row in matches if row.get("k") == k]
    for row in matches:  # best-first; skip any whose file/sha is stale
        rec = _row_to_record(row)
        if rec is not None:
            return rec
    return None


def cached_ks(prefill: str, decode: str, *, lam: float, stride: int, standardize: bool, calib_key: str,
              method: str = "ridge") -> set[int]:
    return {
        row["k"] for row in _load_manifest(prefill, decode)
        if float(row.get("ridge_lambda", -1)) == float(lam)
        and row.get("capture_stride") == stride
        and bool(row.get("standardize")) == standardize
        and row.get("calib_key") == calib_key
        and row.get("method", "ridge") == method
        and _row_to_record(row) is not None
    }


def record(rec: MapperRecord) -> None:
    """Append a record to the pair manifest (dedup by filename), atomically."""

    from .artifacts import shared_write_lock

    with shared_write_lock(manifest_path(rec.prefill, rec.decode)):  # no-op unless KVT_SHARED_LOCK is set
        rows = [r for r in _load_manifest(rec.prefill, rec.decode, strict=True) if r.get("path") != rec.path]
        rows.append(asdict(rec))
        write_json_atomic(manifest_path(rec.prefill, rec.decode), rows)
