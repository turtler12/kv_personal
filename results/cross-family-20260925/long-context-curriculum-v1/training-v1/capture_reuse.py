"""Fail-closed validation for reusing an existing sharded capture corpus."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from types import ModuleType
from typing import Any


REQUIRED_BINDINGS = {"manifest", "done", "exit", "protocol"}
RECEIPT_SCHEMA = "cross-family-capture-reuse-receipt/v1"
CAPTURE_COUNT = 128


def _load_curriculum_data() -> ModuleType:
    path = Path(__file__).with_name("curriculum_data.py")
    name = "_long_context_curriculum_data"
    loaded = sys.modules.get(name)
    if loaded is not None:
        return loaded
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_DATA = _load_curriculum_data()
CaptureGeometry = _DATA.CaptureGeometry


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is unreadable or invalid JSON") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _resolve_binding_path(value: Any, *, binding_root: Path) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("binding path must be a non-empty string")
    path = Path(value)
    if not path.is_absolute():
        path = binding_root / path
    try:
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise ValueError(f"bound input does not exist: {value}") from error
    if not resolved.is_file():
        raise ValueError(f"bound input is not a file: {value}")
    return resolved


def _verify_binding(
    label: str, value: Any, *, binding_root: Path,
) -> tuple[Path, dict[str, Any]]:
    if not isinstance(value, Mapping) or set(value) != {"path", "sha256", "bytes"}:
        raise ValueError(f"{label} binding must contain exactly path, sha256 and bytes")
    expected_bytes = value["bytes"]
    if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int) or expected_bytes <= 0:
        raise ValueError(f"{label} binding bytes must be a positive integer")
    expected_sha = value["sha256"]
    if (
        not isinstance(expected_sha, str)
        or len(expected_sha) != 64
        or any(character not in "0123456789abcdef" for character in expected_sha)
    ):
        raise ValueError(f"{label} binding has an invalid SHA-256")
    path = _resolve_binding_path(value["path"], binding_root=binding_root)
    if path.stat().st_size != expected_bytes or _sha256(path) != expected_sha:
        raise ValueError(f"{label} bytes or SHA-256 differ from binding")
    receipt = {"path": str(path), "sha256": expected_sha, "bytes": expected_bytes}
    return path, receipt


def _protocol_capture_identity(
    protocol: Mapping[str, Any], *, binding_root: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    try:
        train_binding = protocol["data"]["train_cases"]
        checkpoint_binding = protocol["checkpoint"]
        identity = {
            "alignment": protocol["training"]["alignment"],
            "checkpoint_sha256": checkpoint_binding["sha256"],
            "source": protocol["models"]["source"]["path"],
            "source_attention": protocol["training"]["source_attention"],
            "target": protocol["models"]["target"]["path"],
        }
    except (KeyError, TypeError) as error:
        raise ValueError("old protocol lacks frozen capture identity fields") from error
    if (
        not isinstance(checkpoint_binding, Mapping)
        or set(checkpoint_binding) != {"path", "sha256", "bytes", "step"}
        or checkpoint_binding["step"] != 512
    ):
        raise ValueError("old protocol checkpoint binding is invalid")
    train_path, train_receipt = _verify_binding(
        "old protocol train cases", train_binding, binding_root=binding_root,
    )
    checkpoint_path, checkpoint_receipt = _verify_binding(
        "old protocol checkpoint",
        {key: checkpoint_binding[key] for key in ("path", "sha256", "bytes")},
        binding_root=binding_root,
    )
    del checkpoint_path
    try:
        train_cases = json.loads(train_path.read_bytes())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("old protocol train cases are unreadable or invalid JSON") from error
    identity["train_cases_sha256"] = _canonical_sha256(train_cases)
    return identity, {
        "train_cases": train_receipt,
        "checkpoint": checkpoint_receipt,
    }


def validate_reusable_capture(
    *,
    capture_root: Path,
    expected_case_ids: Sequence[str],
    geometry: Any,
    expected_identity: Mapping[str, Any],
    expected_bindings: Mapping[str, Mapping[str, Any]],
    binding_root: Path | None = None,
) -> dict[str, Any]:
    """Verify all frozen inputs and shards, returning receipt data without writing files."""
    if isinstance(expected_case_ids, (str, bytes)) or len(expected_case_ids) != CAPTURE_COUNT:
        raise ValueError(f"expected_case_ids must contain exactly {CAPTURE_COUNT} cases")
    case_ids = list(expected_case_ids)
    if any(not isinstance(case_id, str) or not case_id for case_id in case_ids):
        raise ValueError("expected case IDs must be non-empty strings")
    if len(set(case_ids)) != CAPTURE_COUNT:
        raise ValueError("expected case IDs must be unique")
    if not isinstance(expected_identity, Mapping):
        raise ValueError("expected_identity must be a mapping")
    identity = dict(expected_identity)
    if set(expected_bindings) != REQUIRED_BINDINGS:
        raise ValueError(f"expected_bindings must contain exactly {sorted(REQUIRED_BINDINGS)}")

    try:
        root = Path(capture_root).resolve(strict=True)
    except OSError as error:
        raise ValueError("capture root does not exist") from error
    if not root.is_dir():
        raise ValueError("capture root must be a directory")
    bindings_root = Path.cwd() if binding_root is None else Path(binding_root)

    paths: dict[str, Path] = {}
    receipt_bindings: dict[str, dict[str, Any]] = {}
    for label in sorted(REQUIRED_BINDINGS):
        path, receipt_binding = _verify_binding(
            label, expected_bindings[label], binding_root=bindings_root,
        )
        paths[label] = path
        receipt_bindings[label] = receipt_binding

    required_paths = {
        "manifest": root / "capture-manifest.json",
        "done": root / "DONE.json",
        "exit": root / "exit.json",
    }
    for label, required in required_paths.items():
        if paths[label] != required.resolve(strict=True):
            raise ValueError(f"{label} binding does not name the capture root {required.name}")

    manifest = _read_json(paths["manifest"], "capture manifest")
    done = _read_json(paths["done"], "capture DONE")
    exit_record = _read_json(paths["exit"], "capture exit")
    protocol = _read_json(paths["protocol"], "old protocol")
    if set(done) != {"captures", "manifest_sha256", "stage"}:
        raise ValueError("capture DONE has unexpected fields")
    if (
        done["stage"] != "capture"
        or done["captures"] != CAPTURE_COUNT
        or done["manifest_sha256"] != receipt_bindings["manifest"]["sha256"]
    ):
        raise ValueError("capture DONE does not bind the complete capture manifest")
    if set(exit_record) != {"exit_code", "stage", "status"}:
        raise ValueError("capture exit has unexpected fields")
    if exit_record != {"exit_code": 0, "stage": "capture", "status": "done"}:
        raise ValueError("capture exit does not record successful completion")

    manifest_identity = manifest.get("identity")
    if not isinstance(manifest_identity, dict) or manifest_identity != identity:
        raise ValueError("capture manifest identity differs from expected identity")
    protocol_identity, scientific_inputs = _protocol_capture_identity(
        protocol, binding_root=bindings_root,
    )
    if protocol_identity != identity:
        raise ValueError("old protocol scientific bindings differ from expected identity")

    entries = _DATA.verify_capture_manifest(
        paths["manifest"], expected_case_ids=case_ids, geometry=geometry,
    )
    if len(entries) != CAPTURE_COUNT:
        raise AssertionError("verified capture count changed unexpectedly")

    return {
        "schema": RECEIPT_SCHEMA,
        "validated": True,
        "capture_root": str(root),
        "capture_manifest": str(paths["manifest"]),
        "bindings": receipt_bindings,
        "old_protocol_scientific_inputs": scientific_inputs,
        "capture_identity": identity,
        "capture_identity_sha256": _canonical_sha256(identity),
        "geometry": asdict(geometry),
        "capture_count": CAPTURE_COUNT,
        "total_shard_bytes": sum(entry["bytes"] for entry in entries),
        "ordered_case_ids_sha256": _canonical_sha256(case_ids),
        "lifecycle": {
            "exit_code": 0,
            "done_captures": CAPTURE_COUNT,
            "done_manifest_sha256": done["manifest_sha256"],
        },
    }


__all__ = ["CaptureGeometry", "validate_reusable_capture"]
