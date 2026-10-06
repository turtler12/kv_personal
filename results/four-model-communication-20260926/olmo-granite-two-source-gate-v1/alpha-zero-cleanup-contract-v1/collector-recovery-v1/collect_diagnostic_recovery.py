"""Recover the accepted metadata-only diagnostic collection after an alias mismatch."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import types
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ORIGINAL = STUDY / "collect_diagnostic.py"
OPERATE = STUDY / "operate.py"
ERROR = HERE / "collector-error-v1.json"
ORIGINAL_SHA256 = "8d8a441a500f22dc443eac16391c66fa4aa9534840af7a1f028c425087ddd318"
OPERATE_SHA256 = "28588790605affbe0dbc441799ef7e56a7b198e5189b3dcc33c0e097022e7622"
ERROR_SHA256 = "f7f52df4c9e9339bc62ce459f59e32e1594d13c390348550c674e6f58a798a70"
MODEL_IDENTITY = (
    "ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"
)
RUNTIME_ALIAS = "granite"


def read_regular(path: Path, after_read: Callable[[], None] | None = None) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise RuntimeError("regular frozen input required")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        if after_read is not None:
            after_read()
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise RuntimeError("frozen input changed during read")
        return raw
    finally:
        os.close(descriptor)


def load(name: str, path: Path, expected: str) -> Any:
    raw = read_regular(path)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise RuntimeError(f"frozen {name} changed")
    module = types.ModuleType(name)
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def validate_failure() -> dict[str, Any]:
    raw = read_regular(ERROR)
    if hashlib.sha256(raw).hexdigest() != ERROR_SHA256:
        raise RuntimeError("collector failure evidence changed")
    value = json.loads(raw)
    original = value.get("original_collector", {})
    if (
        value.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-cleanup-collector-error/v1"
        or value.get("failure_stage")
        != "metadata_only_remote_checker_before_local_retrieval"
        or value.get("returncode") != 1
        or value.get("exception") != "ValueError: execution token proof changed"
        or not str(value.get("stderr", "")).endswith(
            "ValueError: execution token proof changed\n"
        )
        or value.get("observed_model_id") != RUNTIME_ALIAS
        or value.get("expected_runtime_alias") != RUNTIME_ALIAS
        or value.get("accepted_model_identity") != MODEL_IDENTITY
        or original.get("sha256") != ORIGINAL_SHA256
        or value.get("normal_collector_runs") != 1
        or value.get("local_retrieved_files") != 0
        or value.get("local_physical_closure_written") is not False
        or value.get("gpu_phase_rerun") is not False
        or value.get("tensor_values_read") is not False
        or value.get("tensor_files_hashed") != 0
        or any(
            value.get(key) is not False
            for key in (
                "quality_certified",
                "qualification_allowed",
                "route_qualified",
                "promotion_allowed",
                "winner_selected",
            )
        )
    ):
        raise RuntimeError("collector failure contract changed")
    return value


def recovered_remote_check() -> tuple[Any, str]:
    validate_failure()
    original = load("frozen_alpha_zero_collector", ORIGINAL, ORIGINAL_SHA256)
    old = "validated['base'].TARGET_IDENTITY,validated['base'].TARGET_ARTIFACT"
    new = "'granite',validated['base'].TARGET_ARTIFACT"
    if original.REMOTE_CHECK.count(old) != 1:
        raise RuntimeError("frozen alias mismatch seam changed")
    return original, original.REMOTE_CHECK.replace(old, new)


def validate_payload(
    payload: dict[str, Any], original: Any
) -> tuple[dict[str, bytes], dict[str, Any]]:
    closure = payload.get("closure")
    files = payload.get("files")
    bindings = payload.get("bindings")
    if (
        not isinstance(closure, dict)
        or not isinstance(files, dict)
        or not isinstance(bindings, dict)
        or closure.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-cleanup-contract-physical-closure/v1"
        or closure.get("verdict") != "PASS_ALPHA_ZERO_CLEANUP_CONTRACT_PHYSICAL_CLOSURE"
        or set(closure.get("files", {})) != original.RUN_FILES
        or set(files) != original.TRANSPORT_FILES
        or set(bindings) != original.TRANSPORT_FILES
        or closure.get("contains_tensors") is not False
        or closure.get("historical_tensor_files_rehashed") != 0
        or closure.get("new_tensor_files") != 0
        or closure.get("strict_zero_cleanups") != 2
        or any(closure.get(key) is not value for key, value in original.FLAGS.items())
    ):
        raise ValueError("recovered physical closure changed")
    decoded: dict[str, bytes] = {}
    for name in sorted(files):
        encoded, expected = files[name], bindings[name]
        if not isinstance(encoded, str) or not isinstance(expected, dict):
            raise ValueError("recovered byte transport changed")
        raw = base64.b64decode(encoded, validate=True)
        if (
            set(expected) != {"path", "bytes", "sha256"}
            or len(raw) != expected.get("bytes")
            or hashlib.sha256(raw).hexdigest() != expected.get("sha256")
        ):
            raise ValueError("recovered byte transport changed")
        decoded[name] = raw
    return decoded, dict(closure)


def publish(decoded: dict[str, bytes], closure: dict[str, Any]) -> None:
    destination = STUDY / "retrieved-diagnostic-v1"
    receipt_path = STUDY / "diagnostic-physical-closure-v1.json"
    lock_path = STUDY / ".collector-recovery-publish.lock"
    lock_fd = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    os.close(lock_fd)
    stage = Path(tempfile.mkdtemp(prefix=".collector-recovery-", dir=STUDY))
    published = False
    try:
        if destination.exists() or receipt_path.exists():
            raise FileExistsError("diagnostic collection output already exists")
        for name, raw in decoded.items():
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        recovery_raw = read_regular(Path(__file__))
        closure["collector_sha256"] = hashlib.sha256(recovery_raw).hexdigest()
        closure["collector_recovery"] = {
            "path": str(Path(__file__)),
            "bytes": len(recovery_raw),
            "sha256": hashlib.sha256(recovery_raw).hexdigest(),
        }
        error_raw = read_regular(ERROR)
        closure["collector_error"] = {
            "path": str(ERROR),
            "bytes": len(error_raw),
            "sha256": hashlib.sha256(error_raw).hexdigest(),
        }
        receipt_raw = (
            json.dumps(closure, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode()
        if destination.exists() or receipt_path.exists():
            raise FileExistsError("diagnostic collection output already exists")
        os.rename(stage, destination)
        published = True
        with receipt_path.open("xb") as stream:
            stream.write(receipt_raw)
            stream.flush()
            os.fsync(stream.fileno())
        directory = os.open(STUDY, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        if published:
            shutil.rmtree(destination, ignore_errors=True)
            receipt_path.unlink(missing_ok=True)
        raise
    finally:
        if stage.exists():
            shutil.rmtree(stage)
        lock_path.unlink(missing_ok=True)


def main() -> None:
    original, script = recovered_remote_check()
    operate = load("alpha_zero_cleanup_operator", OPERATE, OPERATE_SHA256)
    response = operate.transport()._remote_python(
        "h100", script, [str(operate.REMOTE)], timeout=300
    )
    payload = json.loads(response.stdout)
    decoded, closure = validate_payload(payload, original)
    publish(decoded, closure)


if __name__ == "__main__":
    main()
