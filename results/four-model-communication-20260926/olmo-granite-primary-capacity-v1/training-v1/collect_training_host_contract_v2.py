"""Additive local host-contract repair for the accepted H100 collector."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import types
from typing import Any

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "collect_training.py"
ORIGINAL_SHA256 = "04b8e3e4dbffb5f080d76677ee6ba50303312769220faa1b4cc0205d2f3f8c8d"
ORIGINAL_FAILURE = ROOT / "training-collector-error-v1.json"
ORIGINAL_FAILURE_SHA256 = (
    "9a888d5236408a77519f480ee35f59b577b516c2dc0f5defabd3dd9dd088934d"
)
WORKER = "h100"


Identity = tuple[int, int, int, int]


def _read_regular(path: Path) -> tuple[bytes, Identity]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise RuntimeError("host-contract input is not regular")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 8 << 20):
            chunks.append(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise RuntimeError("host-contract input changed during read")
        return raw, identity(after)
    finally:
        os.close(descriptor)


def _load_original() -> types.ModuleType:
    raw, original_identity = _read_regular(ORIGINAL)
    failure, failure_identity = _read_regular(ORIGINAL_FAILURE)
    if hashlib.sha256(raw).hexdigest() != ORIGINAL_SHA256:
        raise RuntimeError("original collector changed")
    if hashlib.sha256(failure).hexdigest() != ORIGINAL_FAILURE_SHA256:
        raise RuntimeError("original collector failure evidence changed")
    spec = importlib.util.spec_from_file_location(
        "primary_capacity_training_collector_v1", ORIGINAL
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load original collector")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module.__name__] = module
    exec(compile(raw, str(ORIGINAL), "exec"), module.__dict__)
    setattr(module, "_HOST_CONTRACT_ORIGINAL_RAW", raw)
    setattr(module, "_HOST_CONTRACT_FAILURE_RAW", failure)
    setattr(module, "_HOST_CONTRACT_ORIGINAL_IDENTITY", original_identity)
    setattr(module, "_HOST_CONTRACT_FAILURE_IDENTITY", failure_identity)
    return module


def _current_identity(path: Path) -> Identity:
    value = path.lstat()
    if not stat.S_ISREG(value.st_mode):
        raise RuntimeError("host-contract input is no longer regular")
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)


def _require_lineage_identity(base: Any) -> None:
    if _current_identity(ORIGINAL) != getattr(
        base, "_HOST_CONTRACT_ORIGINAL_IDENTITY"
    ) or _current_identity(ORIGINAL_FAILURE) != getattr(
        base, "_HOST_CONTRACT_FAILURE_IDENTITY"
    ):
        raise RuntimeError("host-contract lineage changed before transport")


def _binding(path: Path, raw: bytes) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _record_failure(base: Any, path: Path, failure: BaseException) -> None:
    raw = (
        json.dumps(
            {
                "schema": "olmo-granite-primary-capacity-paired-training-host-contract-v2-error/v1",
                "error_type": type(failure).__name__,
                "error": str(failure),
                "original_collector_sha256": ORIGINAL_SHA256,
                "original_failure_sha256": ORIGINAL_FAILURE_SHA256,
                **base.FLAGS,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode()
    base.publish_exclusive(path, raw)


def _collect() -> None:
    import operate_training  # pyright: ignore[reportMissingImports]

    base = _load_original()
    original_raw = getattr(base, "_HOST_CONTRACT_ORIGINAL_RAW")
    failure_raw = getattr(base, "_HOST_CONTRACT_FAILURE_RAW")
    _require_lineage_identity(base)
    destination = ROOT / "retrieved-training-host-contract-v2"
    receipt_path = ROOT / "training-host-contract-v2-physical-closure-v1.json"
    error_path = ROOT / "training-host-contract-v2-collector-error-v1.json"
    recovery_path = ROOT / "training-host-contract-v2-collector-response-v1.json"
    claim_path = ROOT / "training-host-contract-v2-collector-once.claim"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError(
            "paired training host-contract collection output already exists"
        )
    if recovery_path.exists() and not claim_path.exists():
        raise RuntimeError("collector recovery exists without durable claim")
    remote_root = Path(str(operate_training.REMOTE))
    installed = base.validate_upload_manifest(
        base.read_regular(ROOT / "upload-manifest-v1.json"),
        ROOT / "upload-v1",
        remote_root / "code-v1",
    )
    config = base._json_object(
        base.read_regular(ROOT / "upload-v1/protocol-h100-v1.json"), "protocol"
    )
    if recovery_path.exists():
        raw_response = base.read_regular(recovery_path)
    else:
        self_raw = base.read_regular(Path(__file__).resolve())
        claim = {
            "schema": "olmo-granite-primary-capacity-paired-training-host-contract-v2-local-collector-claim/v1",
            "collector": _binding(Path(__file__).resolve(), self_raw),
            "original_collector": _binding(ORIGINAL, original_raw),
            "original_failure": _binding(ORIGINAL_FAILURE, failure_raw),
            "worker": WORKER,
            **base.FLAGS,
        }
        base.publish_exclusive(
            claim_path,
            (json.dumps(claim, sort_keys=True, allow_nan=False) + "\n").encode(),
        )
        _require_lineage_identity(base)
        try:
            response = operate_training.transport()._remote_python(
                WORKER,
                base.REMOTE_CHECK,
                [str(remote_root), json.dumps(installed)],
                timeout=600,
            )
        except BaseException as failure:
            _record_failure(base, error_path, failure)
            raise RuntimeError(
                f"paired training host-contract closure failed; see {error_path}"
            ) from None
        raw_response = response.stdout.encode()
        base.publish_exclusive(recovery_path, raw_response)
    decoded, receipt = base.decode_remote_payload(
        raw_response, installed, remote_root, config
    )
    receipt_raw = (
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    identity: tuple[int, int] | None = None
    receipt_published = False
    try:
        identity = base.publish_metadata_tree(destination, decoded)
        base.publish_exclusive(receipt_path, receipt_raw)
        receipt_published = True
    except BaseException:
        if identity is not None:
            base.rollback_published_tree(destination, identity)
        if receipt_published:
            receipt_path.unlink()
            base.fsync_directory(ROOT)
        raise
    print(
        json.dumps(
            {"verdict": receipt["verdict"], "files": len(receipt["files"])},
            sort_keys=True,
        )
    )


def main() -> None:
    _collect()


if __name__ == "__main__":
    main()
