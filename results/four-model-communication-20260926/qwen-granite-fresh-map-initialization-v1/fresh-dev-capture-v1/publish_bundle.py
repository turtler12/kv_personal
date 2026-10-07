"""Freeze the reviewed source-only DEV64 code and metadata payload once."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import types
from typing import Any

ROOT = Path(__file__).resolve().parent
BUILDER_SHA = "1eff1630493f2481daed80ebafa7deb5fed7d94d70dcb70e8bfd2103e425d090"
REVIEWED = (
    "build_capture_runtime.py",
    "test_build_capture_runtime.py",
    "build_capture_bundle.py",
    "test_build_capture_bundle.py",
    "collect_capture.py",
    "test_collect_capture.py",
    "operate_capture.py",
    "dispatch_capture.py",
    "test_dispatch_capture.py",
    "publish_bundle.py",
    "test_publish_bundle.py",
)


def canonical(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def archive(files: dict[str, bytes]) -> bytes:
    output = io.BytesIO()
    with gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as stream:
            for name, raw in sorted(files.items()):
                if Path(name).name != name or Path(name).suffix not in {
                    ".py",
                    ".md",
                    ".json",
                }:
                    raise ValueError("only flat code and metadata members are allowed")
                info = tarfile.TarInfo(name)
                info.size, info.mode, info.mtime = len(raw), 0o644, 0
                stream.addfile(info, io.BytesIO(raw))
    return output.getvalue()


def write_once(path: Path, raw: bytes) -> None:
    fd = os.open(
        path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644
    )
    try:
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(fd)
    finally:
        os.close(fd)


def validate_review(review: dict[str, Any], expected: dict[str, Any]) -> None:
    if (
        review.get("schema") != "fresh-map-dev-source-capture-code-review/v1"
        or review.get("verdict") != "APPROVE_SOURCE_ONLY_CAPTURE_PAYLOAD"
        or review.get("approved") is not True
        or review.get("reviewed_by") != "/root/local_probe_review"
        or review.get("files") != expected
    ):
        raise ValueError("exact independent code review required")


def build() -> dict[str, Any]:
    path = ROOT / "build_capture_bundle.py"
    with path.open("rb") as stream:
        raw = stream.read()
    if hashlib.sha256(raw).hexdigest() != BUILDER_SHA:
        raise ValueError("approved bundle preparer changed")
    builder = types.ModuleType("approved_fresh_dev_payload_preparer")
    builder.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), builder.__dict__)
    config, files, snapshots = builder.prepare_payload()
    reviewed = {
        name: binding(snapshots.get(ROOT / name), ROOT / name) for name in REVIEWED
    }
    review_raw = snapshots.get(ROOT / "code-review-v1.json")
    validate_review(json.loads(review_raw), reviewed)
    files.update(
        {
            "collect_capture.py": snapshots.get(ROOT / "collect_capture.py"),
            "operate_capture.py": snapshots.get(ROOT / "operate_capture.py"),
            "code-review-v1.json": review_raw,
            "protocol-gh200-v1.json": canonical(config),
        }
    )
    if len(files) != 20:
        raise ValueError("exact20 metadata/code payload required")
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(builder.REMOTE),
        "contains_tensors": False,
        "files": {
            name: binding(value, builder.REMOTE / name)
            for name, value in sorted(files.items())
        },
    }
    outputs = {
        "protocol-gh200-v1.json": files["protocol-gh200-v1.json"],
        "upload-manifest-v1.json": canonical(manifest),
        "code-config-data-v1.tar.gz": archive(files),
    }
    receipt = {
        "config": binding(
            outputs["protocol-gh200-v1.json"], ROOT / "protocol-gh200-v1.json"
        ),
        "manifest": binding(
            outputs["upload-manifest-v1.json"], ROOT / "upload-manifest-v1.json"
        ),
        "archive": binding(
            outputs["code-config-data-v1.tar.gz"], ROOT / "code-config-data-v1.tar.gz"
        ),
        "files": 20,
        "new_tensor_files": 0,
        "new_tensor_bytes": 0,
        **builder.FLAGS,
    }
    outputs["bundle-receipt-v1.json"] = canonical(receipt)
    if (ROOT / "upload-v1").exists() or any((ROOT / name).exists() for name in outputs):
        raise FileExistsError("one-shot bundle output already exists")
    snapshots.revalidate()
    (ROOT / "upload-v1").mkdir()
    for name, value in sorted(files.items()):
        write_once(ROOT / "upload-v1" / name, value)
    for name, value in outputs.items():
        if name != "bundle-receipt-v1.json":
            write_once(ROOT / name, value)
    snapshots.revalidate()
    # Receipt last: partial state is retained explicitly, never overwritten.
    write_once(ROOT / "bundle-receipt-v1.json", outputs["bundle-receipt-v1.json"])
    return receipt


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
