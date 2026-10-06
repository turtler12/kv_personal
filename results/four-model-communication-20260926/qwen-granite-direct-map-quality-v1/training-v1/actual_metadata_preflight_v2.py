#!/usr/bin/env python3
"""Add the one missing accepted roster-manifest mapping to the frozen preflight."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from types import ModuleType
from typing import Any


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "actual_metadata_preflight.py"
BASE_SHA256 = "647ec7b97bd049a758b54424db384dcf074a22b4112f746c1db34557a060134a"
FAILURE = ROOT / "actual-metadata-preflight-v1-failure.json"
FAILURE_SHA256 = "9d9bbb8142e216c91707ce041d6fab519b8951efe898e1ee9af6a6087ab1a95e"
REMOTE_ROSTER = (
    "/home/ubuntu/model-mesh-20260926/"
    "qwen-granite-adapter-fit-map-retry-v1/code-v1/roster-manifest-v1.json"
)
LOCAL_ROSTER = (
    ROOT.parents[1]
    / "qwen-granite-adapter-fit-map-retry-v1/upload-v1/roster-manifest-v1.json"
)
ROSTER_SHA256 = "a7c43d9e492ab035dc117283650b34b4b742a9a843de06c2d1f3418b7d7006a3"
ROSTER_BYTES = 11_981


def _identity(row: os.stat_result) -> tuple[int, int, int, int]:
    return row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns


def snapshot(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise RuntimeError("regular reviewed input required")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = path.lstat()
    finally:
        os.close(descriptor)
    if (
        _identity(before) != _identity(after)
        or _identity(after) != _identity(current)
        or len(raw) != after.st_size
    ):
        raise RuntimeError("reviewed input changed during same-FD read")
    return raw


def _binding_ok(record: Any, raw: bytes, path: str) -> bool:
    return isinstance(record, dict) and record == {
        "path": path,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def load_frozen_preflight(
    base_path: Path = BASE, failure_path: Path = FAILURE
) -> ModuleType:
    base_raw = snapshot(base_path)
    failure_raw = snapshot(failure_path)
    if hashlib.sha256(base_raw).hexdigest() != BASE_SHA256:
        raise RuntimeError("frozen v1 preflight changed")
    if hashlib.sha256(failure_raw).hexdigest() != FAILURE_SHA256:
        raise RuntimeError("v1 failure evidence changed")
    failure = json.loads(failure_raw)
    if (
        failure.get("schema")
        != "qwen-granite-direct-map-quality-local-preflight-failure/v1"
        or failure.get("code_sha256") != BASE_SHA256
        or failure.get("missing_local_metadata_mapping") != REMOTE_ROSTER
        or failure.get("gpu_started") is not False
        or failure.get("tensor_files_hashed") != 0
        or failure.get("tensor_values_loaded") != 0
    ):
        raise RuntimeError("v1 failure does not authorize the narrow mapping repair")
    module = ModuleType("direct_map_actual_metadata_preflight_v1_frozen")
    module.__file__ = str(base_path)
    exec(compile(base_raw, str(base_path), "exec"), module.__dict__)
    return module


def install_roster_mapping(base: ModuleType) -> None:
    original = getattr(base, "remap_bindings")

    def remap(value: Any, staged: Path, members: set[str]) -> None:
        original(value, staged, members)

        def visit(row: Any) -> None:
            if isinstance(row, dict):
                if (
                    set(row) == {"path", "bytes", "sha256"}
                    and row["path"] == REMOTE_ROSTER
                ):
                    raw = snapshot(LOCAL_ROSTER)
                    if (
                        len(raw) != ROSTER_BYTES
                        or hashlib.sha256(raw).hexdigest() != ROSTER_SHA256
                        or not _binding_ok(row, raw, REMOTE_ROSTER)
                    ):
                        raise RuntimeError("accepted roster manifest binding changed")
                    destination = staged / "accepted-roster-manifest-v1.json"
                    if destination.exists():
                        if snapshot(destination) != raw:
                            raise RuntimeError("temporary roster mapping changed")
                    else:
                        descriptor = os.open(
                            destination,
                            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                            0o600,
                        )
                        try:
                            offset = 0
                            while offset < len(raw):
                                written = os.write(descriptor, raw[offset:])
                                if written <= 0:
                                    raise RuntimeError("temporary roster write failed")
                                offset += written
                            os.fsync(descriptor)
                        finally:
                            os.close(descriptor)
                    row["path"] = str(destination)
                    return
                for nested in row.values():
                    visit(nested)
            elif isinstance(row, list):
                for nested in row:
                    visit(nested)

        visit(value)

    setattr(base, "remap_bindings", remap)


def main() -> None:
    base = load_frozen_preflight()
    install_roster_mapping(base)
    base.main()


if __name__ == "__main__":
    main()
