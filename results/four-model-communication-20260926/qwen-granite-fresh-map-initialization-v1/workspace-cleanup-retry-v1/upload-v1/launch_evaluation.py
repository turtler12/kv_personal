"""Reuse the accepted descriptor-bound launcher with diagnostic labels only."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
from types import ModuleType
from typing import Sequence


REFERENCE_SHA256 = "f4ceaa563fa57632077b8bdb52e2d5f4746b09fd5fad82e59edf8a957fcfd118"
OLD_ROOT = (
    "/home/ubuntu/model-mesh-20260926/qwen-granite-direct-map-quality-v1/evaluation-v1"
)
NEW_ROOT = (
    "/home/ubuntu/model-mesh-20260926/"
    "qwen-granite-fresh-map-initialization-v1/screen-workspace-cleanup-retry-v1"
)
OLD_SCHEMA = "qwen-granite-direct-map-quality-evaluation-"
NEW_SCHEMA = "qwen-granite-fresh-map-initialization-screen-"
REMOTE_REFERENCE = Path(OLD_ROOT) / "code-v1/launch_evaluation.py"


def reference_path() -> Path:
    local = Path(__file__).resolve().parents[2] / (
        "qwen-granite-direct-map-quality-v1/evaluation-v1/launch_evaluation.py"
    )
    return local if local.is_file() else REMOTE_REFERENCE


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def verified_source(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("launcher reference must be regular")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(descriptor)
        if (
            _identity(before) != _identity(after)
            or _identity(after) != _identity(path.lstat())
            or len(raw) != after.st_size
            or hashlib.sha256(raw).hexdigest() != REFERENCE_SHA256
        ):
            raise ValueError("accepted launcher reference changed")
        return raw
    finally:
        os.close(descriptor)


def diagnostic_source(raw: bytes) -> str:
    if hashlib.sha256(raw).hexdigest() != REFERENCE_SHA256:
        raise ValueError("accepted launcher reference changed")
    source = raw.decode("utf-8")
    if source.count(OLD_ROOT) != 1 or source.count(OLD_SCHEMA) != 3:
        raise ValueError("launcher label substitution contract changed")
    return source.replace(OLD_ROOT, NEW_ROOT).replace(OLD_SCHEMA, NEW_SCHEMA)


def load_launcher(path: Path | None = None) -> ModuleType:
    selected = reference_path() if path is None else path
    raw = verified_source(selected)
    module = ModuleType("accepted_initialization_screen_launcher")
    module.__file__ = str(selected)
    exec(compile(diagnostic_source(raw), str(selected), "exec"), module.__dict__)
    return module


def main(argv: Sequence[str] | None = None) -> None:
    load_launcher().main(argv)


if __name__ == "__main__":
    main()
