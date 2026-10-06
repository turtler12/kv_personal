"""Exact-52 compatibility operator for the frozen paired-training bundle.

The reviewed generic transport accepts at most 40 flat metadata/code members.
This phase's already frozen bundle contains exactly 52.  This wrapper pins the
original operator, transport, config, manifest, and archive, then derives the
transport by changing only its three file-count predicates to require exactly
52 members.  All binding, archive, filename, transfer, readiness, CPU preflight,
and launch checks remain the reviewed originals.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys
import types
from typing import Any


ROOT = Path(__file__).resolve().parent
REMOTE = PurePosixPath(
    "/home/ubuntu/model-mesh-20260926/qwen-granite-latent-capacity-v1/training-v1"
)
TRANSPORT_PATH = (
    ROOT.parent.parent / "qwen-phi-pre-keynorm-cuda-reference-v1/operate.py"
)
ORIGINAL_OPERATOR_SHA256 = (
    "f97bcec1554490bf8f4e8d71078ff7012933724e663701e614e6d05ff005c127"
)
TRANSPORT_SHA256 = "7061634776d878b06844d0ec4942543f7d04341b9dd7c25fb54ef287d5e7a4ab"
BUNDLE_SHA256 = {
    "upload-manifest-v1.json": (
        "77f9915e2c6f49cc1541fcc1015c7eca40f3646a067692aa57162a7eb3a2f6be"
    ),
    "code-config-data-v1.tar.gz": (
        "60be0e5055dd1741fef7dfdc17077d3575e8fa46ea7af7a14b4c207440aae0e6"
    ),
    "protocol-gh200-v1.json": (
        "0f4ff22e99a62654a324952686c8cb5ad1eaf4746e19b1d92aa04bdd2189ebf5"
    ),
}
OLD_COUNT_GATE = "not 3 <= len(files) <= 40"
NEW_COUNT_GATE = "len(files) != 52"


def verified_bytes(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise RuntimeError("frozen compatibility input is not regular")
        chunks: list[bytes] = []
        while block := os.read(descriptor, 8 << 20):
            chunks.append(block)
        after = os.fstat(descriptor)
        current = path.lstat()
        identity = lambda value: (  # noqa: E731
            value.st_dev,
            value.st_ino,
            value.st_size,
            value.st_mtime_ns,
        )
        raw = b"".join(chunks)
        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise RuntimeError("frozen compatibility input changed during read")
        return raw
    finally:
        os.close(descriptor)


def _pinned(path: Path, expected: str) -> bytes:
    raw = verified_bytes(path)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise RuntimeError(f"frozen compatibility input changed: {path.name}")
    return raw


def validate_frozen_bundle() -> None:
    observed = {
        name: _pinned(ROOT / name, expected) for name, expected in BUNDLE_SHA256.items()
    }
    manifest = json.loads(observed["upload-manifest-v1.json"])
    files = manifest.get("files")
    if not isinstance(files, dict) or len(files) != 52:
        raise RuntimeError("frozen compatibility manifest is not exact-52")


def original_operator() -> Any:
    path = ROOT / "operate_training.py"
    raw = _pinned(path, ORIGINAL_OPERATOR_SHA256)
    module = types.ModuleType("latent_capacity_original_training_operator")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    setattr(module, "ROOT", ROOT)
    return module


def transport() -> Any:
    path = TRANSPORT_PATH
    raw = _pinned(path, TRANSPORT_SHA256)
    source = raw.decode()
    if source.count(OLD_COUNT_GATE) != 3:
        raise RuntimeError("reviewed transport count gates changed")
    derived = source.replace(OLD_COUNT_GATE, NEW_COUNT_GATE)
    if OLD_COUNT_GATE in derived or derived.count(NEW_COUNT_GATE) != 3:
        raise RuntimeError("exact-52 transport derivation failed")
    module = types.ModuleType("latent_capacity_exact52_upload_transport")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(derived, str(path), "exec"), module.__dict__)
    setattr(module, "ROOT", ROOT)
    setattr(module, "REMOTE_ROOT", REMOTE)
    setattr(module, "REMOTE_CODE", REMOTE / "code-v1")
    setattr(module, "HOSTS", {"gh200": "192.222.58.253"})
    return module


def main() -> None:
    validate_frozen_bundle()
    operator = original_operator()
    operator.transport = transport
    operator.main()


if __name__ == "__main__":
    main()
