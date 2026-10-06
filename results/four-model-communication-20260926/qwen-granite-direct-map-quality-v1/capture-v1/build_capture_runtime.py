"""Derive the direct-map capture runtime from two exact accepted sources."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
from typing import Any

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1]
BASE = RESULTS / "qwen-granite-cache-supervision-v1/capture-v1"
CAPTURE_SOURCE = BASE / "capture_phase.py"
LAUNCH_SOURCE = BASE / "launch_capture.py"
CAPTURE_SHA256 = "cac0f798620b2c279924cec121a6942739e04ecace53d44168f44df0a5dbaa36"
LAUNCH_SHA256 = "0b4584783d0020995652d271b7d19dea240069d90ae0fd1df9c4719c184be0d5"
PROPOSAL_SHA256 = "4da9de447b331cc6326f4a5bc9d9ae9434b41fdc735f781ba018f7f4776b4797"
PROPOSAL_REVIEW_SHA256 = (
    "9e258a0f7855bdb81d3f04dd5cc1d9a399ec5104237291d6c9f42310ced60a06"
)
OLD_DATA_SHA256 = "07a16b5d45157d8125ea93f1eb735a9badccab204aee8b47f5786bdd39b54907"
OLD_ACCEPTANCE_SHA256 = (
    "7b71117475c7bffb8f6252acdae10365f24b1e2cfe47928a4812b8acf635973d"
)


class BuildError(RuntimeError):
    pass


def read_exact(path: Path, expected_sha256: str) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise BuildError("regular nonsymlink source required")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1 << 20):
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()

    def identity(value: os.stat_result) -> tuple[int, int, int, int]:
        return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns

    raw = b"".join(chunks)
    if (
        identity(before) != identity(after)
        or identity(after) != identity(current)
        or len(raw) != after.st_size
        or hashlib.sha256(raw).hexdigest() != expected_sha256
    ):
        raise BuildError("accepted capture runtime source changed")
    return raw


def _digest(value: str, label: str) -> str:
    if len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise BuildError("invalid " + label + " digest")
    return value


def _replace(raw: bytes, old: str, new: str, count: int) -> bytes:
    source = old.encode()
    if raw.count(source) != count:
        raise BuildError(f"expected {count} occurrences of {old!r}")
    return raw.replace(source, new.encode())


def _capture_replacements(
    data_sha256: str, acceptance_sha256: str
) -> tuple[tuple[str, str, int], ...]:
    proposal_old = """        approval.get("schema")
        != "qwen-granite-cache-supervision-proposal-independent-review/v1"
        or approval.get("verdict")
        != "APPROVE_PROSPECTIVE_CACHE_SUPERVISION_PROPOSAL_ONLY"
        or approval.get("approved") is not True
        or not _same_content(approval.get("proposal"), config["proposal"])"""
    proposal_new = """        approval.get("schema_version") != 1
        or approval.get("verdict") != "APPROVE_PROSPECTIVE_CPU_PREFLIGHT"
        or approval.get("gpu_authorized_by_this_receipt") is not False
        or not _same_content(approval.get("proposal"), config["proposal"])"""
    return (
        (
            "qwen-granite-cache-supervision-source",
            "qwen-granite-direct-map-quality-source",
            16,
        ),
        (
            "qwen-granite-cache-supervision-cases/v1",
            "qwen-granite-direct-map-quality-cases/v1",
            1,
        ),
        (
            "qwen-granite-cache-supervision-cohort-independent-acceptance/v1",
            "qwen-granite-direct-map-quality-cohort-independent-acceptance/v1",
            1,
        ),
        (
            "ACCEPT_FROZEN_CACHE_SUPERVISION_COHORT",
            "ACCEPT_FROZEN_DIRECT_MAP_QUALITY_COHORT",
            1,
        ),
        (
            "/qwen-granite-cache-supervision-v1/capture-v1",
            "/qwen-granite-direct-map-quality-v1/capture-v1",
            1,
        ),
        (
            "cache_supervision_fresh_dev_source_capture",
            "direct_map_quality_fresh_dev_source_capture",
            1,
        ),
        ("cache-supervision DEV cohort", "direct-map-quality DEV cohort", 1),
        (
            "95ed51b56cd9c33267a1c9fbfefff1e268e9fe35cea6f48739d20192944e5093",
            PROPOSAL_SHA256,
            1,
        ),
        (
            "f7cf1dc264afa8a4ba966effbd11a463d98cc8199e03135238dad4ac8dd629ec",
            PROPOSAL_REVIEW_SHA256,
            1,
        ),
        (OLD_DATA_SHA256, data_sha256, 1),
        (OLD_ACCEPTANCE_SHA256, acceptance_sha256, 1),
        (proposal_old, proposal_new, 1),
    )


def _launcher_replacements() -> tuple[tuple[str, str, int], ...]:
    return (
        (
            "qwen-granite-cache-supervision-source",
            "qwen-granite-direct-map-quality-source",
            3,
        ),
        (
            "/qwen-granite-cache-supervision-v1/capture-v1",
            "/qwen-granite-direct-map-quality-v1/capture-v1",
            1,
        ),
        (
            "fixed primary-capacity fresh-DEV source capture",
            "fixed direct-map-quality fresh-DEV source capture",
            1,
        ),
    )


def _derive(raw: bytes, replacements: tuple[tuple[str, str, int], ...]) -> bytes:
    derived = raw
    for old, new, count in replacements:
        derived = _replace(derived, old, new, count)
    compile(derived, "<derived-capture-runtime>", "exec")
    return derived


def build_capture_runtime(
    *, data_sha256: str, acceptance_sha256: str
) -> dict[str, bytes]:
    data_digest = _digest(data_sha256, "cohort")
    acceptance_digest = _digest(acceptance_sha256, "cohort acceptance")
    capture = read_exact(CAPTURE_SOURCE, CAPTURE_SHA256)
    launcher = read_exact(LAUNCH_SOURCE, LAUNCH_SHA256)
    return {
        "capture_phase.py": _derive(
            capture, _capture_replacements(data_digest, acceptance_digest)
        ),
        "launch_capture.py": _derive(launcher, _launcher_replacements()),
    }


def bindings(runtime: dict[str, bytes]) -> dict[str, dict[str, Any]]:
    if set(runtime) != {"capture_phase.py", "launch_capture.py"}:
        raise BuildError("exact derived runtime inventory required")
    return {
        name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        for name, raw in sorted(runtime.items())
    }
