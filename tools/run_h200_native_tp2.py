#!/usr/bin/env python3
"""Run a frozen set of exactly 98 local native TP2 evaluation units on H200s.

This wrapper intentionally delegates evaluation to the ordinary KVT CLI. It does
not construct result paths or keys and never rewrites result RowLogs, so canonical
``result_key`` generation, torn-tail recovery, deduplication, and retry semantics
remain owned by :mod:`kvt.evals.run` and :mod:`kvt.store.rowlog`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from kvt.store.rowlog import read_with_shards

UNIT_COUNT = 98
KEY = re.compile(r"^[0-9a-f]{16}$")
FORBIDDEN_ENV = ("OPENAI_API_BASE", "OPENAI_BASE_URL", "OPENROUTER_API_KEY")
FORBIDDEN_ARG = re.compile(
    r"(^|[^a-z])(ssh|scp|sftp|rsync|curl|wget)([^a-z]|$)|(?:https?|ssh)://",
    re.IGNORECASE,
)


class GuardError(RuntimeError):
    """The frozen local-H200 execution contract was not met."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def in_jupyter() -> bool:
    """Return true for kernels even when IPython is not importable in this process."""
    if "ipykernel" in sys.modules or os.environ.get("JPY_PARENT_PID"):
        return True
    return any(key.startswith("JUPYTER_") for key in os.environ)


def gpu_names() -> list[str]:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def guard_host(*, allow_non_h200: bool = False) -> list[str]:
    if in_jupyter():
        raise GuardError("refusing TP2 launch from Jupyter; run this file from a terminal")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        raise GuardError("CUDA_VISIBLE_DEVICES must pin exactly two H200 GPUs")
    devices = [part.strip() for part in visible.split(",") if part.strip()]
    if len(devices) != 2 or len(set(devices)) != 2:
        raise GuardError("CUDA_VISIBLE_DEVICES must contain exactly two distinct GPUs")
    try:
        names = gpu_names()
    except (OSError, subprocess.SubprocessError) as exc:
        raise GuardError(f"cannot inspect GPUs with nvidia-smi: {exc}") from exc
    if len(names) != 2:
        raise GuardError(f"expected two visible GPUs, found {len(names)}: {names}")
    if not allow_non_h200 and any("H200" not in name.upper() for name in names):
        raise GuardError(f"all visible GPUs must be NVIDIA H200s, found: {names}")
    return names


def load_manifest(path: Path, expected_sha256: str) -> dict[str, Any]:
    actual = sha256(path)
    if actual != expected_sha256.lower():
        raise GuardError(f"manifest checksum mismatch: expected {expected_sha256}, got {actual}")
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or raw.get("format") != "kvt-h200-native-tp2-v1":
        raise GuardError("manifest format must be kvt-h200-native-tp2-v1")
    units = raw.get("units")
    if not isinstance(units, list) or len(units) != UNIT_COUNT:
        raise GuardError(f"manifest must contain exactly {UNIT_COUNT} units")
    ids: set[str] = set()
    for index, unit in enumerate(units):
        validate_unit(unit, index=index, ids=ids)
    return raw


def validate_unit(raw: object, *, index: int, ids: set[str]) -> None:
    if not isinstance(raw, dict):
        raise GuardError(f"unit {index} is not an object")
    uid = raw.get("id")
    if not isinstance(uid, str) or not uid or uid in ids:
        raise GuardError(f"unit {index} has a missing or duplicate id")
    ids.add(uid)
    result_key = raw.get("result_key")
    if not isinstance(result_key, str) or not KEY.fullmatch(result_key):
        raise GuardError(f"unit {uid} has a non-canonical result_key")
    rowlog = raw.get("rowlog")
    rowlog_path = Path(rowlog) if isinstance(rowlog, str) else None
    if (
        rowlog_path is None
        or rowlog_path.is_absolute()
        or ".." in rowlog_path.parts
        or rowlog_path.name != f"{result_key}.jsonl"
    ):
        raise GuardError(f"unit {uid} RowLog must be a relative canonical result-key path")
    argv = raw.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(arg, str) and arg for arg in argv):
        raise GuardError(f"unit {uid} argv must be a non-empty string list")
    joined = " ".join(argv)
    if FORBIDDEN_ARG.search(joined):
        raise GuardError(f"unit {uid} attempts remote execution")
    try:
        tp_index = argv.index("--tensor-parallel")
        tp_value = argv[tp_index + 1]
    except (ValueError, IndexError):
        tp_value = None
    if tp_value != "2":
        raise GuardError(f"unit {uid} must explicitly request tensor_parallel 2")
    expected = raw.get("expected_rids")
    if not isinstance(expected, list) or not expected or not all(isinstance(rid, str) and rid for rid in expected):
        raise GuardError(f"unit {uid} must pin its non-empty expected_rids")
    if len(expected) != len(set(expected)):
        raise GuardError(f"unit {uid} has duplicate expected_rids")


def completed(unit: Mapping[str, Any], root: Path) -> bool:
    """Use canonical RowLog union semantics to decide whether a unit can be skipped."""
    path = root / str(unit["rowlog"])
    if not path.exists():
        return False
    _header, rows = read_with_shards(path)
    return set(unit["expected_rids"]).issubset(rows)


def clean_environment() -> dict[str, str]:
    env = os.environ.copy()
    for key in FORBIDDEN_ENV:
        env.pop(key, None)
    env["KVT_NO_REMOTE"] = "1"
    env["KVT_TENSOR_PARALLEL"] = "2"
    return env


def run(manifest: Mapping[str, Any], *, root: Path, dry_run: bool = False) -> int:
    env = clean_environment()
    for unit in manifest["units"]:
        if completed(unit, root):
            print(f"SKIP complete {unit['id']}", flush=True)
            continue
        argv = list(unit["argv"])
        print("RUN " + subprocess.list2cmdline(argv), flush=True)
        if dry_run:
            continue
        result = subprocess.run(argv, cwd=root, env=env, check=False)
        if result.returncode:
            return result.returncode
        if not completed(unit, root):
            raise GuardError(f"unit {unit['id']} exited zero without completing its RowLog")
    return 0


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--manifest", type=Path, required=True)
    out.add_argument("--manifest-sha256", required=True, help="required SHA-256 pin, never inferred")
    out.add_argument("--root", type=Path, default=Path.cwd())
    out.add_argument("--dry-run", action="store_true")
    out.add_argument("--allow-non-h200", action="store_true", help=argparse.SUPPRESS)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    guard_host(allow_non_h200=args.allow_non_h200)
    manifest = load_manifest(args.manifest, args.manifest_sha256)
    return run(manifest, root=args.root.resolve(), dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
