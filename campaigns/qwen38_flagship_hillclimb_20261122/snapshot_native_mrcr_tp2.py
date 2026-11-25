#!/usr/bin/env python3
"""Snapshot the exact completed native MRCR TP2 RowLog family locally.

The pinned TP2 plan defines one canonical native MRCR result family. This tool
copies its base and shard 0 byte-for-byte into a new preservation root, verifies
that their disjoint row union completes the frozen plan, and writes the standard
preserved-root checksum record. It never reads from or contacts a remote host.
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import json
import os
import shutil
import stat
import sys
import tempfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from campaigns.qwen38_flagship_hillclimb_20261122 import build_tp2_execution_root as builder
from campaigns.qwen38_flagship_hillclimb_20261122 import write_preserved_root_checksums

FORMAT = "qwen38-native-mrcr-tp2-snapshot-v1"
NATIVE_RELATIVE = Path(
    "results/parity_mrcr200@off/native/qwen3.8-27b/5513c3da75df92dd.jsonl"
)
SHARD_RELATIVE = NATIVE_RELATIVE.with_name(f"{NATIVE_RELATIVE.stem}.shard0.jsonl")


class SnapshotError(RuntimeError):
    """The local native MRCR snapshot contract was not satisfied safely."""


def _identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns)


def _regular(root: Path, relative: Path) -> Path:
    if relative.is_absolute() or ".." in relative.parts:
        raise SnapshotError(f"unsafe relative path: {relative}")
    current = root
    if current.is_symlink() or not current.is_dir():
        raise SnapshotError(f"source root must be a real directory: {root}")
    for part in relative.parts:
        current /= part
        try:
            info = current.lstat()
        except OSError as exc:
            raise SnapshotError(f"cannot inspect source path {current}: {exc}") from exc
        if stat.S_ISLNK(info.st_mode):
            raise SnapshotError(f"refusing symlink in source path: {current}")
    if not stat.S_ISREG(info.st_mode):
        raise SnapshotError(f"source must be a regular file: {current}")
    return current


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as handle:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise SnapshotError(f"source is not regular: {path}")
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
            after = os.fstat(handle.fileno())
    except OSError as exc:
        raise SnapshotError(f"cannot checksum source {path}: {exc}") from exc
    if _identity(before) != _identity(after):
        raise SnapshotError(f"source changed while checksumming: {path}")
    return digest.hexdigest()


def _read_rowlog(path: Path) -> tuple[bytes, list[dict[str, Any]]]:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise SnapshotError(f"cannot read RowLog {path}: {exc}") from exc
    if not data or not data.endswith(b"\n"):
        raise SnapshotError(f"empty or torn RowLog: {path}")
    lines = data.splitlines(keepends=True)
    values: list[Any] = []
    for number, line in enumerate(lines, 1):
        try:
            values.append(json.loads(line))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SnapshotError(f"malformed JSON at {path}:{number}: {exc}") from exc
    first = values[0]
    if not isinstance(first, dict) or set(first) != {"header"} or not isinstance(first["header"], dict):
        raise SnapshotError(f"invalid RowLog header: {path}")
    if first["header"].get("result_key") != NATIVE_RELATIVE.stem:
        raise SnapshotError(f"RowLog result_key mismatch: {path}")
    rows: list[dict[str, Any]] = []
    for number, value in enumerate(values[1:], 2):
        if not isinstance(value, dict) or not isinstance(value.get("rid"), str):
            raise SnapshotError(f"invalid RowLog row at {path}:{number}")
        rows.append(value)
    duplicates = sorted(rid for rid, count in Counter(row["rid"] for row in rows).items() if count != 1)
    if duplicates:
        raise SnapshotError(f"duplicate rows in {path}: {duplicates[:3]}")
    return lines[0], rows


def _expected_rids(plan_path: Path) -> set[str]:
    try:
        plan = builder._load_plan(plan_path)
        builder._validate_plan_contract(plan)
    except builder.BuildError as exc:
        raise SnapshotError(str(exc)) from exc
    native_cells = [cell for cell in plan["cells"] if cell.get("canonical_result_relative") == NATIVE_RELATIVE.as_posix()]
    if not native_cells:
        raise SnapshotError("pinned TP2 plan is missing the native MRCR family")
    expected: set[str] = set()
    for cell in native_cells:
        pass_name = "retry" if cell.get("source_kind") == "retry" else "first"
        for unit in cell.get("units", []):
            rid = f"{unit['id']}|{pass_name}"
            if rid in expected:
                raise SnapshotError(f"duplicate logical row in pinned TP2 plan: {rid}")
            expected.add(rid)
    if len(expected) != 98:
        raise SnapshotError(f"pinned native MRCR inventory changed: expected 98 rows, got {len(expected)}")
    return expected


def _copy_exact(source: Path, destination: Path, digest: str) -> int:
    before = source.lstat()
    identity = _identity(before)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as input_file, destination.open("xb") as output_file:
        shutil.copyfileobj(input_file, output_file, length=1024 * 1024)
        output_file.flush()
        os.fsync(output_file.fileno())
    if _identity(source.lstat()) != identity or _sha256(source) != digest:
        raise SnapshotError(f"source changed while copying: {source}")
    if _sha256(destination) != digest:
        raise SnapshotError(f"snapshot checksum mismatch: {destination}")
    return before.st_size


def _rename_noreplace(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(source), os.fsencode(destination)
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        result = libc.renamex_np(src, dst, 0x00000004)
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        result = libc.renameat2(-100, src, -100, dst, 1)
    else:
        if destination.exists() or destination.is_symlink():
            raise SnapshotError(f"destination already exists: {destination}")
        os.rename(source, destination)
        return
    if result != 0:
        error = ctypes.get_errno()
        if error in {errno.EEXIST, errno.ENOTEMPTY}:
            raise SnapshotError(f"destination already exists: {destination}")
        raise SnapshotError(f"cannot commit destination {destination}: {os.strerror(error)}")


def snapshot(*, source_root: Path, plan_path: Path, destination: Path,
             checksum_record: Path) -> dict[str, Any]:
    """Create one immutable, materializer-compatible native MRCR snapshot."""
    expected = _expected_rids(plan_path)
    source_root = source_root.resolve()
    base = _regular(source_root, NATIVE_RELATIVE)
    shard = _regular(source_root, SHARD_RELATIVE)
    result_dir = base.parent
    observed = sorted(result_dir.glob(f"{NATIVE_RELATIVE.stem}.shard*.jsonl"))
    if observed != [shard]:
        raise SnapshotError(f"unexpected native MRCR shards: {observed}")
    base_header, base_rows = _read_rowlog(base)
    shard_header, shard_rows = _read_rowlog(shard)
    if base_header != shard_header:
        raise SnapshotError("native MRCR base/shard headers disagree")
    all_rids = [row["rid"] for row in base_rows + shard_rows]
    duplicates = sorted(rid for rid, count in Counter(all_rids).items() if count != 1)
    if duplicates:
        raise SnapshotError(f"ambiguous duplicate native MRCR rows: {duplicates[:3]}")
    observed_rids = set(all_rids)
    missing = sorted(expected - observed_rids)
    if missing:
        raise SnapshotError(f"native MRCR coverage mismatch: missing={missing[:3]}")

    destination, checksum_record = destination.absolute(), checksum_record.absolute()
    for path, label in ((destination, "destination"), (checksum_record, "checksum record")):
        if path.exists() or path.is_symlink():
            raise SnapshotError(f"{label} already exists: {path}")
        if path.parent.is_symlink() or not path.parent.is_dir():
            raise SnapshotError(f"{label} parent must be a real existing directory: {path.parent}")
    if checksum_record.is_relative_to(destination):
        raise SnapshotError("checksum record must be outside the snapshot root")

    sources = [(base, NATIVE_RELATIVE, _sha256(base)), (shard, SHARD_RELATIVE, _sha256(shard))]
    stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}.snapshotting-", dir=destination.parent))
    committed = False
    artifacts: list[dict[str, Any]] = []
    try:
        for source, relative, digest in sources:
            size = _copy_exact(source, stage / relative, digest)
            artifacts.append({"path": relative.as_posix(), "bytes": size, "sha256": digest})
        _rename_noreplace(stage, destination)
        committed = True
        try:
            record = write_preserved_root_checksums.write_record(destination, checksum_record)
        except (OSError, write_preserved_root_checksums.PreservationError) as exc:
            raise SnapshotError(f"cannot write snapshot checksum record: {exc}") from exc
    except BaseException:
        if committed:
            shutil.rmtree(destination, ignore_errors=True)
        raise
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return {
        "format": FORMAT,
        "destination": str(destination),
        "checksum_record": str(checksum_record),
        "inventory_sha256": record["inventory_sha256"],
        "completed_logical": len(expected),
        "artifacts": artifacts,
        "row_normalization": False,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--checksum-record", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        report = snapshot(**vars(parse_args(argv)))
    except SnapshotError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
