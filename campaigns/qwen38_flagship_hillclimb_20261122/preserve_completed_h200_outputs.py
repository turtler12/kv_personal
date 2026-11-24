#!/usr/bin/env python3
"""Preserve completed H200 outputs without creating mapped-union conflicts.

The native TP2 shard remains at its exact canonical KVT-relative path. The
single H200 mapped LongBench2 test RowLog is retained only below ``evidence/``.
All inputs are local, checksum-pinned regular files. New outputs are exclusive.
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
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from campaigns.qwen38_flagship_hillclimb_20261122 import write_preserved_root_checksums

FORMAT = "qwen38-post-completion-h200-preservation-v1"
SUMMARY_FORMAT = "qwen38-native-tp2-h200-execution-summary-v1"
NATIVE_RELATIVE = Path(
    "results/parity_mrcr200@off/native/qwen3.8-27b/5513c3da75df92dd.shard0.jsonl"
)
MAPPED_CANONICAL_RELATIVE = Path(
    "results/parity_longbench2_200@off/mapped/"
    "qwen3.5-4b__qwen3.8-27b/65bbdeca3de943e1.shard0.jsonl"
)
MAPPED_EVIDENCE_RELATIVE = Path("evidence/h200-mapped-longbench2") / MAPPED_CANONICAL_RELATIVE


class PreservationError(RuntimeError):
    """The local H200 preservation contract was not satisfied safely."""


def _pin(value: str, label: str) -> str:
    digest = value.lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise PreservationError(f"{label} must be exactly 64 hexadecimal characters")
    return digest


def _regular(path: Path, label: str) -> os.stat_result:
    try:
        info = path.lstat()
    except OSError as exc:
        raise PreservationError(f"cannot inspect {label} {path}: {exc}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise PreservationError(f"{label} must be a regular file, not a symlink or special file: {path}")
    return info


def _identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as handle:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise PreservationError(f"source is not regular: {path}")
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
            after = os.fstat(handle.fileno())
    except OSError as exc:
        raise PreservationError(f"cannot checksum {path}: {exc}") from exc
    if _identity(before) != _identity(after):
        raise PreservationError(f"source changed while checksumming: {path}")
    return digest.hexdigest()


def _source_file(root: Path, relative: Path, label: str) -> Path:
    current = root
    for part in relative.parts:
        current = current / part
        try:
            info = current.lstat()
        except OSError as exc:
            raise PreservationError(f"cannot inspect {label} path {current}: {exc}") from exc
        if stat.S_ISLNK(info.st_mode):
            raise PreservationError(f"refusing symlink in {label} path: {current}")
    _regular(current, label)
    return current


def _load_summary(path: Path) -> Mapping[str, Any]:
    _regular(path, "completion summary")
    try:
        value = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreservationError(f"cannot read completion summary {path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise PreservationError("completion summary must be a JSON object")
    expected = {
        "format": SUMMARY_FORMAT,
        "planned_logical": 98,
        "completed_logical": 98,
        "logical_coverage_exact": True,
        "result_key": "5513c3da75df92dd",
        "rowlog_shard": 0,
        "rowlog_n_shards": 1,
    }
    for key, required in expected.items():
        if value.get(key) != required:
            raise PreservationError(f"completion summary has unexpected {key}: {value.get(key)!r}")
    return value


def _validate_rowlog(path: Path, result_key: str, *, exactly_one_row: bool) -> None:
    data = path.read_bytes()
    if not data or not data.endswith(b"\n"):
        raise PreservationError(f"empty or torn RowLog: {path}")
    try:
        rows = [json.loads(line) for line in data.splitlines()]
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreservationError(f"malformed RowLog {path}: {exc}") from exc
    first = rows[0]
    if not isinstance(first, dict) or set(first) != {"header"} or not isinstance(first["header"], dict):
        raise PreservationError(f"invalid RowLog header: {path}")
    if first["header"].get("result_key") != result_key:
        raise PreservationError(f"RowLog result_key mismatch: {path}")
    if exactly_one_row and len(rows) != 2:
        raise PreservationError(f"mapped H200 evidence must contain exactly one result row: {path}")
    if len(rows) < 2 or any(not isinstance(row, dict) or not isinstance(row.get("rid"), str) for row in rows[1:]):
        raise PreservationError(f"RowLog contains malformed result rows: {path}")


def _copy_pinned(source: Path, destination: Path, expected: str) -> tuple[tuple[int, int, int, int, int], int]:
    before = _regular(source, "source")
    identity = _identity(before)
    actual = _sha256(source)
    if actual != expected:
        raise PreservationError(f"source checksum mismatch for {source}: expected {expected}, got {actual}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as input_file, destination.open("xb") as output_file:
        shutil.copyfileobj(input_file, output_file, length=1024 * 1024)
        output_file.flush()
        os.fsync(output_file.fileno())
    if _identity(_regular(source, "source")) != identity:
        raise PreservationError(f"source changed while copying: {source}")
    copied = _sha256(destination)
    if copied != expected:
        raise PreservationError(f"preserved checksum mismatch for {destination}: expected {expected}, got {copied}")
    return identity, before.st_size


def _rename_noreplace(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    source_bytes, destination_bytes = os.fsencode(source), os.fsencode(destination)
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        result = libc.renamex_np(source_bytes, destination_bytes, 0x00000004)
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        result = libc.renameat2(-100, source_bytes, -100, destination_bytes, 1)
    else:
        if destination.exists() or destination.is_symlink():
            raise PreservationError(f"destination already exists: {destination}")
        os.rename(source, destination)
        return
    if result != 0:
        error = ctypes.get_errno()
        if error in {errno.EEXIST, errno.ENOTEMPTY}:
            raise PreservationError(f"destination already exists: {destination}")
        raise PreservationError(f"cannot commit destination {destination}: {os.strerror(error)}")


def preserve(*, source_root: Path, completion_summary: Path, destination: Path,
             checksum_record: Path, expected_native_sha256: str,
             expected_mapped_sha256: str) -> dict[str, Any]:
    """Create one immutable conflict-free root and its canonical checksum record."""
    native_pin = _pin(expected_native_sha256, "native SHA-256")
    mapped_pin = _pin(expected_mapped_sha256, "mapped SHA-256")
    if source_root.is_symlink() or not source_root.is_dir():
        raise PreservationError(f"source root must be a real directory: {source_root}")
    source_root = source_root.resolve()
    summary = completion_summary.absolute()
    _load_summary(summary)
    destination = destination.absolute()
    checksum_record = checksum_record.absolute()
    if destination.exists() or destination.is_symlink():
        raise PreservationError(f"destination already exists: {destination}")
    if checksum_record.exists() or checksum_record.is_symlink():
        raise PreservationError(f"checksum record already exists: {checksum_record}")
    if destination == checksum_record or checksum_record.is_relative_to(destination):
        raise PreservationError("checksum record must be outside the preserved root")
    parent = destination.parent
    if parent.is_symlink() or not parent.is_dir():
        raise PreservationError(f"destination parent must be a real existing directory: {parent}")
    record_parent = checksum_record.parent
    if record_parent.is_symlink() or not record_parent.is_dir():
        raise PreservationError(f"checksum-record parent must be a real existing directory: {record_parent}")

    native_source = _source_file(source_root, NATIVE_RELATIVE, "native source")
    mapped_source = _source_file(source_root, MAPPED_CANONICAL_RELATIVE, "mapped source")
    _validate_rowlog(native_source, "5513c3da75df92dd", exactly_one_row=False)
    _validate_rowlog(mapped_source, "65bbdeca3de943e1", exactly_one_row=True)

    stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}.preserving-", dir=parent))
    committed = False
    try:
        native_identity, native_bytes = _copy_pinned(stage_source := native_source, stage / NATIVE_RELATIVE, native_pin)
        mapped_identity, mapped_bytes = _copy_pinned(mapped_source, stage / MAPPED_EVIDENCE_RELATIVE, mapped_pin)
        if (stage / MAPPED_CANONICAL_RELATIVE).exists():
            raise PreservationError("mapped H200 evidence escaped into its canonical union path")
        if _identity(_regular(stage_source, "native source")) != native_identity or _sha256(stage_source) != native_pin:
            raise PreservationError("native source changed before commit")
        if _identity(_regular(mapped_source, "mapped source")) != mapped_identity or _sha256(mapped_source) != mapped_pin:
            raise PreservationError("mapped source changed before commit")
        _rename_noreplace(stage, destination)
        committed = True
        try:
            checksum = write_preserved_root_checksums.write_record(destination, checksum_record)
        except (OSError, write_preserved_root_checksums.PreservationError) as exc:
            raise PreservationError(f"cannot write preserved-root checksum record: {exc}") from exc
        receipt = {
            "format": FORMAT,
            "source_root": str(source_root),
            "completion_summary": str(summary),
            "destination": str(destination),
            "checksum_record": str(checksum_record),
            "inventory_sha256": checksum["inventory_sha256"],
            "native": {"path": NATIVE_RELATIVE.as_posix(), "sha256": native_pin, "bytes": native_bytes},
            "mapped_evidence": {
                "path": MAPPED_EVIDENCE_RELATIVE.as_posix(), "sha256": mapped_pin, "bytes": mapped_bytes,
            },
            "mapped_canonical_path_present": False,
            "network_contact": False,
        }
        return receipt
    except BaseException:
        if committed:
            shutil.rmtree(destination, ignore_errors=True)
        raise
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--completion-summary", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--checksum-record", required=True, type=Path)
    parser.add_argument("--expected-native-sha256", required=True)
    parser.add_argument("--expected-mapped-sha256", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        receipt = preserve(**vars(parse_args(argv)))
    except PreservationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
