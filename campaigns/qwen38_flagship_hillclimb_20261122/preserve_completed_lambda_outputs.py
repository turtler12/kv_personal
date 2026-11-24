#!/usr/bin/env python3
"""Preserve completed Lambda mapped TP2 RowLogs and executor evidence byte-for-byte."""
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

SUMMARY_FORMAT = "qwen38-tp2-host-execution-summary-v1"
RECEIPT_FORMAT = "qwen38-lambda-mapped-tp2-preservation-v1"
EVIDENCE_DIR = Path("evidence/lambda-tp2-executor")


class PreservationError(RuntimeError):
    """The Lambda preservation contract could not be satisfied safely."""


def _identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns)


def _regular(path: Path, label: str) -> os.stat_result:
    try:
        info = path.lstat()
    except OSError as exc:
        raise PreservationError(f"cannot inspect {label} {path}: {exc}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise PreservationError(f"{label} must be a regular file, not a symlink or special file: {path}")
    return info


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


def _object(path: Path, label: str) -> Mapping[str, Any]:
    _regular(path, label)
    try:
        value = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreservationError(f"cannot read {label} {path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise PreservationError(f"{label} must be a JSON object")
    return value


def _inventory(path: Path) -> list[Mapping[str, Any]]:
    _regular(path, "executor inventory")
    try:
        value = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreservationError(f"cannot read executor inventory {path}: {exc}") from exc
    if not isinstance(value, list) or not value or any(not isinstance(entry, Mapping) for entry in value):
        raise PreservationError("executor inventory must be a non-empty JSON array of objects")
    canonical = sorted(value, key=lambda entry: str(entry.get("label", "")))
    if value != canonical:
        raise PreservationError("executor inventory is not in canonical label order")
    return value


def _validate_summary(summary: Mapping[str, Any], inventory: Sequence[Mapping[str, Any]]) -> None:
    if summary.get("format") != SUMMARY_FORMAT:
        raise PreservationError(f"unexpected executor summary format: {summary.get('format')!r}")
    planned, completed = summary.get("planned_logical"), summary.get("completed_logical")
    if not isinstance(planned, int) or planned <= 0 or completed != planned:
        raise PreservationError(f"executor did not complete its exact plan: planned={planned!r} completed={completed!r}")
    if summary.get("logical_coverage_exact") is not True:
        raise PreservationError("executor summary does not report exact logical coverage")
    expected = hashlib.sha256((json.dumps(list(inventory), sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest()
    if summary.get("inventory_sha256") != expected:
        raise PreservationError("executor summary inventory checksum mismatch")


def _artifacts(source_root: Path, inventory: Sequence[Mapping[str, Any]]) -> list[tuple[Path, Path, str, int]]:
    selected: list[tuple[Path, Path, str, int]] = []
    labels: set[str] = set()
    relatives: set[Path] = set()
    for entry in inventory:
        label, raw_path, digest, size = (entry.get(key) for key in ("label", "path", "sha256", "bytes"))
        if not isinstance(label, str) or not (label.startswith("cell_") and (label.endswith("_base") or "_shard" in label)):
            continue
        if label in labels:
            raise PreservationError(f"duplicate executor artifact label: {label}")
        if not isinstance(raw_path, str) or not Path(raw_path).is_absolute():
            raise PreservationError(f"executor artifact path is not absolute: {raw_path!r}")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise PreservationError(f"invalid executor artifact SHA-256 for {label}")
        if not isinstance(size, int) or size < 1:
            raise PreservationError(f"invalid executor artifact byte count for {label}")
        source = Path(raw_path)
        try:
            relative = source.relative_to(source_root)
        except ValueError as exc:
            raise PreservationError(f"executor artifact is outside source root: {source}") from exc
        if relative.is_absolute() or ".." in relative.parts or relative in relatives:
            raise PreservationError(f"unsafe or duplicate executor artifact path: {relative}")
        if not relative.parts or relative.parts[0] != "results" or source.suffix != ".jsonl":
            raise PreservationError(f"executor artifact is not a canonical result RowLog: {relative}")
        labels.add(label)
        relatives.add(relative)
        selected.append((source, relative, digest, size))
    bases = {relative for _, relative, _, _ in selected if ".shard" not in relative.name}
    shards = {relative for _, relative, _, _ in selected if ".shard" in relative.name}
    if len(bases) != 6 or len(shards) != 6:
        raise PreservationError(
            f"executor inventory must contain the exact six complete base/shard families: "
            f"bases={len(bases)} shards={len(shards)}"
        )
    for shard in shards:
        stem = shard.name.split(".shard", 1)[0]
        base = shard.with_name(f"{stem}.jsonl")
        if base not in bases:
            raise PreservationError(f"orphan executor shard without matching base: {shard}")
    return sorted(selected, key=lambda item: item[1].as_posix())


def _copy_exact(source: Path, destination: Path, digest: str, size: int) -> None:
    before = _regular(source, "executor artifact")
    identity = _identity(before)
    if before.st_size != size or _sha256(source) != digest:
        raise PreservationError(f"executor artifact differs from its inventory: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as input_file, destination.open("xb") as output_file:
        shutil.copyfileobj(input_file, output_file, length=1024 * 1024)
        output_file.flush()
        os.fsync(output_file.fileno())
    if _identity(_regular(source, "executor artifact")) != identity or _sha256(destination) != digest:
        raise PreservationError(f"executor artifact changed during preservation: {source}")


def _rename_noreplace(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(source), os.fsencode(destination)
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        result = libc.renamex_np(src, dst, 0x00000004)
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        result = libc.renameat2(-100, src, -100, dst, 1)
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


def preserve(*, source_root: Path, executor_summary: Path, executor_inventory: Path,
             destination: Path, checksum_record: Path) -> dict[str, Any]:
    """Copy exact completed families and executor evidence into a new immutable root."""
    if source_root.is_symlink() or not source_root.is_dir():
        raise PreservationError(f"source root must be a real directory: {source_root}")
    source_root = source_root.resolve()
    summary = _object(executor_summary, "executor summary")
    inventory = _inventory(executor_inventory)
    _validate_summary(summary, inventory)
    artifacts = _artifacts(source_root, inventory)
    destination, checksum_record = destination.absolute(), checksum_record.absolute()
    for path, label in ((destination, "destination"), (checksum_record, "checksum record")):
        if path.exists() or path.is_symlink():
            raise PreservationError(f"{label} already exists: {path}")
        if path.parent.is_symlink() or not path.parent.is_dir():
            raise PreservationError(f"{label} parent must be a real existing directory: {path.parent}")
    if destination == checksum_record or checksum_record.is_relative_to(destination):
        raise PreservationError("checksum record must be outside the preserved root")

    stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}.preserving-", dir=destination.parent))
    committed = False
    try:
        for source, relative, digest, size in artifacts:
            _copy_exact(source, stage / relative, digest, size)
        for source, name in ((executor_summary, "summary.json"), (executor_inventory, "sha256-inventory.json")):
            info = _regular(source, f"executor {name}")
            _copy_exact(source, stage / EVIDENCE_DIR / name, _sha256(source), info.st_size)
        _rename_noreplace(stage, destination)
        committed = True
        try:
            record = write_preserved_root_checksums.write_record(destination, checksum_record)
        except (OSError, write_preserved_root_checksums.PreservationError) as exc:
            raise PreservationError(f"cannot write preserved-root checksum record: {exc}") from exc
        return {
            "format": RECEIPT_FORMAT,
            "destination": str(destination),
            "checksum_record": str(checksum_record),
            "inventory_sha256": record["inventory_sha256"],
            "base_families": sum(".shard" not in relative.name for _, relative, _, _ in artifacts),
            "shards": sum(".shard" in relative.name for _, relative, _, _ in artifacts),
            "executor_summary_preserved": (EVIDENCE_DIR / "summary.json").as_posix(),
            "row_normalization": False,
        }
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
    parser.add_argument("--executor-summary", required=True, type=Path)
    parser.add_argument("--executor-inventory", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--checksum-record", required=True, type=Path)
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
