#!/usr/bin/env python3
"""Write a canonical checksum record for one immutable local directory tree."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

FORMAT = "qwen38-preserved-root-checksums-v1"


class PreservationError(RuntimeError):
    """The preservation-record contract could not be satisfied safely."""


def _file_checksum(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as handle:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise PreservationError(f"non-regular file in source root: {path}")
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
            after = os.fstat(handle.fileno())
    except OSError as exc:
        raise PreservationError(f"cannot read source file {path}: {exc}") from exc
    def identity(value: os.stat_result) -> tuple[int, int, int, int, int]:
        return (value.st_dev, value.st_ino, value.st_mode, value.st_size, value.st_mtime_ns)

    if identity(before) != identity(after):
        raise PreservationError(f"source file changed while checksumming: {path}")
    return before.st_size, digest.hexdigest()


def _inventory(root: Path) -> list[dict[str, Any]]:
    try:
        root_info = root.stat(follow_symlinks=False)
    except OSError as exc:
        raise PreservationError(f"source root is missing or unreadable: {root}: {exc}") from exc
    if root.is_symlink() or not stat.S_ISDIR(root_info.st_mode):
        raise PreservationError(f"source root must be a real directory: {root}")
    resolved = root.resolve()
    entries: list[dict[str, Any]] = []

    def visit(directory: Path) -> None:
        try:
            children = sorted(os.scandir(directory), key=lambda entry: entry.name)
        except OSError as exc:
            raise PreservationError(f"cannot enumerate source directory {directory}: {exc}") from exc
        for child in children:
            path = directory / child.name
            try:
                info = child.stat(follow_symlinks=False)
            except OSError as exc:
                raise PreservationError(f"cannot inspect source path {path}: {exc}") from exc
            if stat.S_ISLNK(info.st_mode):
                raise PreservationError(f"refusing symlink in source root: {path}")
            if stat.S_ISDIR(info.st_mode):
                visit(path)
            elif stat.S_ISREG(info.st_mode):
                size, digest = _file_checksum(path)
                entries.append({
                    "path": path.relative_to(resolved).as_posix(),
                    "bytes": size,
                    "sha256": digest,
                })
            else:
                raise PreservationError(f"refusing non-regular path in source root: {path}")

    visit(resolved)
    if not entries:
        raise PreservationError(f"source root is empty: {resolved}")
    return sorted(entries, key=lambda entry: entry["path"])


def _canonical_inventory_sha256(entries: Sequence[Mapping[str, Any]]) -> str:
    payload = json.dumps(list(entries), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def write_record(root: Path, output: Path) -> dict[str, Any]:
    """Create an exact record atomically, failing if output exists or source changes."""
    if output.exists() or output.is_symlink():
        raise PreservationError(f"output must not exist: {output}")
    parent = output.parent
    try:
        parent_info = parent.stat(follow_symlinks=False)
    except OSError as exc:
        raise PreservationError(f"output parent is missing or unreadable: {parent}: {exc}") from exc
    if parent.is_symlink() or not stat.S_ISDIR(parent_info.st_mode):
        raise PreservationError(f"output parent must be a real directory: {parent}")

    resolved_root = root.resolve()
    try:
        (parent.resolve() / output.name).relative_to(resolved_root)
    except ValueError:
        pass
    else:
        raise PreservationError("output must be outside the source root")

    files = _inventory(root)
    record = {
        "files": files,
        "format": FORMAT,
        "inventory_sha256": _canonical_inventory_sha256(files),
        "root": str(resolved_root),
    }
    payload = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode()
    temporary: Path | None = None
    try:
        descriptor, name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=parent)
        temporary = Path(name)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if _inventory(root) != files:
            raise PreservationError("source root changed before preservation record commit")
        try:
            os.link(temporary, output, follow_symlinks=False)
        except FileExistsError as exc:
            raise PreservationError(f"output must not exist: {output}") from exc
        directory_fd = os.open(parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except OSError as exc:
        raise PreservationError(f"cannot commit preservation record {output}: {exc}") from exc
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        write_record(args.root, args.output)
    except PreservationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
