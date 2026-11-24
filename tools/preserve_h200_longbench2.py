#!/usr/bin/env python3
"""Preserve one already-local H200 LongBench2 result with a pinned checksum.

The wrapper performs filesystem operations only. It never discovers, downloads,
or contacts a remote result. A caller must supply the expected SHA-256 out of
band, and every ambiguity fails closed before an audit receipt is committed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path


class PreservationError(RuntimeError):
    """The checksum-preservation contract was not met."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pinned_digest(value: str) -> str:
    digest = value.lower()
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise PreservationError("expected SHA-256 must be exactly 64 hexadecimal characters")
    return digest


def regular_file(path: Path, *, label: str) -> os.stat_result:
    try:
        info = path.lstat()
    except OSError as exc:
        raise PreservationError(f"cannot inspect {label} {path}: {exc}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise PreservationError(f"{label} must be a regular file, not a symlink or special file: {path}")
    return info


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def preserve(source: Path, destination: Path, audit: Path, expected_sha256: str) -> dict[str, object]:
    expected = pinned_digest(expected_sha256)
    source = source.absolute()
    destination = destination.absolute()
    audit = audit.absolute()
    if len({source, destination, audit}) != 3:
        raise PreservationError("source, destination, and audit paths must be distinct")
    before = regular_file(source, label="source")
    source_digest = sha256(source)
    after_hash = regular_file(source, label="source")
    identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    if identity != (after_hash.st_dev, after_hash.st_ino, after_hash.st_size, after_hash.st_mtime_ns):
        raise PreservationError("source changed while its checksum was being read")
    if source_digest != expected:
        raise PreservationError(f"source checksum mismatch: expected {expected}, got {source_digest}")
    if audit.exists() or audit.is_symlink():
        raise PreservationError(f"refusing to overwrite audit receipt: {audit}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    audit.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        regular_file(destination, label="destination")
        actual = sha256(destination)
        if actual != expected:
            raise PreservationError(f"existing destination checksum mismatch: expected {expected}, got {actual}")
        disposition = "verified-existing"
    else:
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp", delete=False
            ) as output, source.open("rb") as input_file:
                temporary = Path(output.name)
                shutil.copyfileobj(input_file, output, length=1024 * 1024)
                output.flush()
                os.fsync(output.fileno())
            latest = regular_file(source, label="source")
            if identity != (latest.st_dev, latest.st_ino, latest.st_size, latest.st_mtime_ns):
                raise PreservationError("source changed while it was being preserved")
            copied = sha256(temporary)
            if copied != expected:
                raise PreservationError(f"preserved copy checksum mismatch: expected {expected}, got {copied}")
            os.link(temporary, destination)
            temporary.unlink()
            temporary = None
            fsync_directory(destination.parent)
            disposition = "created"
        except FileExistsError as exc:
            raise PreservationError(f"destination appeared during preservation: {destination}") from exc
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    final_digest = sha256(destination)
    if final_digest != expected:
        raise PreservationError(f"final destination checksum mismatch: expected {expected}, got {final_digest}")
    receipt: dict[str, object] = {
        "format": "kvt-h200-longbench2-preservation-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
        "destination": str(destination),
        "sha256": expected,
        "bytes": before.st_size,
        "disposition": disposition,
        "network_contact": False,
    }
    payload = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
    try:
        descriptor = os.open(audit, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except OSError as exc:
        if disposition == "created":
            destination.unlink(missing_ok=True)
            fsync_directory(destination.parent)
        raise PreservationError(f"cannot create exclusive audit receipt {audit}: {exc}") from exc
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        fsync_directory(audit.parent)
    except BaseException:
        audit.unlink(missing_ok=True)
        raise
    return receipt


def parser() -> argparse.ArgumentParser:
    output = argparse.ArgumentParser(description=__doc__)
    output.add_argument("--source", type=Path, required=True, help="already-local isolated result")
    output.add_argument("--destination", type=Path, required=True, help="local preservation copy")
    output.add_argument("--audit", type=Path, required=True, help="new exclusive JSON audit receipt")
    output.add_argument("--expected-sha256", required=True, help="required SHA-256 pin, never inferred")
    return output


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    receipt = preserve(args.source, args.destination, args.audit, args.expected_sha256)
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
