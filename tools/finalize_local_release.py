#!/usr/bin/env python3
"""Materialize an offline local release from the two canonical provider roots.

The Lambda root is the canonical mapped TP2 source. It may contain a mixed base
file plus shards, including an H200-produced mapped row preserved as evidence.
The H200 preservation root is the canonical native TP2 source. No mapped union
is accepted or generated.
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
from datetime import UTC, datetime
from pathlib import Path


class FinalizationError(RuntimeError):
    """The local release contract was not met."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def regular_file(path: Path, *, label: str) -> os.stat_result:
    try:
        info = path.lstat()
    except OSError as exc:
        raise FinalizationError(f"cannot inspect {label} {path}: {exc}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise FinalizationError(f"{label} must be a regular file, not a symlink or special file: {path}")
    return info


def provider_files(root: Path, *, label: str) -> list[Path]:
    try:
        resolved = root.resolve(strict=True)
    except OSError as exc:
        raise FinalizationError(f"cannot resolve {label} root {root}: {exc}") from exc
    if not resolved.is_dir():
        raise FinalizationError(f"{label} root must be an existing directory: {resolved}")
    files: list[Path] = []
    for current, directories, names in os.walk(resolved, followlinks=False):
        current_path = Path(current)
        for directory in directories:
            candidate = current_path / directory
            if candidate.is_symlink():
                raise FinalizationError(f"{label} root must not contain symlink directories: {candidate}")
        for name in names:
            candidate = current_path / name
            regular_file(candidate, label=f"{label} input")
            files.append(candidate)
    if not files:
        raise FinalizationError(f"{label} root contains no files: {resolved}")
    return sorted(files, key=lambda path: path.relative_to(resolved).as_posix())


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def copy_verified(source: Path, destination: Path) -> dict[str, object]:
    before = regular_file(source, label="provider input")
    source_digest = sha256(source)
    after_hash = regular_file(source, label="provider input")
    identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    if identity != (after_hash.st_dev, after_hash.st_ino, after_hash.st_size, after_hash.st_mtime_ns):
        raise FinalizationError(f"provider input changed while hashing: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as output, source.open("rb") as input_file:
        shutil.copyfileobj(input_file, output, length=1024 * 1024)
        output.flush()
        os.fsync(output.fileno())
    latest = regular_file(source, label="provider input")
    if identity != (latest.st_dev, latest.st_ino, latest.st_size, latest.st_mtime_ns):
        raise FinalizationError(f"provider input changed while copying: {source}")
    copied_digest = sha256(destination)
    if copied_digest != source_digest:
        raise FinalizationError(
            f"copied checksum mismatch for {source}: expected {source_digest}, got {copied_digest}"
        )
    return {"bytes": before.st_size, "sha256": source_digest}


def finalize_local_release(lambda_mapped_root: Path, h200_native_root: Path, destination: Path) -> dict[str, object]:
    """Create a new release from Lambda mapped and H200 native provider roots."""
    mapped_root = lambda_mapped_root.resolve(strict=True)
    native_root = h200_native_root.resolve(strict=True)
    if mapped_root == native_root or mapped_root in native_root.parents or native_root in mapped_root.parents:
        raise FinalizationError("Lambda mapped and H200 native roots must be distinct and non-overlapping")
    destination = destination.absolute()
    if destination == mapped_root or destination == native_root or destination in mapped_root.parents or destination in native_root.parents:
        raise FinalizationError("release destination must not contain a provider root")
    if mapped_root in destination.parents or native_root in destination.parents:
        raise FinalizationError("release destination must not be inside a provider root")
    if destination.exists() or destination.is_symlink():
        raise FinalizationError(f"refusing to overwrite release destination: {destination}")

    mapped_files = provider_files(mapped_root, label="Lambda mapped")
    native_files = provider_files(native_root, label="H200 native")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent))
    entries: list[dict[str, object]] = []
    try:
        for provider, root, files in (
            ("lambda-mapped", mapped_root, mapped_files),
            ("h200-native", native_root, native_files),
        ):
            for source in files:
                relative = source.relative_to(root)
                release_path = Path(provider) / relative
                metadata = copy_verified(source, staging / release_path)
                entries.append({"provider": provider, "path": release_path.as_posix(), **metadata})
        receipt: dict[str, object] = {
            "format": "kvt-local-release-v2",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "network_contact": False,
            "provider_roots": {
                "lambda_mapped": str(mapped_root),
                "h200_native": str(native_root),
            },
            "files": entries,
        }
        receipt_path = staging / "RELEASE.json"
        payload = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
        with receipt_path.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        for directory, _, _ in os.walk(staging, topdown=False):
            fsync_directory(Path(directory))
        try:
            staging.rename(destination)
        except FileExistsError as exc:
            raise FinalizationError(f"release destination appeared during finalization: {destination}") from exc
        fsync_directory(destination.parent)
        return receipt
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def parser() -> argparse.ArgumentParser:
    output = argparse.ArgumentParser(description=__doc__)
    output.add_argument("--lambda-mapped-root", type=Path, required=True)
    output.add_argument("--h200-native-root", type=Path, required=True)
    output.add_argument("--destination", type=Path, required=True)
    return output


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    receipt = finalize_local_release(args.lambda_mapped_root, args.h200_native_root, args.destination)
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
