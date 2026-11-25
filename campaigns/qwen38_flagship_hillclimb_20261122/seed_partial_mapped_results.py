#!/usr/bin/env python3
"""Seed a partial mapped acceleration root from Lambda and H200 RowLogs.

Every Lambda file is copied byte-for-byte. Lambda shard bytes are retained as
an exact prefix and only H200 rows absent from the complete physical Lambda
family (base plus all shards) are appended. The operation is local,
deterministic, atomic, and deliberately does not require final/exact RID
coverage.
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
from collections.abc import Mapping
from pathlib import Path
from typing import Any

FORMAT = "qwen38-partial-mapped-seed-v1"
MANIFEST = Path("partial-mapped-seed-manifest.json")
EVIDENCE_PROVENANCE_FIELDS = frozenset({"code_commit", "created", "env"})


class SeedError(RuntimeError):
    """The partial mapped seed could not be produced safely."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_root(root: Path, label: str) -> Path:
    try:
        info = root.stat(follow_symlinks=False)
    except OSError as exc:
        raise SeedError(f"cannot inspect {label} {root}: {exc}") from exc
    if root.is_symlink() or not stat.S_ISDIR(info.st_mode):
        raise SeedError(f"{label} must be a real directory: {root}")
    root = root.resolve()
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        parent = Path(directory)
        for name in (*dirnames, *filenames):
            child = parent / name
            try:
                child_info = child.stat(follow_symlinks=False)
            except OSError as exc:
                raise SeedError(f"cannot inspect {label} path {child}: {exc}") from exc
            if stat.S_ISLNK(child_info.st_mode):
                raise SeedError(f"refusing symlink in {label}: {child}")
            if not (stat.S_ISDIR(child_info.st_mode) or stat.S_ISREG(child_info.st_mode)):
                raise SeedError(f"refusing special path in {label}: {child}")
    return root


def _identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns)


def _read_regular(path: Path, label: str) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as handle:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise SeedError(f"{label} is not a regular file: {path}")
            data = handle.read()
            after = os.fstat(handle.fileno())
    except OSError as exc:
        raise SeedError(f"cannot read {label} file {path}: {exc}") from exc
    if _identity(before) != _identity(after):
        raise SeedError(f"{label} file changed while reading: {path}")
    return data


def _files(root: Path, label: str) -> dict[Path, bytes]:
    files: dict[Path, bytes] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if path.suffix != ".jsonl" or not relative.parts or relative.parts[0] != "results":
            raise SeedError(f"unexpected file in {label}: {relative}")
        data = _read_regular(path, label)
        files[relative] = data
    if not files:
        raise SeedError(f"{label} contains no result RowLogs")
    return files


def _shard_parts(relative: Path) -> tuple[Path, int] | None:
    name = relative.name
    marker = ".shard"
    if marker not in name or not name.endswith(".jsonl"):
        return None
    stem, suffix = name.rsplit(marker, 1)
    raw_index = suffix.removesuffix(".jsonl")
    if not stem or not raw_index.isdigit() or (len(raw_index) > 1 and raw_index.startswith("0")):
        raise SeedError(f"malformed shard path: {relative}")
    return relative.with_name(f"{stem}.jsonl"), int(raw_index)


def _inventory(
    lambda_files: Mapping[Path, bytes], h200_files: Mapping[Path, bytes]
) -> list[tuple[Path, tuple[Path, ...]]]:
    bases = {path for path in lambda_files if _shard_parts(path) is None}
    shards_by_base: dict[Path, list[tuple[int, Path]]] = {base: [] for base in bases}
    for path in lambda_files:
        parsed = _shard_parts(path)
        if parsed is None:
            continue
        base, index = parsed
        if base not in bases:
            raise SeedError(f"unexpected Lambda shard without matching base: {path}")
        shards_by_base[base].append((index, path))
    missing = sorted((base for base, shards in shards_by_base.items() if not shards), key=lambda path: path.as_posix())
    if missing:
        raise SeedError(f"Lambda base has no shard snapshot: {missing[0]}")

    expected_shards = {path for shards in shards_by_base.values() for _, path in shards}
    for path in h200_files:
        parsed = _shard_parts(path)
        if parsed is None or path not in expected_shards:
            raise SeedError(f"unexpected H200 shard or base: {path}")
    return [
        (base, tuple(path for _, path in sorted(shards_by_base[base])))
        for base in sorted(bases, key=lambda path: path.as_posix())
    ]


def _rowlog(path: Path, data: bytes) -> tuple[bytes, str, list[tuple[str, bytes]]]:
    if not data or not data.endswith(b"\n"):
        raise SeedError(f"empty or torn RowLog: {path}")
    lines = data.splitlines(keepends=True)
    values: list[Any] = []
    for number, line in enumerate(lines, 1):
        try:
            values.append(json.loads(line))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SeedError(f"malformed JSON at {path}:{number}: {exc}") from exc
    first = values[0]
    if not isinstance(first, dict) or set(first) != {"header"} or not isinstance(first["header"], dict):
        raise SeedError(f"invalid RowLog header: {path}")
    result_key = first["header"].get("result_key")
    if not isinstance(result_key, str) or not result_key:
        raise SeedError(f"RowLog header lacks result_key: {path}")
    rows: list[tuple[str, bytes]] = []
    seen: dict[str, bytes] = {}
    for number, (value, line) in enumerate(zip(values[1:], lines[1:], strict=True), 2):
        if not isinstance(value, dict) or not isinstance(value.get("rid"), str) or not value["rid"]:
            raise SeedError(f"invalid result row at {path}:{number}")
        rid = value["rid"]
        previous = seen.get(rid)
        if previous is not None and previous != line:
            raise SeedError(f"conflicting duplicate RID {rid!r} in {path}")
        if previous is None:
            rows.append((rid, line))
            seen[rid] = line
    return lines[0], result_key, rows


def _compatible_evidence_header(lambda_header_line: bytes, h200_header_line: bytes, path: Path) -> None:
    """Require identical result identity while allowing only producer provenance to differ."""
    lambda_header = json.loads(lambda_header_line)["header"]
    h200_header = json.loads(h200_header_line)["header"]
    if h200_header["result_key"] != lambda_header["result_key"]:
        raise SeedError(f"Lambda/H200 shard result keys differ: {path}")
    lambda_identity = {key: value for key, value in lambda_header.items() if key not in EVIDENCE_PROVENANCE_FIELDS}
    h200_identity = {key: value for key, value in h200_header.items() if key not in EVIDENCE_PROVENANCE_FIELDS}
    if h200_identity != lambda_identity:
        raise SeedError(f"Lambda/H200 shard immutable identities differ: {path}")


def _lambda_family_identity(header_line: bytes) -> dict[str, Any]:
    header = json.loads(header_line)["header"]
    return {key: value for key, value in header.items() if key not in EVIDENCE_PROVENANCE_FIELDS and key != "shard"}


def _artifact(
    path: Path,
    data: bytes,
    *,
    rows: int | None = None,
    appended: int | None = None,
    skipped_existing: int | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {"bytes": len(data), "path": path.as_posix(), "sha256": _sha256(data)}
    if rows is not None:
        result["rows"] = rows
    if appended is not None:
        result["appended_rows"] = appended
    if skipped_existing is not None:
        result["skipped_existing_rows"] = skipped_existing
    return result


def _rename_noreplace(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(source), os.fsencode(destination)
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        result = libc.renamex_np(src, dst, 0x00000004)
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        result = libc.renameat2(-100, src, -100, dst, 1)
    else:
        if destination.exists() or destination.is_symlink():
            raise SeedError(f"destination already exists: {destination}")
        os.rename(source, destination)
        return
    if result != 0:
        error = ctypes.get_errno()
        if error in {errno.EEXIST, errno.ENOTEMPTY}:
            raise SeedError(f"destination already exists: {destination}")
        raise SeedError(f"cannot commit destination {destination}: {os.strerror(error)}")


def seed_partial(lambda_root: Path, h200_root: Path, destination: Path) -> dict[str, Any]:
    """Create one no-clobber partial acceleration root and return its manifest."""
    lambda_root = _validate_root(lambda_root, "Lambda root")
    h200_root = _validate_root(h200_root, "H200 evidence root")
    if destination.exists() or destination.is_symlink():
        raise SeedError(f"destination already exists: {destination}")
    parent = _validate_root(destination.parent, "destination parent")
    resolved_destination = parent / destination.name
    for source, label in ((lambda_root, "Lambda root"), (h200_root, "H200 evidence root")):
        try:
            resolved_destination.relative_to(source)
        except ValueError:
            pass
        else:
            raise SeedError(f"destination must be outside {label}")
    try:
        lambda_root.relative_to(h200_root)
    except ValueError:
        try:
            h200_root.relative_to(lambda_root)
        except ValueError:
            pass
        else:
            raise SeedError("Lambda and H200 roots must not overlap")
    else:
        raise SeedError("Lambda and H200 roots must not overlap")
    lambda_files = _files(lambda_root, "Lambda root")
    h200_files = _files(h200_root, "H200 evidence root")
    families = _inventory(lambda_files, h200_files)

    outputs: dict[Path, bytes] = {}
    artifacts: list[dict[str, Any]] = []
    total_appended = 0
    skipped_existing: list[dict[str, str]] = []
    for base, shards in families:
        base_header, base_key, base_rows = _rowlog(base, lambda_files[base])
        family_identity = _lambda_family_identity(base_header)
        lambda_by_rid: dict[str, tuple[bytes, Path]] = {}
        for rid, line in base_rows:
            lambda_by_rid[rid] = (line, base)
        outputs[base] = lambda_files[base]
        artifacts.append(_artifact(base, outputs[base]))
        parsed_shards: dict[Path, tuple[bytes, str, list[tuple[str, bytes]]]] = {}
        for shard in shards:
            lambda_header, lambda_key, lambda_rows = _rowlog(shard, lambda_files[shard])
            if base_key != lambda_key:
                raise SeedError(f"Lambda base/shard result keys differ: {base} and {shard}")
            if _lambda_family_identity(lambda_header) != family_identity:
                raise SeedError(f"Lambda base/shard immutable identities differ: {base} and {shard}")
            parsed = _shard_parts(shard)
            assert parsed is not None
            header_shard = json.loads(lambda_header)["header"].get("shard")
            if header_shard != parsed[1]:
                raise SeedError(f"Lambda shard header/path identity differs: {shard}")
            for rid, line in lambda_rows:
                previous = lambda_by_rid.get(rid)
                if previous is not None and previous[0] != line:
                    raise SeedError(f"conflicting duplicate RID {rid!r} in Lambda family {base}")
                lambda_by_rid.setdefault(rid, (line, shard))
            parsed_shards[shard] = (lambda_header, lambda_key, lambda_rows)

        appended_h200: dict[str, bytes] = {}
        for shard in shards:
            lambda_header, lambda_key, lambda_rows = parsed_shards[shard]
            merged = lambda_files[shard]
            appended = 0
            skipped = 0
            if shard in h200_files:
                h200_header, h200_key, h200_rows = _rowlog(shard, h200_files[shard])
                if h200_key != lambda_key:
                    raise SeedError(f"Lambda/H200 shard result keys differ: {shard}")
                _compatible_evidence_header(lambda_header, h200_header, shard)
                for rid, line in h200_rows:
                    lambda_previous = lambda_by_rid.get(rid)
                    if lambda_previous is not None:
                        skipped_existing.append(
                            {
                                "evidence_path": shard.as_posix(),
                                "lambda_path": lambda_previous[1].as_posix(),
                                "rid": rid,
                            }
                        )
                        skipped += 1
                        continue
                    h200_previous = appended_h200.get(rid)
                    if h200_previous is not None:
                        if h200_previous != line:
                            raise SeedError(f"conflicting duplicate RID {rid!r} in H200 evidence family {base}")
                        continue
                    merged += line
                    appended_h200[rid] = line
                    appended += 1
            outputs[shard] = merged
            total_appended += appended
            artifacts.append(
                _artifact(
                    shard,
                    merged,
                    rows=len(lambda_rows) + appended,
                    appended=appended,
                    skipped_existing=skipped,
                )
            )

    artifacts.sort(key=lambda item: item["path"])
    manifest: dict[str, Any] = {
        "artifacts": artifacts,
        "appended_row_count": total_appended,
        "duplicate_policy": "lambda-authoritative-existing-rid",
        "exact_final_coverage_required": False,
        "format": FORMAT,
        "lambda_inventory_sha256": _sha256(
            json.dumps(
                [
                    _artifact(path, data)
                    for path, data in sorted(lambda_files.items(), key=lambda item: item[0].as_posix())
                ],
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ),
        "h200_inventory_sha256": _sha256(
            json.dumps(
                [
                    _artifact(path, data)
                    for path, data in sorted(h200_files.items(), key=lambda item: item[0].as_posix())
                ],
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ),
        "result_family_count": len(families),
        "skipped_existing_rid_count": len(skipped_existing),
        "skipped_existing_rids": skipped_existing,
    }
    payload = (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()

    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", suffix=".tmp", dir=parent))
    committed = False
    try:
        for relative, data in sorted(outputs.items(), key=lambda item: item[0].as_posix()):
            output = temporary / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("xb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        manifest_path = temporary / MANIFEST
        with manifest_path.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if _files(lambda_root, "Lambda root") != lambda_files or _files(h200_root, "H200 evidence root") != h200_files:
            raise SeedError("source roots changed before commit")
        _rename_noreplace(temporary, destination)
        committed = True
    finally:
        if not committed:
            shutil.rmtree(temporary, ignore_errors=True)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lambda_root", type=Path)
    parser.add_argument("h200_evidence_root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args(argv)
    try:
        seed_partial(args.lambda_root, args.h200_evidence_root, args.destination)
    except SeedError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
