#!/usr/bin/env python3
"""Atomically assemble multiple KVT roots and materialize benchmark metadata.

Inputs are read-only. Files with the same KVT-relative path are accepted only when
byte-identical. The destination must not exist and is published only after every
file and metadata artifact has been verified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from campaigns.qwen38_flagship_hillclimb_20261122.build_benchmark_spec import (
    MAP_ARMS,
    ValidationError,
    _validate_metadata,
)
from kvt.store.rowlog import RowLogError, read_rowlog, read_with_shards

ASSEMBLY_FORMAT = "kvt-root-assembly-v1"


class AssemblyError(ValueError):
    """Raised when roots cannot be combined without ambiguity or data loss."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact(path: Path, root: Path) -> dict[str, Any]:
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError as exc:
        raise AssemblyError(f"artifact is outside its root: {path}") from exc
    return {"path": relative, "bytes": path.stat().st_size, "sha256": sha256(path)}


def _safe_relative(value: Any, where: str) -> PurePosixPath:
    if not isinstance(value, str):
        raise AssemblyError(f"{where}: expected a relative path string")
    path = PurePosixPath(value)
    if not value or value.startswith("/") or path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise AssemblyError(f"{where}: unsafe relative path: {value!r}")
    return path


def _source_files(root: Path) -> list[tuple[PurePosixPath, Path]]:
    if not root.is_dir():
        raise AssemblyError(f"KVT root is not a directory: {root}")
    files: list[tuple[PurePosixPath, Path]] = []
    for path in sorted(root.rglob("*")):
        relative = PurePosixPath(path.relative_to(root).as_posix())
        if relative.parts[0] == "_hot":
            continue
        if path.is_symlink():
            raise AssemblyError(f"refusing symlink in KVT root: {path}")
        if path.is_file():
            files.append((relative, path))
        elif not path.is_dir():
            raise AssemblyError(f"refusing non-regular KVT entry: {path}")
    if not any(relative.parts[0] == "results" for relative, _ in files):
        raise AssemblyError(f"KVT root has no result artifacts: {root}")
    return files


def _copy_roots(roots: Sequence[Path], staging: Path) -> list[dict[str, Any]]:
    seen: dict[PurePosixPath, tuple[int, str, Path]] = {}
    inventory: list[dict[str, Any]] = []
    for root in roots:
        root = root.resolve()
        source_count = 0
        for relative, source in _source_files(root):
            size, digest = source.stat().st_size, sha256(source)
            previous = seen.get(relative)
            if previous is not None:
                if previous[:2] != (size, digest):
                    raise AssemblyError(
                        f"conflicting KVT artifact {relative}: {previous[2]} differs from {source}"
                    )
                continue
            destination = staging.joinpath(*relative.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            if destination.stat().st_size != size or sha256(destination) != digest:
                raise AssemblyError(f"copy verification failed for {source}")
            seen[relative] = (size, digest, source)
            source_count += 1
        inventory.append({"root": str(root), "unique_files": source_count})
    if not seen:
        raise AssemblyError("no KVT artifacts found")
    return inventory


def _validate_result_rowlogs(root: Path) -> None:
    result_root = root / "results"
    files = sorted(result_root.rglob("*.jsonl"))
    if not files:
        raise AssemblyError(f"assembled root has no result RowLogs: {root}")
    bases: list[Path] = []
    for path in files:
        data = path.read_bytes()
        if not data or not data.endswith(b"\n"):
            raise AssemblyError(f"incomplete KVT RowLog: {path}")
        try:
            header, _ = read_rowlog(path)
        except RowLogError as exc:
            raise AssemblyError(str(exc)) from exc
        if not header:
            raise AssemblyError(f"KVT RowLog has no header: {path}")
        if ".shard" not in path.stem:
            bases.append(path)
    for base in bases:
        try:
            read_with_shards(base)
        except RowLogError as exc:
            raise AssemblyError(str(exc)) from exc


def _load_object(path: Path, where: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AssemblyError(f"{where}: invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise AssemblyError(f"{where}: expected a JSON object")
    return value


def _materialize_artifact(value: Any, root: Path, where: str) -> dict[str, Any]:
    relative = value.get("path") if isinstance(value, Mapping) else value
    pure = _safe_relative(relative, where)
    path = root.joinpath(*pure.parts)
    if not path.is_file():
        raise AssemblyError(f"{where}: missing artifact: {path}")
    declared = artifact(path, root)
    if isinstance(value, Mapping):
        for field in ("bytes", "sha256"):
            if field in value and value[field] != declared[field]:
                raise AssemblyError(f"{where}: declared {field} does not match {path}")
    return declared


def materialize_metadata(template: Mapping[str, Any], *, repo_root: Path, kvt_root: Path) -> dict[str, Any]:
    metadata = dict(template)
    pipeline = metadata.get("pipeline")
    if not isinstance(pipeline, Mapping):
        raise AssemblyError("campaign metadata.pipeline must be an object")
    metadata["pipeline"] = {
        **pipeline,
        **_materialize_artifact(pipeline, repo_root, "campaign metadata.pipeline"),
    }

    maps = metadata.get("maps")
    if not isinstance(maps, Mapping) or set(maps) != set(MAP_ARMS):
        raise AssemblyError(f"campaign metadata.maps must be exactly {', '.join(MAP_ARMS)}")
    materialized_maps: dict[str, Any] = {}
    for arm in MAP_ARMS:
        entry = maps[arm]
        if not isinstance(entry, Mapping) or "map_id" not in entry:
            raise AssemblyError(f"campaign metadata.maps.{arm}: expected map_id and artifacts")
        materialized_maps[arm] = {
            "map_id": entry["map_id"],
            "artifact": _materialize_artifact(entry.get("artifact"), kvt_root, f"campaign metadata.maps.{arm}.artifact"),
            "record": _materialize_artifact(entry.get("record"), kvt_root, f"campaign metadata.maps.{arm}.record"),
        }
    metadata["maps"] = materialized_maps

    pins = metadata.get("task_pins")
    if not isinstance(pins, Mapping) or not pins:
        raise AssemblyError("campaign metadata.task_pins must be a non-empty object")
    metadata["task_pins"] = {
        name: _materialize_artifact(value, kvt_root, f"campaign metadata.task_pins.{name}")
        for name, value in sorted(pins.items())
    }
    try:
        return _validate_metadata(metadata, repo_root=repo_root, kvt_root=kvt_root)
    except ValidationError as exc:
        raise AssemblyError(str(exc)) from exc


def assemble(*, roots: Sequence[Path], output_root: Path, metadata_template: Path,
             metadata_output: Path, repo_root: Path) -> dict[str, Any]:
    """Create a verified KVT root and builder-ready metadata without mutating inputs."""
    if not roots:
        raise AssemblyError("at least one KVT root is required")
    output_root = output_root.resolve()
    metadata_output = metadata_output.resolve()
    repo_root = repo_root.resolve()
    resolved_roots = [root.resolve() for root in roots]
    if len(set(resolved_roots)) != len(resolved_roots):
        raise AssemblyError("KVT roots must be unique")
    for root in resolved_roots:
        if output_root == root or output_root.is_relative_to(root):
            raise AssemblyError(f"output root overlaps input root: {root}")
        if metadata_output == root or metadata_output.is_relative_to(root):
            raise AssemblyError(f"metadata output overlaps input root: {root}")
    if output_root.exists():
        raise AssemblyError(f"output root already exists: {output_root}")
    if metadata_output.exists():
        raise AssemblyError(f"metadata output already exists: {metadata_output}")
    staging = output_root.with_name(f".{output_root.name}.assembling-{os.getpid()}")
    metadata_staging = metadata_output.with_name(f".{metadata_output.name}.assembling-{os.getpid()}")
    if staging.exists():
        raise AssemblyError(f"staging path already exists: {staging}")
    if metadata_staging.exists():
        raise AssemblyError(f"metadata staging path already exists: {metadata_staging}")
    staging.mkdir(parents=True)
    try:
        source_inventory = _copy_roots(resolved_roots, staging)
        _validate_result_rowlogs(staging)
        metadata = materialize_metadata(
            _load_object(metadata_template, "metadata template"), repo_root=repo_root, kvt_root=staging
        )
        files = [artifact(path, staging) for path in sorted(staging.rglob("*")) if path.is_file()]
        manifest = {"format": ASSEMBLY_FORMAT, "sources": source_inventory, "files": files}
        manifest_path = staging / "assembly-manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        output_root.parent.mkdir(parents=True, exist_ok=True)
        metadata_output.parent.mkdir(parents=True, exist_ok=True)
        metadata_staging.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        output_root_published = False
        try:
            staging.rename(output_root)
            output_root_published = True
            metadata_staging.rename(metadata_output)
        except Exception:
            if output_root_published:
                shutil.rmtree(output_root, ignore_errors=True)
            raise
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        metadata_staging.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", type=Path, required=True, dest="roots")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--metadata-template", type=Path, required=True)
    parser.add_argument("--metadata-output", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    try:
        manifest = assemble(roots=args.roots, output_root=args.output_root,
                            metadata_template=args.metadata_template,
                            metadata_output=args.metadata_output, repo_root=args.repo_root)
    except AssemblyError as exc:
        parser.error(str(exc))
    print(json.dumps({"output_root": str(args.output_root), "files": len(manifest["files"]),
                      "metadata": str(args.metadata_output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
