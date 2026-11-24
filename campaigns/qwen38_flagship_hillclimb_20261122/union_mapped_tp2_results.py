#!/usr/bin/env python3
"""Deterministically union split mapped TP2 shard RowLogs without mutating sources."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import sys
import uuid
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from campaigns.qwen38_flagship_hillclimb_20261122 import build_tp2_execution_root as builder

FORMAT = "qwen38-mapped-tp2-union-v2"


class UnionError(ValueError):
    """Inputs do not form the exact pinned mapped TP2 result set."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_json(path: Path, label: str) -> Mapping[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise UnionError(f"{label} is missing, symlinked, or non-regular: {path}")
    try:
        value = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UnionError(f"cannot read {label} {path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise UnionError(f"{label} must be a JSON object: {path}")
    return value


def _validate_root(root: Path, label: str) -> Path:
    if root.is_symlink() or not root.is_dir():
        raise UnionError(f"{label} is missing, symlinked, or non-directory: {root}")
    resolved = root.resolve()
    for directory, dirnames, filenames in os.walk(resolved, followlinks=False):
        parent = Path(directory)
        for name in (*dirnames, *filenames):
            if (parent / name).is_symlink():
                raise UnionError(f"refusing symlink in {label}: {parent / name}")
    return resolved


def _inventory(plan_path: Path, lock_path: Path) -> dict[Path, tuple[str, tuple[str, ...]]]:
    plan_data = plan_path.read_bytes() if plan_path.is_file() and not plan_path.is_symlink() else None
    if plan_data is None:
        raise UnionError(f"plan is missing, symlinked, or non-regular: {plan_path}")
    try:
        plan = builder._load_plan(plan_path)
        builder._validate_plan_contract(plan)
    except builder.BuildError as exc:
        raise UnionError(str(exc)) from exc

    lock_data = lock_path.read_bytes() if lock_path.is_file() and not lock_path.is_symlink() else None
    if lock_data is None:
        raise UnionError(f"item lock is missing, symlinked, or non-regular: {lock_path}")
    if _sha256(lock_data) != plan.get("item_lock_sha256"):
        raise UnionError("item lock checksum does not match pinned TP2 plan")
    lock = _load_json(lock_path, "item lock")
    if lock.get("schema_version") != 2 or not isinstance(lock.get("evals"), Mapping):
        raise UnionError("item lock must be executable schema version 2")
    locked: dict[str, set[str]] = {}
    for eval_id, entry in lock["evals"].items():
        rows = entry.get("items") if isinstance(entry, Mapping) else None
        if not isinstance(eval_id, str) or not isinstance(rows, list):
            raise UnionError("item lock has malformed evaluation entries")
        ids = [row.get("id") if isinstance(row, Mapping) else None for row in rows]
        if any(not isinstance(item_id, str) or not item_id for item_id in ids):
            raise UnionError(f"item lock has malformed IDs for {eval_id}")
        if len(set(ids)) != len(ids) or entry.get("n") != len(ids):
            raise UnionError(f"item lock has duplicate IDs or a count mismatch for {eval_id}")
        locked[eval_id] = set(ids)

    rows: dict[Path, list[str]] = defaultdict(list)
    keys: dict[Path, str] = {}
    for cell in plan["cells"]:
        arm = cell.get("arm")
        if not isinstance(arm, str) or not arm.startswith("map:"):
            continue
        relative = Path(str(cell.get("canonical_result_relative")))
        if relative.is_absolute() or ".." in relative.parts or "mapped" not in relative.parts:
            raise UnionError(f"unsafe mapped result path in plan: {relative}")
        result_key = cell.get("result_key")
        if not isinstance(result_key, str) or result_key != relative.stem:
            raise UnionError(f"plan result key/path mismatch: {relative}")
        previous = keys.setdefault(relative, result_key)
        if previous != result_key:
            raise UnionError(f"conflicting result keys for {relative}")
        eval_id = cell.get("eval_id")
        if eval_id not in locked:
            raise UnionError(f"plan evaluation is absent from item lock: {eval_id}")
        pass_name = "retry" if cell.get("source_kind") == "retry" else "first"
        for unit in cell.get("units", []):
            item_id = unit.get("id") if isinstance(unit, Mapping) else None
            if not isinstance(item_id, str) or item_id not in locked[eval_id]:
                raise UnionError(f"plan unit is absent from pinned item lock: {eval_id} {item_id!r}")
            rows[relative].append(f"{item_id}|{pass_name}")
    if not rows:
        raise UnionError("plan contains no mapped TP2 units")
    repeated = sorted(
        f"{path}:{rid}"
        for path, values in rows.items()
        for rid, count in Counter(values).items()
        if count != 1
    )
    if repeated:
        raise UnionError(f"pinned mapped plan repeats result unit IDs: {repeated[:3]}")
    return {path: (keys[path], tuple(values)) for path, values in sorted(rows.items(), key=lambda x: x[0].as_posix())}


def _shard(relative: Path) -> Path:
    return relative.with_name(f"{relative.stem}.shard0.jsonl")


def _read_rowlog(path: Path, result_key: str) -> tuple[dict[str, Any], list[tuple[dict[str, Any], bytes]], bytes]:
    if path.is_symlink() or not path.is_file():
        raise UnionError(f"source RowLog is non-regular: {path}")
    data = path.read_bytes()
    if not data or not data.endswith(b"\n"):
        raise UnionError(f"empty or torn RowLog: {path}")
    values: list[Any] = []
    for number, line in enumerate(data.splitlines(), 1):
        try:
            values.append(json.loads(line))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise UnionError(f"malformed JSON at {path}:{number}: {exc}") from exc
    first = values[0]
    if not isinstance(first, dict) or set(first) != {"header"} or not isinstance(first["header"], dict):
        raise UnionError(f"invalid RowLog header: {path}")
    header = first["header"]
    if header.get("result_key") != result_key or not isinstance(header.get("format"), str):
        raise UnionError(f"RowLog has wrong result key or format: {path}")
    rows: list[tuple[dict[str, Any], bytes]] = []
    raw_lines = data.splitlines()
    for number, row in enumerate(values[1:], 2):
        if not isinstance(row, dict) or not isinstance(row.get("rid"), str):
            raise UnionError(f"invalid RowLog row at {path}:{number}")
        rid = row["rid"]
        item_id, separator, pass_name = rid.rpartition("|")
        if not separator or row.get("id") != item_id or row.get("pass") != pass_name or pass_name not in {"first", "retry"}:
            raise UnionError(f"row identity does not match rid at {path}:{number}")
        rows.append((row, raw_lines[number - 1]))
    duplicates = sorted(rid for rid, count in Counter(row["rid"] for row, _ in rows).items() if count != 1)
    if duplicates:
        raise UnionError(f"duplicate rows within {path}: {duplicates[:3]}")
    return header, rows, data


def _family(root: Path, relative: Path, result_key: str, label: str) -> list[tuple[Path, dict[str, Any], list[tuple[dict[str, Any], bytes]], bytes]]:
    """Read one canonical base/shard family in deterministic base-then-shard order."""
    base = root / relative
    directory = base.parent
    if directory.exists() and (directory.is_symlink() or not directory.is_dir()):
        raise UnionError(f"invalid result directory in {label}: {directory}")
    candidates = ([base] if base.exists() else []) + sorted(directory.glob(f"{relative.stem}.shard*.jsonl"))
    if not candidates:
        return []
    if not base.exists():
        raise UnionError(f"orphan shards without canonical base in {label}: {relative}")
    if any(path.is_symlink() or not path.is_file() for path in candidates):
        raise UnionError(f"non-regular RowLog in {label} family: {relative}")
    return [(path, *_read_rowlog(path, result_key)) for path in candidates]


def _tree_inventory(root: Path, *, exclude: frozenset[Path] = frozenset()) -> list[dict[str, Any]]:
    artifacts = []
    for path in sorted((value for value in root.rglob("*") if value.is_file()), key=lambda value: value.relative_to(root).as_posix()):
        if path.relative_to(root) in exclude:
            continue
        data = path.read_bytes()
        artifacts.append({"path": path.relative_to(root).as_posix(), "sha256": _sha256(data), "bytes": len(data)})
    return artifacts


def _rename_noreplace(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    source_b, destination_b = os.fsencode(source), os.fsencode(destination)
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        result = libc.renamex_np(source_b, destination_b, 0x00000004)  # RENAME_EXCL
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        result = libc.renameat2(-100, source_b, -100, destination_b, 1)  # RENAME_NOREPLACE
    else:
        if destination.exists() or destination.is_symlink():
            raise UnionError(f"destination already exists: {destination}")
        os.rename(source, destination)
        return
    if result != 0:
        error = ctypes.get_errno()
        if error in {17, 39}:  # EEXIST, ENOTEMPTY
            raise UnionError(f"destination already exists: {destination}")
        raise OSError(error, os.strerror(error), str(destination))


def union_mapped(*, lambda_root: Path, h200_root: Path, plan_path: Path, item_lock: Path,
                 destination: Path, allow_identical_duplicates: bool = False) -> dict[str, Any]:
    """Create one exact mapped TP2 shard root, atomically and without clobbering."""
    roots = {
        "lambda": _validate_root(lambda_root, "Lambda mapped root"),
        "h200": _validate_root(h200_root, "H200 mapped root"),
    }
    if roots["lambda"] == roots["h200"]:
        raise UnionError("mapped source roots must be distinct")
    resolved_destination = destination.parent.resolve() / destination.name
    if destination.exists() or destination.is_symlink():
        raise UnionError(f"destination already exists: {destination}")
    if any(resolved_destination.is_relative_to(root) for root in roots.values()):
        raise UnionError("destination must not be nested under an immutable source root")
    inventory = _inventory(plan_path, item_lock)
    snapshots: dict[Path, str] = {}
    additions: list[tuple[Path, bytes, list[str]]] = []
    source_report: list[dict[str, Any]] = []

    for relative, (result_key, expected_rids) in inventory.items():
        expected = set(expected_rids)
        found: dict[str, tuple[bytes, str, Path]] = {}
        contributors: list[str] = []
        lambda_family = _family(roots["lambda"], relative, result_key, "lambda")
        if not lambda_family:
            raise UnionError(f"Lambda root lacks required canonical base/shard family: {relative}")
        lambda_shards = [entry for entry in lambda_family if ".shard" in entry[0].name]
        if not lambda_shards:
            raise UnionError(f"Lambda family lacks a canonical shard: {relative}")
        canonical_shard = _shard(relative)
        if not any(path.relative_to(roots["lambda"]) == canonical_shard for path, *_ in lambda_shards):
            raise UnionError(f"Lambda family lacks canonical shard0: {relative}")

        for label, family in (("lambda", lambda_family), ("h200", _family(roots["h200"], relative, result_key, "h200"))):
            if family:
                contributors.append(label)
            for path, _header, rows, data in family:
                snapshots[path] = _sha256(data)
                source_report.append({"provider": label, "path": path.relative_to(roots[label]).as_posix(),
                                      "sha256": _sha256(data), "bytes": len(data)})
                for row, raw in rows:
                    rid = row["rid"]
                    if rid not in expected:
                        raise UnionError(f"unexpected mapped TP2 row {rid} in {path}")
                    if rid in found:
                        if found[rid][0] != raw:
                            raise UnionError(f"conflicting duplicate mapped TP2 row across sources: {rid}")
                    else:
                        found[rid] = (raw, label, path)
        missing = [rid for rid in expected_rids if rid not in found]
        if missing or len(found) != len(expected_rids):
            raise UnionError(f"mapped TP2 coverage is not exact for {relative}: missing={missing[:3]}")
        ordered_missing = [found[rid][0] for rid in expected_rids if found[rid][1] == "h200"]
        additions.append((canonical_shard, b"".join(line + b"\n" for line in ordered_missing), contributors))

    for path, digest in snapshots.items():
        if _sha256(path.read_bytes()) != digest:
            raise UnionError(f"source changed while union was being prepared: {path}")

    temp = destination.parent / f".{destination.name}.tmp-{uuid.uuid4().hex}"
    temp.mkdir(parents=False)
    try:
        shutil.copytree(roots["lambda"], temp, dirs_exist_ok=True, copy_function=shutil.copy2)
        artifacts: list[dict[str, Any]] = []
        for relative, data, contributors in additions:
            target = temp / relative
            before = target.read_bytes()
            if data:
                with target.open("ab") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
            after = target.read_bytes()
            if not after.startswith(before):
                raise UnionError(f"Lambda shard prefix was not preserved: {relative}")
            artifacts.append({"path": relative.as_posix(), "sha256": _sha256(after),
                              "lambda_sha256": _sha256(before), "appended_rows": len(data.splitlines()),
                              "rows": len(after.splitlines()) - 1, "sources": contributors})
        report = {"format": FORMAT, "allow_identical_duplicates": allow_identical_duplicates,
                  "duplicate_policy": "byte-identical-only",
                  "mapped_unit_count": sum(len(expected) for _, expected in inventory.values()),
                  "appended_unit_count": sum(item["appended_rows"] for item in artifacts),
                  "lambda_root_sha256": _sha256((json.dumps(_tree_inventory(roots["lambda"]), sort_keys=True,
                                                              separators=(",", ":")) + "\n").encode()),
                  "artifacts": artifacts, "sources": sorted(source_report, key=lambda x: (x["path"], x["provider"]))}
        report["destination_inventory_sha256"] = _sha256((json.dumps(
            _tree_inventory(temp, exclude=frozenset({Path("union-manifest.json")})),
            sort_keys=True, separators=(",", ":")) + "\n").encode())
        manifest = (json.dumps(report, sort_keys=True, indent=2) + "\n").encode()
        (temp / "union-manifest.json").write_bytes(manifest)
        for path, digest in snapshots.items():
            if _sha256(path.read_bytes()) != digest:
                raise UnionError(f"source changed before commit: {path}")
        _rename_noreplace(temp, destination)
        return report
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lambda-root", type=Path, required=True)
    parser.add_argument("--h200-root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--item-lock", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--allow-identical-duplicates", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = union_mapped(lambda_root=args.lambda_root, h200_root=args.h200_root, plan_path=args.plan,
                              item_lock=args.item_lock, destination=args.destination,
                              allow_identical_duplicates=args.allow_identical_duplicates)
    except (UnionError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
