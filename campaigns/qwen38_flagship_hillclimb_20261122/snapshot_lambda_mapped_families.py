#!/usr/bin/env python3
"""Create a read-only checksum snapshot of Lambda's TP2 mapped families.

The pinned TP2 plan is the sole family allowlist.  This command never executes a
campaign command, opens a network connection, or modifies the Lambda source
root.  It reads every selected base/shard RowLog twice and commits a manifest
only when both checksum passes and file identities agree.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

FORMAT = "qwen38-lambda-mapped-family-snapshot-v1"
PLAN_FORMAT = "qwen38-tp2-blocked-plan-v1"


class SnapshotError(RuntimeError):
    """The mapped-family snapshot contract was not satisfied."""


def _identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns)


def _regular(path: Path, label: str) -> os.stat_result:
    try:
        info = path.lstat()
    except OSError as exc:
        raise SnapshotError(f"cannot inspect {label} {path}: {exc}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise SnapshotError(f"{label} must be a regular file, not a symlink or special file: {path}")
    return info


def _real_parents(path: Path, root: Path, label: str) -> None:
    """Reject symlink or nondirectory ancestors between ``root`` and ``path``."""
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise SnapshotError(f"{label} is outside its required root {root}: {path}") from exc
    current = root
    for part in relative.parts[:-1]:
        current /= part
        if current.is_symlink():
            raise SnapshotError(f"{label} parent must not be a symlink: {current}")
        if not current.is_dir():
            raise SnapshotError(f"{label} parent must be an existing directory: {current}")


def _read_exact(path: Path, label: str) -> tuple[bytes, os.stat_result]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as handle:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise SnapshotError(f"{label} must be a regular file: {path}")
            data = handle.read()
            after = os.fstat(handle.fileno())
    except OSError as exc:
        raise SnapshotError(f"cannot read {label} {path}: {exc}") from exc
    if _identity(before) != _identity(after):
        raise SnapshotError(f"{label} changed while being read: {path}")
    return data, after


def _json_object(data: bytes, label: str) -> Mapping[str, Any]:
    try:
        value = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SnapshotError(f"cannot parse {label}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise SnapshotError(f"{label} must be a JSON object")
    return value


def _safe_relative(value: object) -> Path:
    if not isinstance(value, str):
        raise SnapshotError("mapped cell lacks canonical_result_relative")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise SnapshotError(f"unsafe canonical mapped result path: {value!r}")
    if relative.parts[0] != "results" or relative.suffix != ".jsonl" or "mapped" not in relative.parts:
        raise SnapshotError(f"noncanonical mapped result path: {value!r}")
    return relative


def _families(plan: Mapping[str, Any], eval_ids: frozenset[str] | None = None) -> list[dict[str, Any]]:
    if plan.get("format") != PLAN_FORMAT:
        raise SnapshotError(f"unexpected TP2 plan format: {plan.get('format')!r}")
    cells = plan.get("cells")
    if not isinstance(cells, list) or plan.get("cell_count") != len(cells):
        raise SnapshotError("TP2 plan cell count is inconsistent")
    if eval_ids is not None and (not eval_ids or any(not value for value in eval_ids)):
        raise SnapshotError("evaluation filter must contain non-empty eval IDs")
    by_path: dict[Path, dict[str, Any]] = {}
    mapped_cells = 0
    mapped_eval_ids: set[str] = set()
    for cell in cells:
        if not isinstance(cell, Mapping):
            raise SnapshotError("TP2 plan cell must be an object")
        arm = cell.get("arm")
        if not isinstance(arm, str) or not arm.startswith("map:"):
            continue
        mapped_cells += 1
        eval_id = cell.get("eval_id")
        if not isinstance(eval_id, str) or not eval_id:
            raise SnapshotError(f"mapped cell lacks an eval ID for cell {cell.get('index')!r}")
        mapped_eval_ids.add(eval_id)
        if eval_ids is not None and eval_id not in eval_ids:
            continue
        relative = _safe_relative(cell.get("canonical_result_relative"))
        result_key = cell.get("result_key")
        index = cell.get("index")
        if not isinstance(result_key, str) or relative.stem != result_key:
            raise SnapshotError(f"mapped result key/path mismatch for cell {index!r}")
        if not isinstance(index, int):
            raise SnapshotError("mapped cell index must be an integer")
        units = cell.get("units")
        if not isinstance(units, list) or cell.get("id_count") != len(units):
            raise SnapshotError(f"mapped plan unit count mismatch for cell {index!r}")
        source_kind = cell.get("source_kind")
        if source_kind not in {"missing", "retry"}:
            raise SnapshotError(f"mapped plan source kind is invalid for cell {index!r}")
        pass_name = "retry" if source_kind == "retry" else "first"
        planned_rids: list[str] = []
        for unit in units:
            item_id = unit.get("id") if isinstance(unit, Mapping) else None
            if not isinstance(item_id, str) or not item_id:
                raise SnapshotError(f"mapped plan unit lacks an id for cell {index!r}")
            planned_rids.append(f"{item_id}|{pass_name}")
        if len(set(planned_rids)) != len(planned_rids):
            raise SnapshotError(f"mapped plan has duplicate RIDs for cell {index!r}")
        cell_rids = frozenset(planned_rids)
        identity = (arm, eval_id, result_key)
        family = by_path.setdefault(relative, {
            "relative": relative,
            "arm": arm,
            "eval_id": eval_id,
            "result_key": result_key,
            "cell_indexes": [],
            "planned_rids": set(),
        })
        if (family["arm"], family["eval_id"], family["result_key"]) != identity:
            raise SnapshotError(f"conflicting mapped family definitions for {relative}")
        duplicate_rids = family["planned_rids"] & cell_rids
        if duplicate_rids:
            duplicate = sorted(duplicate_rids)[0]
            raise SnapshotError(f"duplicate mapped family RID definition {duplicate!r} for {relative}")
        family["planned_rids"].update(cell_rids)
        family["cell_indexes"].append(index)
    if not mapped_cells:
        raise SnapshotError("TP2 plan contains no mapped families")
    if eval_ids is not None:
        missing_eval_ids = sorted(eval_ids - mapped_eval_ids)
        if missing_eval_ids:
            raise SnapshotError(f"evaluation filter is absent from mapped plan: {missing_eval_ids[0]!r}")
    if not by_path:
        raise SnapshotError("evaluation filter selects no mapped families")
    return [by_path[path] for path in sorted(by_path, key=Path.as_posix)]


def _header(data: bytes, path: Path, result_key: str) -> None:
    first = data.splitlines()[:1]
    if not first:
        raise SnapshotError(f"empty mapped RowLog: {path}")
    header = _json_object(first[0], f"RowLog header {path}").get("header")
    if not isinstance(header, Mapping) or header.get("result_key") != result_key:
        raise SnapshotError(f"mapped RowLog result key mismatch: {path}")


def _rids(data: bytes, path: Path) -> frozenset[str]:
    result: list[str] = []
    for line_number, line in enumerate(data.splitlines()[1:], start=2):
        row = _json_object(line, f"RowLog row {path}:{line_number}")
        rid = row.get("rid")
        if not isinstance(rid, str) or not rid:
            raise SnapshotError(f"mapped RowLog row lacks RID: {path}:{line_number}")
        result.append(rid)
    if len(set(result)) != len(result):
        raise SnapshotError(f"mapped RowLog contains duplicate RIDs: {path}")
    return frozenset(result)


def snapshot(
    *, source_root: Path, plan_path: Path, output: Path, eval_ids: Sequence[str] | None = None
) -> dict[str, Any]:
    """Verify and inventory exactly the mapped families selected by ``plan_path``."""
    if source_root.is_symlink() or not source_root.is_dir():
        raise SnapshotError(f"source root must be a real directory: {source_root}")
    source_root = source_root.resolve()
    plan_data, plan_info = _read_exact(plan_path, "TP2 plan")
    plan = _json_object(plan_data, "TP2 plan")
    selected_eval_ids = frozenset(eval_ids) if eval_ids is not None else None
    families = _families(plan, selected_eval_ids)
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise SnapshotError(f"refusing to overwrite snapshot manifest: {output}")
    _real_parents(output, Path(output.anchor), "snapshot manifest")
    if output.is_relative_to(source_root):
        raise SnapshotError("snapshot manifest must be outside the read-only Lambda source root")

    selected: list[dict[str, Any]] = []
    first_pass: dict[Path, tuple[str, tuple[int, int, int, int, int]]] = {}
    family_shards: dict[Path, tuple[Path, ...]] = {}
    for family in families:
        relative = family["relative"]
        base = source_root / relative
        _real_parents(base, source_root, "mapped RowLog")
        stem = base.name.removesuffix(".jsonl")
        shards = sorted(base.parent.glob(f"{stem}.shard*.jsonl"), key=lambda path: path.name)
        family_shards[base] = tuple(shards)
        artifacts = [base, *shards]
        records = []
        base_data: bytes | None = None
        for path in artifacts:
            info = _regular(path, "mapped RowLog")
            data, read_info = _read_exact(path, "mapped RowLog")
            if _identity(info) != _identity(read_info):
                raise SnapshotError(f"mapped RowLog changed before checksum: {path}")
            _header(data, path, family["result_key"])
            if path == base:
                base_data = data
            digest = hashlib.sha256(data).hexdigest()
            first_pass[path] = (digest, _identity(read_info))
            records.append({
                "path": path.relative_to(source_root).as_posix(),
                "bytes": len(data),
                "sha256": digest,
                "kind": "base" if path == base else "shard",
            })
        shard_absent_base_complete = not shards
        if shard_absent_base_complete:
            assert base_data is not None
            missing = sorted(family["planned_rids"] - _rids(base_data, base))
            if missing:
                raise SnapshotError(
                    f"mapped family without shard lacks planned RID {missing[0]!r}: {relative}"
                )
        selected.append({
            "arm": family["arm"],
            "eval_id": family["eval_id"],
            "result_key": family["result_key"],
            "cell_indexes": sorted(family["cell_indexes"]),
            "shard_absent_base_complete": shard_absent_base_complete,
            "artifacts": records,
        })

    # A wholly separate second pass is the quiescence gate.  Any content or
    # metadata drift aborts before the manifest is created.
    for path, (expected, identity) in first_pass.items():
        data, info = _read_exact(path, "mapped RowLog second pass")
        if _identity(info) != identity or hashlib.sha256(data).hexdigest() != expected:
            raise SnapshotError(f"mapped RowLog changed between checksum passes: {path}")
    for base, expected_shards in family_shards.items():
        stem = base.name.removesuffix(".jsonl")
        observed_shards = tuple(sorted(base.parent.glob(f"{stem}.shard*.jsonl"), key=lambda path: path.name))
        if observed_shards != expected_shards:
            raise SnapshotError(f"mapped family shard inventory changed between checksum passes: {base}")
    plan_again, plan_after = _read_exact(plan_path, "TP2 plan second pass")
    if _identity(plan_after) != _identity(plan_info) or plan_again != plan_data:
        raise SnapshotError("TP2 plan changed between checksum passes")

    artifact_count = sum(len(family["artifacts"]) for family in selected)
    manifest: dict[str, Any] = {
        "format": FORMAT,
        "source_root": str(source_root),
        "plan": str(plan_path.resolve()),
        "plan_sha256": hashlib.sha256(plan_data).hexdigest(),
        "plan_source_commit": plan.get("source_commit"),
        "eval_ids": sorted(selected_eval_ids) if selected_eval_ids is not None else None,
        "mapped_cell_count": sum(len(family["cell_indexes"]) for family in selected),
        "mapped_family_count": len(selected),
        "artifact_count": artifact_count,
        "families": selected,
        "checksum_passes": 2,
        "source_mutated": False,
        "network_contact": False,
        "execution_performed": False,
    }
    payload = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    try:
        descriptor = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        output.unlink(missing_ok=True)
        raise SnapshotError(f"cannot create exclusive snapshot manifest {output}: {exc}") from exc
    return manifest


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--source-root", type=Path, required=True, help="already-local Lambda KVT root")
    value.add_argument("--plan", type=Path, required=True, help="pinned TP2 blocked plan")
    value.add_argument("--output", type=Path, required=True, help="new local checksum manifest outside source root")
    value.add_argument(
        "--eval-id", action="append", dest="eval_ids",
        help="snapshot only this mapped evaluation (repeatable; unknown IDs fail closed)",
    )
    return value


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    print(json.dumps(snapshot(
        source_root=args.source_root, plan_path=args.plan, output=args.output, eval_ids=args.eval_ids,
    ), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
