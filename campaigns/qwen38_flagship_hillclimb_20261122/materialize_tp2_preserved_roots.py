#!/usr/bin/env python3
"""Split one completed frozen TP2 root into immutable base-only and shard-only roots.

Five canonical bases must already exist. The only base this tool may synthesize is the
absent DevEval LongBench2 base, and it is synthesized as the exact header line from
its validated canonical shard. No result rows are merged or rewritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from campaigns.qwen38_flagship_hillclimb_20261122 import build_tp2_execution_root as builder

FORMAT = "qwen38-tp2-preserved-roots-v1"


class MaterializeError(ValueError):
    """The completed TP2 root cannot be split without ambiguity."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _regular_file(root: Path, relative: Path) -> Path:
    if relative.is_absolute() or ".." in relative.parts:
        raise MaterializeError(f"unsafe relative path: {relative}")
    current = root
    if current.is_symlink() or not current.is_dir():
        raise MaterializeError(f"source root is missing, symlinked, or non-directory: {root}")
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise MaterializeError(f"refusing symlink in source path: {current}")
    if not current.is_file():
        raise MaterializeError(f"missing or non-regular source file: {current}")
    return current


def _shard_relative(base: Path) -> Path:
    return base.with_name(f"{base.stem}.shard0.jsonl")


def _read_rowlog(path: Path, result_key: str) -> tuple[bytes, list[dict[str, Any]]]:
    data = path.read_bytes()
    if not data or not data.endswith(b"\n"):
        raise MaterializeError(f"empty or torn RowLog: {path}")
    lines = data.splitlines(keepends=True)
    values: list[Any] = []
    for number, line in enumerate(lines, 1):
        try:
            values.append(json.loads(line))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MaterializeError(f"malformed JSON at {path}:{number}: {exc}") from exc
    first = values[0]
    if not isinstance(first, dict) or set(first) != {"header"} or not isinstance(first["header"], dict):
        raise MaterializeError(f"invalid canonical RowLog header: {path}")
    if first["header"].get("result_key") != result_key:
        raise MaterializeError(f"RowLog result_key mismatch at {path}")
    rows: list[dict[str, Any]] = []
    for number, value in enumerate(values[1:], 2):
        if not isinstance(value, dict) or not isinstance(value.get("rid"), str):
            raise MaterializeError(f"invalid RowLog row at {path}:{number}")
        rows.append(value)
    duplicates = sorted(rid for rid, count in Counter(row["rid"] for row in rows).items() if count != 1)
    if duplicates:
        raise MaterializeError(f"duplicate rows in {path}: {duplicates[:3]}")
    return lines[0], rows


def _load_plan(plan_path: Path) -> dict[str, Any]:
    try:
        plan = builder._load_plan(plan_path)
        builder._validate_plan_contract(plan)
    except builder.BuildError as exc:
        raise MaterializeError(str(exc)) from exc
    return plan


def _cell_inventory(plan: Mapping[str, Any]) -> tuple[list[Path], dict[Path, set[str]]]:
    expected: dict[Path, set[str]] = defaultdict(set)
    for cell in plan["cells"]:
        relative = Path(str(cell["canonical_result_relative"]))
        pass_name = "retry" if cell["source_kind"] == "retry" else "first"
        for unit in cell["units"]:
            expected[relative].add(f"{unit['id']}|{pass_name}")
    bases = sorted(expected, key=Path.as_posix)
    canonical = sorted(
        [spec.relative for spec in builder.BASE_SPECS] + [builder.DEV_LB2_RELATIVE],
        key=Path.as_posix,
    )
    if bases != canonical or len(bases) != 6:
        raise MaterializeError("TP2 plan does not resolve to the exact six canonical bases")
    return bases, expected


def materialize(*, execution_root: Path, plan_path: Path, base_destination: Path,
                shard_destination: Path) -> dict[str, Any]:
    """Atomically materialize exact six-file base-only and shard-only roots."""
    if base_destination.resolve() == shard_destination.resolve():
        raise MaterializeError("base and shard destinations must be distinct")
    for destination in (base_destination, shard_destination):
        if destination.exists() or destination.is_symlink():
            raise MaterializeError(f"destination already exists: {destination}")
    if execution_root.is_symlink() or not execution_root.is_dir():
        raise MaterializeError(f"execution root is missing, symlinked, or non-directory: {execution_root}")
    execution_root = execution_root.resolve()
    if base_destination.resolve().is_relative_to(execution_root) or shard_destination.resolve().is_relative_to(execution_root):
        raise MaterializeError("destinations must not be nested under the immutable execution root")

    plan = _load_plan(plan_path)
    bases, expected_rids = _cell_inventory(plan)
    prepared: list[tuple[Path, bytes, Path, bytes]] = []
    completed: set[tuple[Path, str]] = set()

    for relative in bases:
        shard_relative = _shard_relative(relative)
        result_dir = execution_root / relative.parent
        if result_dir.is_symlink() or not result_dir.is_dir():
            raise MaterializeError(f"missing, symlinked, or non-directory result directory: {result_dir}")
        shard = _regular_file(execution_root, shard_relative)
        observed_shards = sorted(result_dir.glob(f"{relative.stem}.shard*.jsonl"))
        unexpected_shards = [path for path in observed_shards if path != shard]
        if unexpected_shards:
            raise MaterializeError(f"unexpected non-canonical shards for {relative}: {unexpected_shards}")
        shard_header, shard_rows = _read_rowlog(shard, relative.stem)
        base = execution_root / relative
        if relative == builder.DEV_LB2_RELATIVE:
            if base.exists() or base.is_symlink():
                raise MaterializeError(f"DevEval LongBench2 base must be absent, not synthesized over: {base}")
            base_data = shard_header
        else:
            base = _regular_file(execution_root, relative)
            base_data = base.read_bytes()
            base_header, base_rows = _read_rowlog(base, relative.stem)
            if base_header != shard_header:
                raise MaterializeError(f"base/shard headers disagree for {relative}")
            for row in base_rows:
                completed.add((relative, row["rid"]))
        for row in shard_rows:
            completed.add((relative, row["rid"]))
        all_rids = ([row["rid"] for row in shard_rows] if relative == builder.DEV_LB2_RELATIVE else
                    [row["rid"] for row in base_rows] + [row["rid"] for row in shard_rows])
        duplicates = sorted(rid for rid, count in Counter(all_rids).items() if count != 1)
        if duplicates:
            raise MaterializeError(f"ambiguous duplicate physical rows for {relative}: {duplicates[:3]}")
        prepared.append((relative, base_data, shard_relative, shard.read_bytes()))

    missing = sorted(
        f"{relative.as_posix()}:{rid}"
        for relative, rids in expected_rids.items() for rid in rids
        if (relative, rid) not in completed
    )
    if missing:
        raise MaterializeError(f"TP2 execution is incomplete; missing planned rows: {missing[:3]}")
    expected_count = sum(len(rids) for rids in expected_rids.values())
    if expected_count != builder.EXPECTED_PLAN_UNITS:
        raise MaterializeError(f"unexpected logical row count: {expected_count}")

    stages = [
        base_destination.parent / f".{base_destination.name}.materializing-{os.getpid()}",
        shard_destination.parent / f".{shard_destination.name}.materializing-{os.getpid()}",
    ]
    if any(path.exists() or path.is_symlink() for path in stages):
        raise MaterializeError(f"staging path already exists: {stages}")
    artifacts = {"bases": [], "shards": []}
    try:
        for stage in stages:
            stage.mkdir(parents=True)
        for base_relative, base_data, shard_relative, shard_data in prepared:
            for stage, relative, data, label in (
                (stages[0], base_relative, base_data, "bases"),
                (stages[1], shard_relative, shard_data, "shards"),
            ):
                target = stage / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                artifacts[label].append({"path": relative.as_posix(), "bytes": len(data), "sha256": _sha256(data)})
        for stage, label in zip(stages, ("bases", "shards"), strict=True):
            actual = sorted(path.relative_to(stage).as_posix() for path in stage.rglob("*") if path.is_file())
            expected = sorted(item["path"] for item in artifacts[label])
            if actual != expected or len(actual) != 6:
                raise MaterializeError(f"{label} output inventory mismatch: actual={actual}, expected={expected}")
        base_destination.parent.mkdir(parents=True, exist_ok=True)
        shard_destination.parent.mkdir(parents=True, exist_ok=True)
        stages[0].rename(base_destination)
        stages[1].rename(shard_destination)
    except Exception:
        for stage in stages:
            shutil.rmtree(stage, ignore_errors=True)
        for destination in (base_destination, shard_destination):
            if destination.exists() and destination.is_dir():
                shutil.rmtree(destination, ignore_errors=True)
        raise

    return {
        "format": FORMAT,
        "schema_version": 1,
        "completed_logical": expected_count,
        "base_destination": str(base_destination),
        "shard_destination": str(shard_destination),
        "synthesized_header_only_base": builder.DEV_LB2_RELATIVE.as_posix(),
        "artifacts": artifacts,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-root", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--base-destination", required=True, type=Path)
    parser.add_argument("--shard-destination", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = materialize(
            execution_root=args.execution_root,
            plan_path=args.plan,
            base_destination=args.base_destination,
            shard_destination=args.shard_destination,
        )
    except MaterializeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
