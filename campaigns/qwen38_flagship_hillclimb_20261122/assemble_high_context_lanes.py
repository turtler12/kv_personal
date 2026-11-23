#!/usr/bin/env python3
"""Assemble deterministic high-context recovery lanes from canonical bases and shards.

The preserved root supplies the canonical base RowLogs for exactly six cells. TP1 and
TP2 roots are shard-only inputs. Their rows are validated and merged into one
canonical shard per cell under recovery lanes A, B, and C. Inputs are never mutated,
and no lane is published unless every cell validates and all three outputs can be
materialized atomically from staging directories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from campaigns.qwen38_flagship_hillclimb_20261122.prepare_high_context_scoring import (
    CELLS,
    _result_relative,
)
from kvt.store.rowlog import RowLogError, read_rowlog

FORMAT = "qwen38-high-context-lane-assembly-v1"


class LaneAssemblyError(ValueError):
    """Raised when high-context lane inputs are unsafe, ambiguous, or incomplete."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _regular_root(root: Path, label: str) -> Path:
    resolved = root.resolve()
    results = resolved / "results"
    if results.is_symlink() or not results.is_dir():
        raise LaneAssemblyError(f"{label} has no regular results directory: {resolved}")
    for directory, dirnames, filenames in os.walk(results, followlinks=False):
        parent = Path(directory)
        for name in sorted((*dirnames, *filenames)):
            if (parent / name).is_symlink():
                raise LaneAssemblyError(f"refusing symlink in {label}: {parent / name}")
    return resolved


def _read_regular_rowlog(path: Path, label: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    if path.is_symlink() or not path.is_file():
        raise LaneAssemblyError(f"missing or non-regular {label}: {path}")
    raw = path.read_bytes()
    if not raw or not raw.endswith(b"\n"):
        raise LaneAssemblyError(f"torn or empty {label}: {path}")
    try:
        header, rows = read_rowlog(path)
    except (OSError, RowLogError) as exc:
        raise LaneAssemblyError(str(exc)) from exc
    if not isinstance(header, dict) or not header:
        raise LaneAssemblyError(f"missing RowLog header: {path}")
    return header, rows


def _identity(header: Mapping[str, Any]) -> tuple[Any, Any]:
    return header.get("eval_id"), header.get("result_key")


def _collect_cell(
    *, preserved: Path, shard_roots: Mapping[str, Path], eval_id: str, arm: str,
    result_key: str, lane: str,
) -> dict[str, Any]:
    relative = _result_relative(eval_id, arm, result_key)
    base = preserved / relative
    base_header, _ = _read_regular_rowlog(base, "canonical base RowLog")
    expected = (eval_id, result_key)
    if _identity(base_header) != expected or base.stem != result_key:
        raise LaneAssemblyError(f"canonical base identity mismatch: {base}")

    # The preserved input is deliberately base-only for these cells. Accepting old
    # shards would make the assembled union depend on an undeclared third source.
    preserved_shards = sorted(base.parent.glob(f"{base.stem}.shard*.jsonl"))
    if preserved_shards:
        raise LaneAssemblyError(f"preserved canonical base has undeclared shards: {base}")

    merged: dict[str, tuple[dict[str, Any], str, Path]] = {}
    sources: list[dict[str, Any]] = []
    for source_name in ("tp1", "tp2"):
        source_base = shard_roots[source_name] / relative
        if source_base.exists() or source_base.is_symlink():
            raise LaneAssemblyError(f"{source_name} input is not shard-only: {source_base}")
        shards = sorted(source_base.parent.glob(f"{source_base.stem}.shard*.jsonl")) if source_base.parent.is_dir() else []
        for shard in shards:
            header, rows = _read_regular_rowlog(shard, f"{source_name} result shard")
            if _identity(header) != expected:
                raise LaneAssemblyError(f"{source_name} shard identity mismatch: {shard}")
            for rid, row in rows.items():
                previous = merged.get(rid)
                if previous is not None:
                    condition = "duplicate" if previous[0] == row else "conflicting"
                    raise LaneAssemblyError(
                        f"{condition} result rid {rid!r}: {previous[2]} and {shard}"
                    )
                merged[rid] = (row, source_name, shard)
            sources.append({
                "source": source_name,
                "artifact": shard.relative_to(shard_roots[source_name]).as_posix(),
                "bytes": shard.stat().st_size,
                "sha256": _sha256(shard),
                "row_count": len(rows),
            })
    if not sources or not merged:
        raise LaneAssemblyError(f"no TP1/TP2 recovery rows for {eval_id} {arm}")

    return {
        "lane": lane.upper(),
        "eval_id": eval_id,
        "arm": arm,
        "result_key": result_key,
        "relative": relative,
        "base": base,
        "base_header": base_header,
        "base_bytes": base.stat().st_size,
        "base_sha256": _sha256(base),
        "rows": merged,
        "sources": sources,
    }


def _line(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _write_lane(staging: Path, lane: str, cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    inventory_cells: list[dict[str, Any]] = []
    for cell in cells:
        relative = Path(cell["relative"])
        target = staging / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(cell["base"]), target)
        if target.stat().st_size != cell["base_bytes"] or _sha256(target) != cell["base_sha256"]:
            raise LaneAssemblyError(f"canonical base copy verification failed: {cell['base']}")
        shard = target.with_name(f"{target.stem}.shard0.jsonl")
        shard_header = dict(cell["base_header"])
        shard_header["shard"] = 0
        with shard.open("wb") as stream:
            stream.write(_line({"header": shard_header}))
            for rid in sorted(cell["rows"]):
                stream.write(_line(cell["rows"][rid][0]))
        inventory_cells.append({
            "eval_id": cell["eval_id"],
            "arm": cell["arm"],
            "result_key": cell["result_key"],
            "canonical_result_relative": relative.as_posix(),
            "base": {"bytes": target.stat().st_size, "sha256": _sha256(target)},
            "merged_shard": {
                "path": shard.relative_to(staging).as_posix(),
                "bytes": shard.stat().st_size,
                "sha256": _sha256(shard),
                "row_count": len(cell["rows"]),
            },
            "sources": cell["sources"],
        })
    manifest = {"format": FORMAT, "schema_version": 1, "lane": lane, "cells": inventory_cells}
    manifest_path = staging / "high-context-lane-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    lines = []
    for path in sorted((p for p in staging.rglob("*") if p.is_file()), key=lambda p: p.relative_to(staging).as_posix()):
        lines.append(f"{_sha256(path)}  {path.relative_to(staging).as_posix()}")
    (staging / "high-context-lane.sha256").write_text("\n".join(lines) + "\n")
    return manifest


def assemble(
    *, preserved_root: Path, tp1_root: Path, tp2_root: Path,
    recovery_a: Path, recovery_b: Path, recovery_c: Path,
) -> dict[str, Any]:
    """Build recovery A/B/C roots for the six high-context scoring cells."""
    preserved = _regular_root(preserved_root, "preserved root")
    shard_roots = {
        "tp1": _regular_root(tp1_root, "TP1 shard root"),
        "tp2": _regular_root(tp2_root, "TP2 shard root"),
    }
    if len({preserved, *shard_roots.values()}) != 3:
        raise LaneAssemblyError("preserved, TP1, and TP2 roots must be distinct")
    outputs = {"A": recovery_a.resolve(), "B": recovery_b.resolve(), "C": recovery_c.resolve()}
    if len(set(outputs.values())) != 3:
        raise LaneAssemblyError("recovery A, B, and C destinations must be distinct")
    for lane, destination in outputs.items():
        if destination.exists() or destination.is_symlink():
            raise LaneAssemblyError(f"recovery {lane} destination already exists: {destination}")

    cells = [
        _collect_cell(preserved=preserved, shard_roots=shard_roots, eval_id=eval_id,
                      arm=arm, result_key=result_key, lane=lane)
        for eval_id, arm, result_key, _scorer, lane in CELLS
    ]
    by_lane = {lane: [cell for cell in cells if cell["lane"] == lane] for lane in outputs}
    if {lane: len(values) for lane, values in by_lane.items()} != {"A": 3, "B": 2, "C": 1}:
        raise LaneAssemblyError("internal six-cell lane ownership drift")

    stagings = {lane: dest.parent / f".{dest.name}.assembling-{os.getpid()}" for lane, dest in outputs.items()}
    if any(path.exists() or path.is_symlink() for path in stagings.values()):
        raise LaneAssemblyError("one or more lane staging paths already exist")
    manifests: dict[str, Any] = {}
    try:
        for lane in ("A", "B", "C"):
            stagings[lane].mkdir(parents=True)
            manifests[lane] = _write_lane(stagings[lane], lane, by_lane[lane])
        for lane in ("A", "B", "C"):
            outputs[lane].parent.mkdir(parents=True, exist_ok=True)
            stagings[lane].rename(outputs[lane])
        return {"format": FORMAT, "lanes": manifests}
    except Exception:
        for staging in stagings.values():
            shutil.rmtree(staging, ignore_errors=True)
        # Publishing happens only after all staging writes succeed. Rename failures are
        # rare but must not leave an apparently complete multi-lane result.
        for destination in outputs.values():
            if destination.exists():
                shutil.rmtree(destination, ignore_errors=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preserved-root", type=Path, required=True)
    parser.add_argument("--tp1-root", type=Path, required=True)
    parser.add_argument("--tp2-root", type=Path, required=True)
    parser.add_argument("--recovery-a", type=Path, required=True)
    parser.add_argument("--recovery-b", type=Path, required=True)
    parser.add_argument("--recovery-c", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = assemble(**vars(args))
    except (LaneAssemblyError, OSError) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps({"cells": sum(len(lane["cells"]) for lane in result["lanes"].values())}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
