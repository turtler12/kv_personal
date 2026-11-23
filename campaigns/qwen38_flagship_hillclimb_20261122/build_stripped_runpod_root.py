#!/usr/bin/env python3
"""Build the exact stripped 19-cell RunPod base root from preserved recovery A/B/C.

The six high-context cells are replaced by validated TP2 base-only artifacts. Their
legacy bases, shards, and scores never enter the base root. Legacy shards are emitted
separately for high-context lane assembly. The other thirteen cells retain every
validated original companion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from campaigns.qwen38_flagship_hillclimb_20261122 import assemble_runpod_recovery as recovery
from campaigns.qwen38_flagship_hillclimb_20261122.prepare_high_context_scoring import CELLS, _result_relative

FORMAT = "qwen38-stripped-runpod-root-v1"
HIGH_CONTEXT = {(eval_id, arm): (result_key, _result_relative(eval_id, arm, result_key))
                for eval_id, arm, result_key, _scorer, _lane in CELLS}


class StrippedRootError(ValueError):
    """Inputs cannot produce the exact canonical stripped root."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_relative(eval_id: str, arm: str, result_key: str) -> Path:
    return _result_relative(eval_id, arm, result_key)


def _validate_tp2_bases(root: Path) -> dict[tuple[str, str], Path]:
    resolved = recovery._validate_root("TP2 base-only", root)
    expected: dict[Path, tuple[str, str, str]] = {
        relative: (eval_id, arm, result_key)
        for (eval_id, arm), (result_key, relative) in HIGH_CONTEXT.items()
    }
    observed = sorted(
        (path.relative_to(resolved) for path in (resolved / "results").rglob("*") if path.is_file()),
        key=Path.as_posix,
    )
    if observed != sorted(expected, key=Path.as_posix):
        raise StrippedRootError("TP2 base-only root must contain exactly the six canonical base RowLogs")
    found: dict[tuple[str, str], Path] = {}
    for relative, (eval_id, arm, result_key) in expected.items():
        path = resolved / relative
        header = recovery._validate_rowlog(path, kind="TP2 canonical base")
        if header.get("eval_id") != eval_id or header.get("result_key") != result_key:
            raise StrippedRootError(f"TP2 base identity mismatch: {path}")
        if recovery.canonical_arm(header) != arm:
            raise StrippedRootError(f"TP2 base arm mismatch: {path}")
        found[(eval_id, arm)] = path
    return found


def validate_tp2_shards(root: Path) -> Path:
    """Require the exact six canonical shard0 RowLogs emitted by the TP2 materializer."""
    resolved = recovery._validate_root("TP2 shard-only", root)
    expected = {
        relative.with_name(f"{relative.stem}.shard0.jsonl"): (eval_id, arm, result_key)
        for (eval_id, arm), (result_key, relative) in HIGH_CONTEXT.items()
    }
    observed = sorted(
        (path.relative_to(resolved) for path in (resolved / "results").rglob("*") if path.is_file()),
        key=Path.as_posix,
    )
    if observed != sorted(expected, key=Path.as_posix):
        raise StrippedRootError("TP2 shard-only root must contain exactly the six canonical shard0 RowLogs")
    for relative, (eval_id, arm, result_key) in expected.items():
        path = resolved / relative
        header = recovery._validate_rowlog(path, kind="TP2 canonical shard")
        if (header.get("eval_id"), header.get("result_key"), header.get("shard")) != (eval_id, result_key, 0):
            raise StrippedRootError(f"TP2 shard identity mismatch: {path}")
        if recovery.canonical_arm(header) != arm:
            raise StrippedRootError(f"TP2 shard arm mismatch: {path}")
    return resolved


def _copy_verified(source: Path, target: Path) -> dict[str, Any]:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    size, digest = source.stat().st_size, _sha256(source)
    if target.stat().st_size != size or _sha256(target) != digest:
        raise StrippedRootError(f"copy verification failed: {source}")
    return {"path": target.as_posix(), "bytes": size, "sha256": digest}


def _inventory(root: Path) -> list[dict[str, Any]]:
    entries = []
    for path in sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        entries.append({"path": relative, "bytes": path.stat().st_size, "sha256": _sha256(path)})
    return entries


def build(*, root_a: Path, root_b: Path, root_c: Path, tp2_base_root: Path,
          destination: Path, legacy_shard_destination: Path) -> dict[str, Any]:
    """Atomically publish the stripped base root and legacy high-context shard root."""
    outputs = (destination.resolve(), legacy_shard_destination.resolve())
    if outputs[0] == outputs[1]:
        raise StrippedRootError("destinations must be distinct")
    for output in outputs:
        if output.exists() or output.is_symlink():
            raise StrippedRootError(f"destination already exists: {output}")

    roots = {name: recovery._validate_root(name, path) for name, path in
             (("A", root_a), ("B", root_b), ("C", root_c))}
    if len(set(roots.values())) != 3:
        raise StrippedRootError("recovery roots A, B, and C must be distinct")
    tp2 = tp2_base_root.resolve()
    if tp2 in set(roots.values()) or any(output.is_relative_to(source) for output in outputs for source in (*roots.values(), tp2)):
        raise StrippedRootError("outputs must not overlap or be nested under immutable inputs")
    found = {name: recovery._discover(name, root) for name, root in roots.items()}
    tp2_bases = _validate_tp2_bases(tp2_base_root)

    stages = tuple(output.parent / f".{output.name}.assembling-{os.getpid()}" for output in outputs)
    if any(stage.exists() or stage.is_symlink() for stage in stages):
        raise StrippedRootError("one or more staging paths already exist")
    selected: dict[Path, Path] = {}
    cells: list[dict[str, Any]] = []
    try:
        for stage in stages:
            stage.mkdir(parents=True)
        for root_name, eval_id, arm in recovery.owned_cells():
            candidate = found[root_name][(eval_id, arm)]
            canonical = _canonical_relative(eval_id, arm, candidate.result_key)
            actual = candidate.base.relative_to(candidate.root)
            if actual != canonical:
                raise StrippedRootError(f"non-canonical owned base path: {actual}; expected {canonical}")
            high = (eval_id, arm) in HIGH_CONTEXT
            artifacts: list[dict[str, Any]] = []
            if high:
                expected_key, expected_relative = HIGH_CONTEXT[(eval_id, arm)]
                if candidate.result_key != expected_key or canonical != expected_relative:
                    raise StrippedRootError(f"high-context result_key mismatch: {eval_id} {arm}")
                source = tp2_bases[(eval_id, arm)]
                copied = _copy_verified(source, stages[0] / canonical)
                copied["path"] = canonical.as_posix()
                artifacts.append(copied)
                companions = recovery._companions(candidate)
                legacy_shards = [path for path in companions if ".shard" in path.name]
                if not legacy_shards:
                    raise StrippedRootError(f"high-context cell has no legacy shards: {eval_id} {arm}")
                for source_shard in legacy_shards:
                    relative = source_shard.relative_to(candidate.root)
                    _copy_verified(source_shard, stages[1] / relative)
                source_kind = "tp2-base-only"
            else:
                for source in recovery._companions(candidate):
                    relative = source.relative_to(candidate.root)
                    previous = selected.get(relative)
                    if previous is not None:
                        raise StrippedRootError(f"conflicting selected artifact path {relative}: {previous} and {source}")
                    selected[relative] = source
                    copied = _copy_verified(source, stages[0] / relative)
                    copied["path"] = relative.as_posix()
                    artifacts.append(copied)
                source_kind = f"recovery-{root_name}"
            cells.append({"root": root_name, "eval_id": eval_id, "arm": arm,
                          "result_key": candidate.result_key, "canonical_result_relative": canonical.as_posix(),
                          "source": source_kind, "artifacts": artifacts})

        if len(cells) != 19 or sum(cell["source"] == "tp2-base-only" for cell in cells) != 6:
            raise StrippedRootError("internal ownership count drift")
        base_paths = [Path(cell["canonical_result_relative"]) for cell in cells]
        if len(set(base_paths)) != 19 or not all((stages[0] / path).is_file() for path in base_paths):
            raise StrippedRootError("output does not contain exactly 19 distinct canonical bases")
        for cell in cells:
            base = stages[0] / cell["canonical_result_relative"]
            header = recovery._validate_rowlog(base, kind="assembled canonical base")
            if header.get("result_key") != cell["result_key"] or header.get("eval_id") != cell["eval_id"]:
                raise StrippedRootError(f"assembled base identity mismatch: {base}")
            if recovery.canonical_arm(header) != cell["arm"]:
                raise StrippedRootError(f"assembled base arm mismatch: {base}")
            if cell["source"] == "tp2-base-only":
                if list(base.parent.glob(f"{base.stem}.shard*.jsonl")) or (base.parent / f"{base.stem}.scores").exists():
                    raise StrippedRootError(f"high-context companions were not stripped: {base}")

        manifest = {"format": FORMAT, "schema_version": 1, "owned_cells": 19,
                    "replaced_high_context_cells": 6, "cells": cells,
                    "base_inventory": _inventory(stages[0]), "legacy_shard_inventory": _inventory(stages[1])}
        (stages[0] / "stripped-runpod-root-manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        destination.parent.mkdir(parents=True, exist_ok=True)
        legacy_shard_destination.parent.mkdir(parents=True, exist_ok=True)
        stages[0].rename(destination)
        stages[1].rename(legacy_shard_destination)
        return manifest
    except Exception:
        for stage in stages:
            shutil.rmtree(stage, ignore_errors=True)
        for output in outputs:
            if output.exists():
                shutil.rmtree(output, ignore_errors=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root-a", "root-b", "root-c", "tp2-base-root", "destination", "legacy-shard-destination"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = build(**vars(args))
    except (StrippedRootError, recovery.RecoveryAssemblyError, OSError) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps({"owned_cells": report["owned_cells"], "replaced": report["replaced_high_context_cells"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
