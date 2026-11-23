#!/usr/bin/env python3
"""Assemble the 19 RunPod-owned campaign cells from recovery roots A, B, and C.

Inputs are read-only KVT roots. Cells are identified from validated result RowLog
headers, not filenames. Only the explicitly owned cells and all of their result
shards and score RowLogs are copied to a new KVT-relative output root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from campaigns.frozen_scoring_parity_20261122.extract_evidence import canonical_arm
from campaigns.qwen38_flagship_hillclimb_20261122.curate_provider_results import (
    BCB_MAPPED_ARM,
    GENERIC_TASK_MAPPED_ARMS,
    NATIVE_ARM,
)
from kvt.store.rowlog import RowLogError, read_rowlog, read_with_shards, shard_paths

FORMAT = "qwen38-runpod-recovery-assembly-v1"
ROOT_OWNERSHIP: Mapping[str, tuple[tuple[str, str], ...]] = {
    "A": (
        *(
            (eval_id, BCB_MAPPED_ARM)
            for eval_id in (
                "parity_math500@off",
                "parity_bamboo84@off",
                "parity_locomo200@off",
                "parity_mrcr200@off",
            )
        ),
        *(("parity_mrcr200@off", arm) for arm in GENERIC_TASK_MAPPED_ARMS),
    ),
    "B": (
        *(
            (eval_id, BCB_MAPPED_ARM)
            for eval_id in (
                "parity_mbpp257@off",
                "parity_bcb100@off",
                "parity_arc_chat@off",
                "parity_longhealth200@off",
                "parity_longbench2_200@off",
            )
        ),
        *(("parity_longbench2_200@off", arm) for arm in GENERIC_TASK_MAPPED_ARMS),
    ),
    "C": (
        *(
            (eval_id, BCB_MAPPED_ARM)
            for eval_id in (
                "parity_humaneval164@off",
                "parity_contractnli300@off",
                "parity_ruler200@off",
                "parity_quality200@off",
            )
        ),
        ("parity_mrcr200@off", NATIVE_ARM),
        ("parity_longbench2_200@off", NATIVE_ARM),
    ),
}


class RecoveryAssemblyError(ValueError):
    """Raised when recovery artifacts are incomplete, ambiguous, or unsafe."""


@dataclass(frozen=True)
class Candidate:
    root_name: str
    root: Path
    base: Path
    eval_id: str
    arm: str
    result_key: str


def owned_cells() -> tuple[tuple[str, str, str], ...]:
    """Return ``(root name, eval id, arm)`` ownership in deterministic order."""
    return tuple(
        (root_name, eval_id, arm) for root_name in ("A", "B", "C") for eval_id, arm in ROOT_OWNERSHIP[root_name]
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_rowlog(path: Path, *, kind: str) -> dict[str, Any]:
    if path.is_symlink():
        raise RecoveryAssemblyError(f"refusing symlink {kind}: {path}")
    if not path.is_file():
        raise RecoveryAssemblyError(f"missing or non-regular {kind}: {path}")
    data = path.read_bytes()
    if not data or not data.endswith(b"\n"):
        raise RecoveryAssemblyError(f"torn or empty RowLog: {path}")
    try:
        header, _ = read_rowlog(path)
    except RowLogError as exc:
        raise RecoveryAssemblyError(str(exc)) from exc
    if not header:
        raise RecoveryAssemblyError(f"RowLog has no header: {path}")
    return header


def _validate_root(root_name: str, root: Path) -> Path:
    resolved = root.resolve()
    results = resolved / "results"
    if results.is_symlink() or not results.is_dir():
        raise RecoveryAssemblyError(f"recovery root {root_name} has no regular results directory: {resolved}")
    for directory, dirnames, filenames in os.walk(results, followlinks=False):
        parent = Path(directory)
        for name in sorted((*dirnames, *filenames)):
            if (parent / name).is_symlink():
                raise RecoveryAssemblyError(f"refusing symlink in recovery root {root_name}: {parent / name}")
    return resolved


def _discover(root_name: str, root: Path) -> dict[tuple[str, str], Candidate]:
    wanted = set(ROOT_OWNERSHIP[root_name])
    found: dict[tuple[str, str], Candidate] = {}
    for path in sorted((root / "results").rglob("*.jsonl")):
        if ".scores" in path.parts or ".shard" in path.name:
            continue
        header = _validate_rowlog(path, kind="result RowLog")
        eval_id = header.get("eval_id")
        arm = canonical_arm(header)
        result_key = header.get("result_key")
        if not isinstance(eval_id, str) or arm is None or not isinstance(result_key, str):
            continue
        key = (eval_id, arm)
        if key not in wanted:
            continue
        try:
            union_header, _ = read_with_shards(path)
        except RowLogError as exc:
            raise RecoveryAssemblyError(str(exc)) from exc
        if union_header != header:
            raise RecoveryAssemblyError(f"conflicting base/shard headers for {path}")
        candidate = Candidate(root_name, root, path, eval_id, arm, result_key)
        previous = found.get(key)
        if previous is not None:
            raise RecoveryAssemblyError(
                f"duplicate owned cell in root {root_name}: {eval_id} {arm}: {previous.base} and {path}"
            )
        found[key] = candidate
    missing = [key for key in ROOT_OWNERSHIP[root_name] if key not in found]
    if missing:
        raise RecoveryAssemblyError(
            f"missing owned cells in root {root_name}: " + ", ".join(f"{eval_id} {arm}" for eval_id, arm in missing)
        )
    return found


def _companions(candidate: Candidate) -> list[Path]:
    base = candidate.base
    files = [base, *shard_paths(base)]
    for shard in files[1:]:
        header = _validate_rowlog(shard, kind="result shard")
        if header.get("result_key") != candidate.result_key:
            raise RecoveryAssemblyError(
                f"conflicting shard/result key: {shard} has {header.get('result_key')!r}, "
                f"expected {candidate.result_key!r}"
            )
    score_dir = base.parent / f"{base.stem}.scores"
    if score_dir.exists() or score_dir.is_symlink():
        if score_dir.is_symlink() or not score_dir.is_dir():
            raise RecoveryAssemblyError(f"refusing non-directory score path: {score_dir}")
        scores = sorted(score_dir.glob("*.jsonl"))
        for score in scores:
            header = _validate_rowlog(score, kind="score RowLog")
            if header.get("result_key") != candidate.result_key:
                raise RecoveryAssemblyError(
                    f"conflicting score/result key: {score} has {header.get('result_key')!r}, "
                    f"expected {candidate.result_key!r}"
                )
        files.extend(scores)
    return files


def assemble(*, root_a: Path, root_b: Path, root_c: Path, destination: Path) -> dict[str, Any]:
    """Build a validated KVT root containing exactly the 19 owned cells."""
    if destination.exists() or destination.is_symlink():
        raise RecoveryAssemblyError(f"destination already exists: {destination}")
    roots = {name: _validate_root(name, path) for name, path in (("A", root_a), ("B", root_b), ("C", root_c))}
    if len(set(roots.values())) != 3:
        raise RecoveryAssemblyError("recovery roots A, B, and C must be distinct")
    found = {name: _discover(name, root) for name, root in roots.items()}
    staging = destination.parent / f".{destination.name}.assembling-{os.getpid()}"
    if staging.exists() or staging.is_symlink():
        raise RecoveryAssemblyError(f"staging path already exists: {staging}")

    selected_paths: dict[Path, tuple[int, str, Path]] = {}
    inventory: list[dict[str, Any]] = []
    try:
        staging.mkdir(parents=True)
        for root_name, eval_id, arm in owned_cells():
            candidate = found[root_name][(eval_id, arm)]
            artifacts = []
            for source in _companions(candidate):
                relative = source.relative_to(candidate.root)
                size, digest = source.stat().st_size, _sha256(source)
                previous = selected_paths.get(relative)
                if previous is not None:
                    condition = "duplicate" if previous[:2] == (size, digest) else "conflicting"
                    raise RecoveryAssemblyError(
                        f"{condition} selected artifact path {relative}: {previous[2]} and {source}"
                    )
                target = staging / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                if target.stat().st_size != size or _sha256(target) != digest:
                    raise RecoveryAssemblyError(f"copy verification failed: {source}")
                selected_paths[relative] = (size, digest, source)
                artifacts.append({"path": relative.as_posix(), "bytes": size, "sha256": digest})
            inventory.append({"root": root_name, "eval_id": eval_id, "arm": arm, "artifacts": artifacts})
        manifest = {"format": FORMAT, "cells": inventory}
        (staging / "recovery-assembly-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging.rename(destination)
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-a", type=Path, required=True)
    parser.add_argument("--root-b", type=Path, required=True)
    parser.add_argument("--root-c", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = assemble(
        root_a=args.root_a,
        root_b=args.root_b,
        root_c=args.root_c,
        destination=args.destination,
    )
    print(json.dumps({"destination": str(args.destination), "cells": len(manifest["cells"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
