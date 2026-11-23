#!/usr/bin/env python3
"""Curate the exact provider-owned RowLogs for the frozen flagship campaign.

All four provider roots are read-only. Result cells are discovered from validated
RowLog headers, never from result-key filenames. The destination must not exist
and is published only after every requested cell, shard, and score RowLog has
been validated and copied with its KVT-relative path intact.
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
from kvt.store.rowlog import RowLogError, read_rowlog, read_with_shards, shard_paths

FORMAT = "qwen38-provider-result-curation-v2"
MAPPED_ARMS = (
    "map:sup1k_s2_tok",
    "map:task_deveval_qwen38_frozen",
    "map:task_bcb_t1024_qwen38_frozen",
)
GENERIC_TASK_MAPPED_ARMS = MAPPED_ARMS[:2]
BCB_MAPPED_ARM = MAPPED_ARMS[2]
ALL_EVALS = (
    "parity_mbpp257@off",
    "parity_humaneval164@off",
    "parity_bcb100@off",
    "parity_math500@off",
    "parity_arc_chat@off",
    "parity_contractnli300@off",
    "parity_longhealth200@off",
    "parity_bamboo84@off",
    "parity_ruler200@off",
    "parity_mrcr200@off",
    "parity_locomo200@off",
    "parity_quality200@off",
    "parity_longbench2_200@off",
)
RUNPOD_NATIVE_EVALS = ("parity_mrcr200@off", "parity_longbench2_200@off")
LAMBDA_NATIVE_EVALS = tuple(eval_id for eval_id in ALL_EVALS if eval_id not in RUNPOD_NATIVE_EVALS)
LAMBDA_MAPPED_EVALS = LAMBDA_NATIVE_EVALS[::2]
RUNPOD_AUX_MAPPED_EVALS = tuple(
    eval_id for eval_id in LAMBDA_NATIVE_EVALS if eval_id not in LAMBDA_MAPPED_EVALS
)
NATIVE_ARM = "native:receiver"


class CurationError(ValueError):
    """Raised when provider artifacts cannot be curated unambiguously and safely."""


@dataclass(frozen=True)
class Cell:
    provider: str
    eval_id: str
    arm: str


@dataclass(frozen=True)
class Candidate:
    provider: str
    root: Path
    base: Path
    eval_id: str
    arm: str
    result_key: str


def requested_cells() -> tuple[Cell, ...]:
    """Return the campaign's provider split in deterministic order."""
    cells = [Cell("lambda_native", eval_id, NATIVE_ARM) for eval_id in LAMBDA_NATIVE_EVALS]
    cells.extend(
        Cell("lambda_mapped", eval_id, arm)
        for eval_id in LAMBDA_MAPPED_EVALS
        for arm in GENERIC_TASK_MAPPED_ARMS
    )
    cells.extend(
        Cell("runpod_aux", eval_id, arm)
        for eval_id in RUNPOD_AUX_MAPPED_EVALS
        for arm in GENERIC_TASK_MAPPED_ARMS
    )
    cells.extend(Cell("runpod", eval_id, BCB_MAPPED_ARM) for eval_id in ALL_EVALS)
    cells.extend(
        Cell("runpod", eval_id, arm)
        for eval_id in RUNPOD_NATIVE_EVALS
        for arm in GENERIC_TASK_MAPPED_ARMS
    )
    cells.extend(Cell("runpod", eval_id, NATIVE_ARM) for eval_id in RUNPOD_NATIVE_EVALS)
    return tuple(cells)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_regular(path: Path, *, kind: str) -> None:
    if path.is_symlink():
        raise CurationError(f"refusing symlink {kind}: {path}")
    if not path.is_file():
        raise CurationError(f"refusing non-regular {kind}: {path}")
    data = path.read_bytes()
    if not data or not data.endswith(b"\n"):
        raise CurationError(f"incomplete KVT RowLog: {path}")
    try:
        header, _ = read_rowlog(path)
    except RowLogError as exc:
        raise CurationError(str(exc)) from exc
    if not header:
        raise CurationError(f"KVT RowLog has no header: {path}")


def _reject_symlinks(results: Path) -> None:
    if results.is_symlink():
        raise CurationError(f"refusing symlink results root: {results}")
    if not results.is_dir():
        raise CurationError(f"provider root has no results directory: {results.parent}")
    for directory, dirnames, filenames in os.walk(results, followlinks=False):
        parent = Path(directory)
        for name in sorted((*dirnames, *filenames)):
            path = parent / name
            if path.is_symlink():
                raise CurationError(f"refusing symlink in provider results: {path}")


def _candidate(provider: str, root: Path, path: Path) -> Candidate | None:
    _validate_regular(path, kind="result RowLog")
    try:
        header, _ = read_with_shards(path)
    except RowLogError as exc:
        raise CurationError(str(exc)) from exc
    eval_id = header.get("eval_id")
    arm = canonical_arm(header)
    result_key = header.get("result_key")
    if not isinstance(eval_id, str) or arm is None or not isinstance(result_key, str):
        return None
    return Candidate(provider, root, path, eval_id, arm, result_key)


def discover(provider_roots: Mapping[str, Path]) -> dict[tuple[str, str], Candidate]:
    """Discover every requested cell once across the provider roots."""
    wanted = {(cell.eval_id, cell.arm): cell.provider for cell in requested_cells()}
    found: dict[tuple[str, str], Candidate] = {}
    for provider in sorted(provider_roots):
        root = provider_roots[provider].resolve()
        results = root / "results"
        _reject_symlinks(results)
        for path in sorted(results.rglob("*.jsonl")):
            if ".scores" in path.parts or ".shard" in path.name:
                continue
            candidate = _candidate(provider, root, path)
            if candidate is None:
                continue
            key = (candidate.eval_id, candidate.arm)
            expected_provider = wanted.get(key)
            if expected_provider is None or provider != expected_provider:
                # Provider roots may legitimately overlap because KVT caches prior
                # results. Select only the campaign-owned provider for each cell.
                continue
            previous = found.get(key)
            if previous is not None:
                raise CurationError(
                    f"duplicate requested cell {key[0]} {key[1]}: {previous.base} and {path}"
                )
            found[key] = candidate
    missing = [cell for cell in requested_cells() if (cell.eval_id, cell.arm) not in found]
    if missing:
        raise CurationError(
            "missing requested cells: "
            + ", ".join(f"{cell.provider}:{cell.eval_id} {cell.arm}" for cell in missing)
        )
    return found


def _cell_files(candidate: Candidate) -> list[Path]:
    base = candidate.base
    files = [base, *shard_paths(base)]
    score_dir = base.parent / f"{base.stem}.scores"
    if score_dir.exists():
        if score_dir.is_symlink() or not score_dir.is_dir():
            raise CurationError(f"refusing non-directory score path: {score_dir}")
        files.extend(sorted(score_dir.glob("*.jsonl")))
    for path in files:
        _validate_regular(path, kind="artifact")
        header, _ = read_rowlog(path)
        if path.parent == score_dir and header.get("result_key") != candidate.result_key:
            raise CurationError(
                f"score/result key mismatch: {path} has {header.get('result_key')!r}, "
                f"expected {candidate.result_key!r}"
            )
    return files


def curate(
    *,
    lambda_native_root: Path,
    lambda_mapped_root: Path,
    runpod_aux_root: Path,
    runpod_root: Path,
    destination: Path,
) -> dict[str, Any]:
    """Validate and copy the exact campaign cells into a new destination."""
    if destination.exists() or destination.is_symlink():
        raise CurationError(f"destination already exists: {destination}")
    provider_roots = {
        "lambda_native": lambda_native_root,
        "lambda_mapped": lambda_mapped_root,
        "runpod_aux": runpod_aux_root,
        "runpod": runpod_root,
    }
    found = discover(provider_roots)
    staging = destination.parent / f".{destination.name}.curating-{os.getpid()}"
    if staging.exists() or staging.is_symlink():
        raise CurationError(f"staging path already exists: {staging}")

    inventory: list[dict[str, Any]] = []
    copied: set[Path] = set()
    try:
        staging.mkdir(parents=True)
        for cell in requested_cells():
            candidate = found[(cell.eval_id, cell.arm)]
            artifacts = []
            for source in _cell_files(candidate):
                relative = source.relative_to(candidate.root)
                if relative in copied:
                    raise CurationError(f"duplicate selected artifact path: {relative}")
                copied.add(relative)
                target = staging / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                source_digest = _sha256(source)
                if target.stat().st_size != source.stat().st_size or _sha256(target) != source_digest:
                    raise CurationError(f"copy verification failed: {source}")
                artifacts.append(
                    {"path": relative.as_posix(), "bytes": source.stat().st_size, "sha256": source_digest}
                )
            inventory.append(
                {"provider": cell.provider, "eval_id": cell.eval_id, "arm": cell.arm, "artifacts": artifacts}
            )
        manifest = {"format": FORMAT, "cells": inventory}
        (staging / "curation-manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        staging.rename(destination)
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lambda-native-root", type=Path, required=True)
    parser.add_argument("--lambda-mapped-root", type=Path, required=True)
    parser.add_argument("--runpod-aux-root", type=Path, required=True)
    parser.add_argument("--runpod-root", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = curate(
        lambda_native_root=args.lambda_native_root,
        lambda_mapped_root=args.lambda_mapped_root,
        runpod_aux_root=args.runpod_aux_root,
        runpod_root=args.runpod_root,
        destination=args.destination,
    )
    print(json.dumps({"destination": str(args.destination), "cells": len(manifest["cells"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
