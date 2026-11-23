#!/usr/bin/env python3
"""Materialize one provider root with explicit exact-cell and shard recovery overlays.

All inputs are read-only. The destination must be new. Exact overlays replace one
complete cell. Shard overlays retain the preserved base RowLog, add only new or
identical result shards, and accept score RowLogs only when they are identical to
or an append-only extension of the preserved score RowLog.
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
from campaigns.qwen38_flagship_hillclimb_20261122.curate_provider_results import requested_cells
from kvt.store.rowlog import RowLogError, read_rowlog, read_with_shards, shard_paths

FORMAT = "qwen38-provider-root-overlay-v1"
SPEC_FORMAT = "qwen38-provider-overlay-spec-v1"
MODES = ("exact", "shard")


class OverlayError(ValueError):
    """Raised when an overlay cannot be applied unambiguously and safely."""


@dataclass(frozen=True)
class Candidate:
    root: Path
    base: Path
    eval_id: str
    arm: str
    result_key: str


@dataclass(frozen=True)
class Overlay:
    mode: str
    candidate: Candidate


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_root(root: Path, *, label: str) -> Path:
    resolved = root.resolve()
    results = resolved / "results"
    if results.is_symlink() or not results.is_dir():
        raise OverlayError(f"{label} has no regular results directory: {resolved}")
    for directory, dirnames, filenames in os.walk(results, followlinks=False):
        parent = Path(directory)
        for name in sorted((*dirnames, *filenames)):
            if (parent / name).is_symlink():
                raise OverlayError(f"refusing symlink in {label}: {parent / name}")
    return resolved


def _validate_rowlog(path: Path, *, kind: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise OverlayError(f"missing or non-regular {kind}: {path}")
    data = path.read_bytes()
    if not data or not data.endswith(b"\n"):
        raise OverlayError(f"torn or empty RowLog: {path}")
    try:
        header, _ = read_rowlog(path)
    except RowLogError as exc:
        raise OverlayError(str(exc)) from exc
    if not header:
        raise OverlayError(f"RowLog has no header: {path}")
    return header


def _discover(root: Path, wanted: set[tuple[str, str]], *, label: str) -> dict[tuple[str, str], Candidate]:
    found: dict[tuple[str, str], Candidate] = {}
    for path in sorted((root / "results").rglob("*.jsonl")):
        if any(part.endswith(".scores") for part in path.parts) or ".shard" in path.name:
            continue
        header = _validate_rowlog(path, kind=f"{label} result RowLog")
        eval_id, arm, result_key = header.get("eval_id"), canonical_arm(header), header.get("result_key")
        if not isinstance(eval_id, str) or arm is None or not isinstance(result_key, str):
            continue
        key = (eval_id, arm)
        if key not in wanted:
            continue
        try:
            read_with_shards(path)
        except RowLogError as exc:
            raise OverlayError(str(exc)) from exc
        candidate = Candidate(root, path, eval_id, arm, result_key)
        previous = found.get(key)
        if previous is not None:
            raise OverlayError(f"duplicate {label} cell {eval_id} {arm}: {previous.base} and {path}")
        found[key] = candidate
    return found


def _companions(candidate: Candidate) -> dict[Path, Path]:
    files = [candidate.base, *shard_paths(candidate.base)]
    score_dir = candidate.base.parent / f"{candidate.base.stem}.scores"
    if score_dir.exists() or score_dir.is_symlink():
        if score_dir.is_symlink() or not score_dir.is_dir():
            raise OverlayError(f"refusing non-directory score path: {score_dir}")
        files.extend(sorted(path for path in score_dir.glob("*.jsonl") if not path.name.startswith("._")))
    out: dict[Path, Path] = {}
    for path in files:
        header = _validate_rowlog(path, kind="cell artifact")
        if header.get("result_key") != candidate.result_key:
            raise OverlayError(
                f"artifact/result key mismatch: {path} has {header.get('result_key')!r}, "
                f"expected {candidate.result_key!r}"
            )
        relative = path.relative_to(candidate.root)
        if relative in out:
            raise OverlayError(f"duplicate artifact path in cell: {relative}")
        out[relative] = path
    return out


def _load_spec(path: Path, *, provider: str) -> list[Mapping[str, object]]:
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OverlayError(f"cannot read overlay spec {path}: {exc}") from exc
    if not isinstance(value, Mapping) or value.get("format") != SPEC_FORMAT:
        raise OverlayError(f"overlay spec must have format {SPEC_FORMAT!r}")
    cells = value.get("cells")
    if not isinstance(cells, list) or any(not isinstance(cell, Mapping) for cell in cells):
        raise OverlayError("overlay spec has malformed cells")
    selected = [cell for cell in cells if cell.get("provider") == provider]
    foreign = [cell.get("provider") for cell in cells if cell.get("provider") != provider]
    if foreign:
        raise OverlayError(f"overlay spec mixes providers for {provider}: {sorted(map(str, foreign))}")
    return selected


def _overlays(spec_path: Path, *, provider: str, owned: set[tuple[str, str]]) -> dict[tuple[str, str], Overlay]:
    entries = _load_spec(spec_path, provider=provider)
    overlays: dict[tuple[str, str], Overlay] = {}
    for entry in entries:
        mode, eval_id, arm, root_value = (entry.get(name) for name in ("mode", "eval_id", "arm", "root"))
        if mode not in MODES or not all(isinstance(value, str) and value for value in (eval_id, arm, root_value)):
            raise OverlayError(f"malformed overlay entry: {entry}")
        key = (str(eval_id), str(arm))
        if key not in owned:
            raise OverlayError(f"overlay is not owned by provider {provider}: {key[0]} {key[1]}")
        if key in overlays:
            raise OverlayError(f"duplicate overlay entry for {key[0]} {key[1]}")
        root = _validate_root(Path(str(root_value)), label=f"overlay root for {key[0]} {key[1]}")
        found = _discover(root, {key}, label="overlay")
        candidate = found.get(key)
        if candidate is None:
            raise OverlayError(f"overlay root lacks requested cell {key[0]} {key[1]}: {root}")
        expected_key = entry.get("result_key")
        if expected_key is not None and candidate.result_key != expected_key:
            raise OverlayError(
                f"overlay result key disagrees with spec for {key[0]} {key[1]}: "
                f"{candidate.result_key!r} != {expected_key!r}"
            )
        overlays[key] = Overlay(str(mode), candidate)
    return overlays


def _is_append_only(base: Path, overlay: Path) -> bool:
    base_data, overlay_data = base.read_bytes(), overlay.read_bytes()
    return overlay_data.startswith(base_data)


def _select_artifacts(base: Candidate, overlay: Overlay | None) -> tuple[str, dict[Path, Path]]:
    base_files = _companions(base)
    if overlay is None:
        return "preserved", base_files
    candidate = overlay.candidate
    if candidate.result_key != base.result_key:
        raise OverlayError(
            f"canonical result key changed for {base.eval_id} {base.arm}: "
            f"{base.result_key!r} != {candidate.result_key!r}"
        )
    overlay_files = _companions(candidate)
    base_relative = base.base.relative_to(base.root)
    overlay_relative = candidate.base.relative_to(candidate.root)
    if overlay_relative != base_relative:
        raise OverlayError(
            f"canonical result path changed for {base.eval_id} {base.arm}: {base_relative} != {overlay_relative}"
        )
    if overlay.mode == "exact":
        return "exact", overlay_files

    selected = dict(base_files)
    if candidate.base.read_bytes() != base.base.read_bytes():
        raise OverlayError(f"shard overlay changed preserved base RowLog: {candidate.base}")
    for relative, source in overlay_files.items():
        if relative == base_relative:
            continue
        previous = base_files.get(relative)
        is_score = any(part.endswith(".scores") for part in relative.parts)
        if previous is None:
            if is_score:
                raise OverlayError(f"shard overlay introduced a non-canonical score artifact: {relative}")
            selected[relative] = source
        elif previous.read_bytes() == source.read_bytes():
            continue
        elif is_score and _is_append_only(previous, source):
            selected[relative] = source
        else:
            raise OverlayError(f"shard overlay conflicts with preserved artifact: {relative}")
    return "shard", selected


def materialize(*, provider: str, base_root: Path, overlay_spec: Path, destination: Path) -> dict[str, Any]:
    """Create a new provider root with explicit, validated overlays."""
    if destination.exists() or destination.is_symlink():
        raise OverlayError(f"destination already exists: {destination}")
    owned_order = [(cell.eval_id, cell.arm) for cell in requested_cells() if cell.provider == provider]
    if not owned_order:
        raise OverlayError(f"unknown campaign provider: {provider}")
    owned = set(owned_order)
    base_root = _validate_root(base_root, label=f"preserved {provider} root")
    found = _discover(base_root, owned, label="preserved")
    missing = [key for key in owned_order if key not in found]
    if missing:
        raise OverlayError("preserved provider root is missing cells: " + ", ".join(f"{e} {a}" for e, a in missing))
    overlays = _overlays(overlay_spec, provider=provider, owned=owned)

    staging = destination.parent / f".{destination.name}.overlaying-{os.getpid()}"
    if staging.exists() or staging.is_symlink():
        raise OverlayError(f"staging path already exists: {staging}")
    selected_paths: dict[Path, Path] = {}
    inventory: list[dict[str, Any]] = []
    try:
        staging.mkdir(parents=True)
        for eval_id, arm in owned_order:
            mode, artifacts = _select_artifacts(found[(eval_id, arm)], overlays.get((eval_id, arm)))
            recorded = []
            for relative, source in sorted(artifacts.items()):
                previous = selected_paths.get(relative)
                if previous is not None:
                    raise OverlayError(f"conflicting selected artifact path {relative}: {previous} and {source}")
                target = staging / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                size, digest = source.stat().st_size, _sha256(source)
                if target.stat().st_size != size or _sha256(target) != digest:
                    raise OverlayError(f"copy verification failed: {source}")
                selected_paths[relative] = source
                recorded.append({"path": relative.as_posix(), "bytes": size, "sha256": digest})
            inventory.append({
                "provider": provider, "eval_id": eval_id, "arm": arm,
                "result_key": found[(eval_id, arm)].result_key, "mode": mode, "artifacts": recorded,
            })
        manifest = {"format": FORMAT, "provider": provider, "cells": inventory}
        (staging / "provider-overlay-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging.rename(destination)
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", required=True, choices=("lambda", "runpod_aux", "runpod"))
    parser.add_argument("--base-root", type=Path, required=True)
    parser.add_argument("--overlay-spec", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = materialize(
        provider=args.provider, base_root=args.base_root,
        overlay_spec=args.overlay_spec, destination=args.destination,
    )
    print(json.dumps({"destination": str(args.destination), "cells": len(manifest["cells"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
