"""Curate complete result artifacts from disjoint provider roots.

The curator never modifies a provider root.  For each requested ``(eval, arm)`` it
requires exactly one complete candidate across all roots, then copies that
candidate's result RowLog files and score directory into a new curated root.
"""

from __future__ import annotations

import os
import re
import shutil
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from kvt.store.rowlog import RowLogError, read_rowlog

__all__ = ["CurateError", "CuratedArtifact", "ResultRequest", "curate_results"]

_SHARD = re.compile(r"^(?P<key>.+)\.shard(?P<index>\d+)\.jsonl$")


class CurateError(RuntimeError):
    """A requested result is absent, ambiguous, incomplete, or torn."""


@dataclass(frozen=True)
class ResultRequest:
    """One exact eval/arm cell.

    ``scores`` contains required score file stems, for example ``("letter@v1",)``.
    An empty tuple accepts and copies every score file present.  ``result_key``
    optionally pins the candidate key when a cell intentionally contains history.
    """

    eval_id: str
    arm_segment: str
    scores: tuple[str, ...] = ()
    result_key: str | None = None


@dataclass(frozen=True)
class CuratedArtifact:
    request: ResultRequest
    source_root: Path
    result_key: str
    files: tuple[Path, ...]


@dataclass(frozen=True)
class _Candidate:
    request: ResultRequest
    root: Path
    key: str
    files: tuple[Path, ...]


def _strict_rowlog(path: Path) -> dict[str, object]:
    """Read a RowLog but reject the torn-last-line tolerance used at runtime."""
    try:
        data = path.read_bytes()
    except OSError as e:
        raise CurateError(f"{path}: cannot read ({e})") from e
    if not data or not data.endswith(b"\n"):
        raise CurateError(f"{path}: empty or torn (missing trailing newline)")
    try:
        header, _ = read_rowlog(path)
    except (OSError, RowLogError) as e:
        raise CurateError(str(e)) from e
    if not header:
        raise CurateError(f"{path}: missing RowLog header")
    return header


def _cell_dir(root: Path, request: ResultRequest) -> Path:
    # Path validation also prevents requests from escaping a provider root.
    parts = ("results", request.eval_id, *request.arm_segment.split("/"))
    if any(not p or p in (".", "..") or "/" in p or "\\" in p for p in parts):
        raise CurateError(f"invalid result request path: {request.eval_id!r}, {request.arm_segment!r}")
    return root.joinpath(*parts)


def _groups(cell: Path) -> dict[str, tuple[Path | None, dict[int, Path]]]:
    grouped: dict[str, tuple[Path | None, dict[int, Path]]] = {}
    if not cell.is_dir():
        return grouped
    for path in sorted(cell.iterdir(), key=lambda p: p.name):
        if not path.is_file() or path.suffix != ".jsonl":
            continue
        match = _SHARD.fullmatch(path.name)
        key = match.group("key") if match else path.name.removesuffix(".jsonl")
        base, shards = grouped.setdefault(key, (None, {}))
        if match:
            shards[int(match.group("index"))] = path
        else:
            base = path
        grouped[key] = base, shards
    return grouped


def _candidate(root: Path, request: ResultRequest, key: str, base: Path | None, shards: dict[int, Path]) -> _Candidate:
    if base is not None and shards:
        raise CurateError(f"{base.parent}/{key}: both base and shard files exist")
    result_files = (base,) if base is not None else tuple(shards[i] for i in sorted(shards))
    if not result_files:
        raise CurateError(f"{root}: empty result candidate for {request.eval_id}/{request.arm_segment}/{key}")

    headers = [_strict_rowlog(path) for path in result_files]
    for path, header in zip(result_files, headers, strict=True):
        if header.get("result_key") != key:
            raise CurateError(f"{path}: result_key {header.get('result_key')!r} != filename key {key!r}")
        if header.get("eval_id") != request.eval_id:
            raise CurateError(f"{path}: eval_id {header.get('eval_id')!r} != {request.eval_id!r}")

    counts = {h.get("n_shards", 1) for h in headers}
    if len(counts) != 1 or isinstance(next(iter(counts)), bool) or not isinstance(next(iter(counts)), int):
        raise CurateError(f"{result_files[0].parent}/{key}: inconsistent or invalid n_shards headers")
    count = int(next(iter(counts)))
    if count < 1:
        raise CurateError(f"{result_files[0].parent}/{key}: n_shards must be >= 1")
    if base is not None:
        if count != 1 or headers[0].get("shard") not in (None, 0):
            raise CurateError(f"{base}: unsharded result has shard={headers[0].get('shard')!r}, n_shards={count!r}")
    else:
        wanted = set(range(count))
        if set(shards) != wanted:
            raise CurateError(f"{result_files[0].parent}/{key}: shards {sorted(shards)} != expected {sorted(wanted)}")
        for index, path, header in zip(sorted(shards), result_files, headers, strict=True):
            if header.get("shard") != index:
                raise CurateError(f"{path}: shard header {header.get('shard')!r} != filename index {index}")

    score_dir = result_files[0].parent / f"{key}.scores"
    score_files = tuple(sorted(score_dir.glob("*.jsonl"), key=lambda p: p.name)) if score_dir.is_dir() else ()
    by_stem = {p.stem: p for p in score_files}
    missing = sorted(set(request.scores) - by_stem.keys())
    if missing:
        raise CurateError(f"{score_dir}: missing required score files {missing}")
    for path in score_files:
        header = _strict_rowlog(path)
        if header.get("result_key") != key:
            raise CurateError(f"{path}: score result_key {header.get('result_key')!r} != {key!r}")
        if path.stem != header.get("scorer"):
            raise CurateError(f"{path}: scorer header {header.get('scorer')!r} != filename {path.stem!r}")
    return _Candidate(request=request, root=root, key=key, files=tuple(result_files) + score_files)


def _candidates(roots: Sequence[Path], request: ResultRequest) -> tuple[list[_Candidate], list[str]]:
    good: list[_Candidate] = []
    bad: list[str] = []
    for root in roots:
        cell = _cell_dir(root, request)
        for key, (base, shards) in sorted(_groups(cell).items()):
            if request.result_key is not None and key != request.result_key:
                continue
            try:
                good.append(_candidate(root, request, key, base, shards))
            except CurateError as e:
                bad.append(str(e))
    return good, bad


def curate_results(
    source_roots: Iterable[Path], requests: Iterable[ResultRequest], curated_root: Path
) -> tuple[CuratedArtifact, ...]:
    """Copy exactly one complete artifact per request into a newly-created root.

    Selection and output order are deterministic.  Validation of every request
    finishes before any destination file is created.  On copy failure the staging
    tree is removed, so a partial curated root is never published.
    """
    roots = tuple(sorted((Path(p).resolve() for p in source_roots), key=os.fspath))
    wanted = tuple(sorted(requests, key=lambda r: (r.eval_id, r.arm_segment, r.scores, r.result_key or "")))
    if not roots or not wanted:
        raise CurateError("source_roots and requests must both be non-empty")
    if len(set(wanted)) != len(wanted):
        raise CurateError("duplicate result request")

    selected: list[_Candidate] = []
    for request in wanted:
        good, bad = _candidates(roots, request)
        label = f"{request.eval_id}/{request.arm_segment}"
        if not good:
            detail = f"; rejected: {' | '.join(bad)}" if bad else ""
            raise CurateError(f"{label}: no complete result artifact{detail}")
        if len(good) != 1:
            found = ", ".join(f"{c.root}:{c.key}" for c in good)
            raise CurateError(f"{label}: ambiguous complete result artifacts: {found}")
        selected.append(good[0])

    destination = Path(curated_root)
    if destination.exists():
        raise CurateError(f"curated root already exists: {destination}")
    stage = destination.with_name(f".{destination.name}.tmp-{uuid.uuid4().hex}")
    artifacts: list[CuratedArtifact] = []
    try:
        for candidate in selected:
            copied: list[Path] = []
            for source in candidate.files:
                relative = source.relative_to(candidate.root)
                target = stage / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                copied.append(destination / relative)
            artifacts.append(CuratedArtifact(candidate.request, candidate.root, candidate.key, tuple(copied)))
        destination.parent.mkdir(parents=True, exist_ok=True)
        stage.rename(destination)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return tuple(artifacts)
