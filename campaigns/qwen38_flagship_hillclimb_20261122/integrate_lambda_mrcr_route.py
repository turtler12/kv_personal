#!/usr/bin/env python3
"""Integrate completed Lambda MRCR retries into a checksum-pinned local route.

The tool is deliberately local-only and fail-closed. It accepts the exact pinned
200-item schema-v2 population, one canonical mapped provider family, and the exact
16-RID Lambda retry manifest. It rejects ambiguous rows, scores the final 200 rows
with the repository's pinned ``mrcr@v1`` grade function, requires a strict win over
the frozen competitor target, and creates a new immutable route bundle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import stat
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvt.evals.base import ResultRow
from kvt.pipeline.base import StepKey
from kvt.pipeline.dag import load_context, nodes
from kvt.pipeline.steps import ScoreBody
from kvt.scoring import mrcr
from kvt.scoring.common import text_sha

FORMAT = "qwen38-lambda-mrcr-route-integration-v1"
ROUTE_FORMAT = "qwen38-mrcr-route-input-v1"
EVAL_ID = "parity_mrcr200@off"
SCORER = "mrcr@v1"
POPULATION = 200
DATASET_REPO = "openai/mrcr"
DATASET_REVISION = "f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d"
PROMPT_CONTRACT = "mrcr-v2-real-chat-history-final-ask-native"
AGGREGATION_CONTRACT = "arithmetic-mean-of-locked-item-scores"
DEFAULT_MANIFEST = Path(__file__).with_name("lambda_mrcr_mapped_retries_20261124.json")
DEFAULT_TARGETS = Path(__file__).with_name("qwen38_competitor_targets_frozen_20261122.json")
FORBIDDEN_NAMES = {"ssh", "scp", "rsync", "curl", "wget"}


class IntegrationError(ValueError):
    """An input failed the immutable MRCR route contract."""


def _canonical(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _identity(item: os.stat_result) -> tuple[int, int, int, int, int]:
    return (item.st_dev, item.st_ino, item.st_mode, item.st_size, item.st_mtime_ns)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
        with os.fdopen(fd, "rb") as handle:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise IntegrationError(f"input is not a regular file: {path}")
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
            after = os.fstat(handle.fileno())
    except OSError as exc:
        raise IntegrationError(f"cannot checksum {path}: {exc}") from exc
    if _identity(before) != _identity(after):
        raise IntegrationError(f"input changed while checksumming: {path}")
    return digest.hexdigest()


def _load_object(path: Path, label: str) -> Mapping[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise IntegrationError(f"{label} must be a regular non-symlink file: {path}")
    try:
        value = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IntegrationError(f"cannot read {label} {path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise IntegrationError(f"{label} must be a JSON object")
    return value


def _read_rowlog(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if path.is_symlink() or not path.is_file():
        raise IntegrationError(f"RowLog must be a regular non-symlink file: {path}")
    data = path.read_bytes()
    if not data or not data.endswith(b"\n"):
        raise IntegrationError(f"empty or torn RowLog: {path}")
    values: list[Any] = []
    for number, line in enumerate(data.splitlines(), 1):
        try:
            values.append(json.loads(line))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise IntegrationError(f"malformed JSON at {path}:{number}: {exc}") from exc
    first = values[0]
    if not isinstance(first, Mapping) or set(first) != {"header"} or not isinstance(first["header"], Mapping):
        raise IntegrationError(f"invalid RowLog header: {path}")
    rows: list[dict[str, Any]] = []
    for number, value in enumerate(values[1:], 2):
        if not isinstance(value, Mapping):
            raise IntegrationError(f"invalid RowLog row at {path}:{number}")
        try:
            row = ResultRow.from_json(value)
        except (KeyError, TypeError, ValueError) as exc:
            raise IntegrationError(f"invalid result row at {path}:{number}: {exc}") from exc
        if value.get("rid") != row.rid:
            raise IntegrationError(f"RID does not match id/pass at {path}:{number}")
        rows.append(dict(value))
    return dict(first["header"]), rows


def _population_contract(entry: Mapping[str, Any], ids: tuple[str, ...]) -> Mapping[str, Any]:
    items = entry["items"]
    prompt_hashes = tuple(row.get("prompt_sha256") if isinstance(row, Mapping) else None for row in items)
    if any(not isinstance(value, str) or len(value) != 64 for value in prompt_hashes):
        raise IntegrationError("item lock MRCR prompts are not checksum-pinned")
    return {
        "item_population_sha256": _sha256_bytes(("\n".join(ids) + "\n").encode()),
        "prompt_population_sha256": _sha256_bytes(("\n".join(prompt_hashes) + "\n").encode()),
        "dataset": {"repo": DATASET_REPO, "revision": DATASET_REVISION},
        "prompt_contract": PROMPT_CONTRACT,
        "scorer": SCORER,
        "aggregation": AGGREGATION_CONTRACT,
    }


def _load_population(item_lock: Path) -> tuple[tuple[str, ...], str, Mapping[str, Any]]:
    lock = _load_object(item_lock, "item lock")
    if lock.get("schema_version") != 2:
        raise IntegrationError("MRCR integration requires the exact schema-v2 item lock")
    evals = lock.get("evals")
    entry = evals.get(EVAL_ID) if isinstance(evals, Mapping) else None
    items = entry.get("items") if isinstance(entry, Mapping) else None
    if not isinstance(items, list) or entry.get("n") != POPULATION or len(items) != POPULATION:
        raise IntegrationError("item lock does not contain the exact pinned 200-item MRCR population")
    ids = tuple(row.get("id") if isinstance(row, Mapping) else None for row in items)
    if any(not isinstance(item_id, str) or not item_id for item_id in ids) or len(set(ids)) != POPULATION:
        raise IntegrationError("item lock MRCR IDs are malformed or duplicated")
    return ids, _sha256(item_lock), _population_contract(entry, ids)  # type: ignore[return-value]


def _load_retry_families(manifest_path: Path, item_lock_sha: str) -> tuple[dict[str, tuple[str, ...]], str]:
    manifest = _load_object(manifest_path, "Lambda retry manifest")
    if (manifest.get("format") != "qwen38-lambda-mrcr-mapped-retries-v1"
            or manifest.get("eval_id") != EVAL_ID or manifest.get("total_rids") != 16
            or manifest.get("item_lock_sha256") != item_lock_sha):
        raise IntegrationError("unsupported, non-exact, or population-mismatched Lambda MRCR retry manifest")
    targets = manifest.get("targets")
    if not isinstance(targets, list) or [t.get("cell_index") for t in targets if isinstance(t, Mapping)] != [4, 5, 6]:
        raise IntegrationError("Lambda retry manifest must contain exactly cells 4, 5, and 6")
    rids: list[str] = []
    families: dict[str, tuple[str, ...]] = {}
    for target in targets:
        values = target.get("rids") if isinstance(target, Mapping) else None
        result_key = target.get("result_key") if isinstance(target, Mapping) else None
        if (not isinstance(result_key, str) or not result_key or result_key in families
                or not isinstance(values, list)
                or any(not isinstance(rid, str) or not rid.endswith("|retry") for rid in values)):
            raise IntegrationError("Lambda retry manifest has malformed or duplicate provider families")
        families[result_key] = tuple(values)
        rids.extend(values)
    if len(rids) != 16 or len(set(rids)) != 16:
        raise IntegrationError("Lambda retry manifest must pin exactly 16 unique retry RIDs")
    return families, _sha256(manifest_path)


def _load_target(targets_path: Path, expected_contract: Mapping[str, Any]) -> tuple[float, str]:
    targets = _load_object(targets_path, "frozen targets")
    if targets.get("format") != "qwen38-competitor-targets-v1" or targets.get("strictly_beat") is not True:
        raise IntegrationError("frozen targets do not require strict improvement")
    all_targets = targets.get("targets")
    target = all_targets.get(EVAL_ID) if isinstance(all_targets, Mapping) else None
    try:
        score = float(target["score"]) if isinstance(target, Mapping) and target.get("n") == POPULATION else math.nan
    except (TypeError, ValueError):
        score = math.nan
    if not math.isfinite(score):
        raise IntegrationError("frozen MRCR target is missing, non-finite, or not pinned to 200 items")
    contract = target.get("comparability") if isinstance(target, Mapping) else None
    if not isinstance(contract, Mapping) or contract != expected_contract:
        raise IntegrationError(
            "frozen MRCR target is not comparable: exact item population, prompts, dataset revision, "
            "scorer version, and aggregation pins are required"
        )
    return score, _sha256(targets_path)


def _score_items(pipeline: Path, score_key: str, ids: tuple[str, ...]) -> Mapping[str, Any]:
    try:
        key = StepKey.parse(score_key)
        node = nodes(load_context(pipeline)).steps.get(key)
    except (OSError, RuntimeError, ValueError) as exc:
        raise IntegrationError(f"cannot resolve pinned score body: {exc}") from exc
    body = node.body() if node is not None else None
    if not isinstance(body, ScoreBody) or body.spec.id != EVAL_ID or body.scorer != SCORER:
        raise IntegrationError(f"score key must resolve exactly to {EVAL_ID} with {SCORER}")
    items = body.items_by_id()
    if tuple(item_id for item_id in ids if item_id in items) != ids:
        raise IntegrationError("pipeline items do not contain the exact locked MRCR population")
    return items


def _family(paths: Sequence[Path], ids: tuple[str, ...], retry_rids: tuple[str, ...]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    if not paths:
        raise IntegrationError("at least one canonical provider RowLog is required")
    header: dict[str, Any] | None = None
    by_rid: dict[str, dict[str, Any]] = {}
    origins: dict[str, Path] = {}
    for path in paths:
        current, rows = _read_rowlog(path)
        identity = {key: current.get(key) for key in ("format", "result_key", "eval_id", "arm_label")}
        if header is None:
            header = current
            if identity["eval_id"] != EVAL_ID or identity["format"] != "kvt-results-v1":
                raise IntegrationError("provider family is not the canonical MRCR result format")
            if not isinstance(identity["result_key"], str) or not identity["result_key"]:
                raise IntegrationError("provider family has no canonical result_key")
            arm_label = identity["arm_label"]
            if not isinstance(arm_label, str) or not arm_label.startswith("map:"):
                raise IntegrationError("provider family must be a mapped MRCR arm")
        else:
            expected = {key: header.get(key) for key in identity}
            if identity != expected:
                raise IntegrationError(f"provider family identity conflict: {path}")
        for row in rows:
            rid = row["rid"]
            if rid in by_rid:
                kind = "conflicting" if _canonical(by_rid[rid]) != _canonical(row) else "duplicate"
                raise IntegrationError(f"{kind} RID {rid} in {origins[rid]} and {path}")
            by_rid[rid] = row
            origins[rid] = path
    assert header is not None
    locked = set(ids)
    first_counts = Counter(row["id"] for row in by_rid.values() if row["pass"] == "first")
    retries = {rid for rid, row in by_rid.items() if row["pass"] == "retry"}
    unknown = sorted({row["id"] for row in by_rid.values()} - locked)
    missing = [item_id for item_id in ids if first_counts[item_id] != 1]
    extra_passes = sorted(rid for rid, row in by_rid.items() if row["pass"] not in {"first", "retry"})
    if unknown or missing or extra_passes or retries != set(retry_rids):
        raise IntegrationError(
            f"provider family is not exact: missing={missing[:3]}, unknown={unknown[:3]}, "
            f"retry_missing={sorted(set(retry_rids)-retries)[:3]}, retry_extra={sorted(retries-set(retry_rids))[:3]}, "
            f"extra_passes={extra_passes[:3]}"
        )
    final: dict[str, dict[str, Any]] = {}
    for item_id in ids:
        row = by_rid.get(f"{item_id}|retry", by_rid[f"{item_id}|first"])
        parsed = ResultRow.from_json(row)
        if parsed.text is None or parsed.finish is None:
            raise IntegrationError(f"final row is incomplete: {parsed.rid}")
        final[item_id] = row
    ordered = [by_rid[f"{item_id}|first"] for item_id in ids]
    ordered.extend(by_rid[rid] for rid in retry_rids)
    return header, ordered, final


def _safe_name(value: str, label: str) -> str:
    path = PurePosixPath(value)
    if path.name != value or value in {"", ".", ".."}:
        raise IntegrationError(f"unsafe {label}: {value!r}")
    return value


def integrate(*, item_lock: Path, manifest_path: Path, targets_path: Path, pipeline: Path,
              score_key: str, family_paths: Sequence[Path], destination: Path) -> dict[str, Any]:
    """Create one immutable result/score/route bundle, or create nothing."""
    if destination.exists() or destination.is_symlink():
        raise IntegrationError(f"destination already exists: {destination}")
    ids, lock_sha, population_contract = _load_population(item_lock)
    retry_families, manifest_sha = _load_retry_families(manifest_path, lock_sha)
    target, targets_sha = _load_target(targets_path, population_contract)
    items = _score_items(pipeline, score_key, ids)
    first_header, _ = _read_rowlog(family_paths[0]) if family_paths else ({}, [])
    result_key = first_header.get("result_key")
    retry_rids = retry_families.get(result_key)
    if retry_rids is None:
        raise IntegrationError(f"provider family result_key is not pinned by the Lambda retry manifest: {result_key!r}")
    header, rows, final = _family(family_paths, ids, retry_rids)
    if mrcr.VERSION != "v1":
        raise IntegrationError(f"pinned MRCR scorer changed: expected v1, got {mrcr.VERSION!r}")

    scores: list[dict[str, Any]] = []
    total = 0.0
    for item_id in ids:
        result = ResultRow.from_json(final[item_id])
        item = items[item_id]
        text = None if result.looped else result.text
        value = 0.0 if text is None else mrcr.grade(text.lstrip(), item.gold, item.meta["prefix"])
        if not math.isfinite(value):
            raise IntegrationError(f"non-finite MRCR score for {item_id}")
        total += value
        scores.append({
            "id": item_id, "pass": result.pass_, "text_sha": text_sha(result.text or ""),
            "score": value, "correct": value == 1.0,
        })
    score = total / POPULATION
    if not score > target:
        raise IntegrationError(f"MRCR score {score:.17g} does not strictly beat frozen target {target:.17g}")

    result_key = _safe_name(str(header["result_key"]), "result_key")
    result_name = f"{result_key}.jsonl"
    score_name = f"{result_key}.mrcr@v1.scores.jsonl"
    result_bytes = _canonical({"header": header}) + b"".join(_canonical(row) for row in rows)
    score_header = {"format": "kvt-scores-v1", "result_key": result_key, "scorer": SCORER}
    score_bytes = _canonical({"header": score_header}) + b"".join(_canonical(row) for row in scores)
    result_sha, score_sha = _sha256_bytes(result_bytes), _sha256_bytes(score_bytes)
    route = {
        "format": ROUTE_FORMAT, "eval_id": EVAL_ID, "physical_eval_id": EVAL_ID,
        "arm": header["arm_label"], "result_key": result_key, "row_count": POPULATION,
        "score": format(score, ".17g"), "target": format(target, ".17g"), "strict_improvement": True,
        "item_population_sha256": population_contract["item_population_sha256"], "item_lock_sha256": lock_sha,
        "result": {"path": result_name, "sha256": result_sha},
        "score_rowlog": {"path": score_name, "sha256": score_sha},
    }
    route_bytes = _canonical(route)
    report = {
        "format": FORMAT, "local_only": True, "network_used": False,
        "eval_id": EVAL_ID, "scorer": SCORER, "scorer_module": "kvt.scoring.mrcr",
        "population": POPULATION, "retry_rows": len(retry_rids), "result_rows": len(rows),
        "score": route["score"], "frozen_target": route["target"],
        "improvement": format(score - target, ".17g"), "strict_improvement": True,
        "pins": {"item_lock_sha256": lock_sha, "target_comparability": population_contract,
                 "retry_manifest_sha256": manifest_sha,
                 "frozen_targets_sha256": targets_sha, "route_input_sha256": _sha256_bytes(route_bytes)},
        "inputs": [{"path": str(path.resolve()), "sha256": _sha256(path)} for path in family_paths],
        "outputs": [{"path": result_name, "sha256": result_sha}, {"path": score_name, "sha256": score_sha},
                    {"path": "route-input.json", "sha256": _sha256_bytes(route_bytes)}],
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.integrating-", dir=destination.parent))
    try:
        (temporary / result_name).write_bytes(result_bytes)
        (temporary / score_name).write_bytes(score_bytes)
        (temporary / "route-input.json").write_bytes(route_bytes)
        (temporary / "integration-report.json").write_bytes(_canonical(report))
        for path in temporary.iterdir():
            path.chmod(0o444)
        os.rename(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--item-lock", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--score-key", required=True)
    parser.add_argument("--family", type=Path, action="append", required=True,
                        help="canonical base/shard/retry RowLog, repeated in desired provenance order")
    parser.add_argument("--destination", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if any(Path(arg).name in FORBIDDEN_NAMES for arg in sys.argv):
        print("error: remote/network commands are forbidden")
        return 2
    try:
        report = integrate(item_lock=args.item_lock, manifest_path=args.manifest, targets_path=args.targets,
                           pipeline=args.pipeline, score_key=args.score_key, family_paths=args.family,
                           destination=args.destination)
    except (IntegrationError, OSError, RuntimeError) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
