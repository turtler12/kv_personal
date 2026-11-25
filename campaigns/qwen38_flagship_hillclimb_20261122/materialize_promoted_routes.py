#!/usr/bin/env python3
"""Locally merge promoted MATH/MRCR routes, materialize 13 arms, and run the strict gate.

Every mutable input is checksum-gated. The tool performs no network access and invokes no
runner or workload. ``--dry-run`` builds the candidate manifest in a temporary local directory,
validates all 13 source routes, and evaluates the resulting scorecard without retaining output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from campaigns.qwen38_flagship_hillclimb_20261122 import (
    competitor_gap_gate,
    materialize_benchmark_routes,
)
from campaigns.qwen38_flagship_hillclimb_20261122 import (
    math500_thinking_route_integration as math_integration,
)

MATH_FORMAT = "qwen38-math500-thinking-full-route-input-v1"
MRCR_FORMAT = "qwen38-mrcr-route-input-v1"
MATH_EVAL = "parity_math500@off"
MRCR_EVAL = "parity_mrcr200@off"
FORBIDDEN_EXECUTABLES = {"ssh", "scp", "rsync", "curl", "wget"}


class RunbookError(ValueError):
    """A checksum, route input, or requested output failed closed."""


def sha256_file(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise RunbookError(f"input must be a regular non-symlink file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_file(path: Path, expected: str, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise RunbookError(f"{label} checksum must be a lowercase SHA-256")
    actual = sha256_file(resolved)
    if actual != expected:
        raise RunbookError(f"{label} checksum mismatch: expected {expected}, got {actual}")
    return resolved


def route_file(route_path: Path, pin: Mapping[str, Any], label: str) -> Path:
    raw = Path(str(pin.get("path")))
    candidate = raw if raw.is_absolute() else route_path.parent / raw
    return checked_file(candidate, str(pin.get("sha256")), label)


def load_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RunbookError(f"cannot read {label} {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RunbookError(f"{label} must be a JSON object")
    return value


def rowlog_identity(path: Path) -> tuple[dict[str, Any], int, str, str]:
    header: dict[str, Any] | None = None
    ids: list[str] = []
    schema: tuple[str, ...] | None = None
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            value = json.loads(line)
            if number == 1:
                if not isinstance(value, Mapping) or set(value) != {"header"} or not isinstance(value["header"], Mapping):
                    raise RunbookError(f"invalid RowLog header: {path}")
                header = dict(value["header"])
                continue
            if not isinstance(value, Mapping) or not isinstance(value.get("id"), str) or not value["id"]:
                raise RunbookError(f"invalid item row at {path}:{number}")
            current = tuple(value.keys())
            if schema is None:
                schema = current
            elif current != schema:
                raise RunbookError(f"item schema drift at {path}:{number}")
            ids.append(value["id"])
    if header is None or schema is None or not ids:
        raise RunbookError(f"RowLog has no item rows: {path}")
    population = hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
    schema_sha = hashlib.sha256(("\n".join(schema) + "\n").encode()).hexdigest()
    return header, len(ids), population, schema_sha


def math_score_identity(path: Path, result_key: str) -> tuple[int, list[str]]:
    header: Mapping[str, Any] | None = None
    ids: list[str] = []
    correct = 0
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            value = json.loads(line)
            if number == 1:
                if not isinstance(value, Mapping) or set(value) != {"header"} or not isinstance(value["header"], Mapping):
                    raise RunbookError(f"invalid MATH score header: {path}")
                header = value["header"]
                continue
            if not isinstance(value, Mapping) or not isinstance(value.get("id"), str):
                raise RunbookError(f"invalid MATH score row at {path}:{number}")
            if value.get("score") not in (0, 0.0, 1, 1.0) or value.get("correct") is not (value.get("score") == 1):
                raise RunbookError(f"non-binary MATH score row at {path}:{number}")
            ids.append(value["id"])
            correct += int(value["score"])
    if header is None or header.get("format") != "kvt-scores-v1" or header.get("scorer") != "math500@v1":
        raise RunbookError("MATH score RowLog has the wrong scorer schema")
    if header.get("result_key") != result_key or len(ids) != 500:
        raise RunbookError("MATH score identity/population mismatch")
    return correct, ids


def decimal_ratio(value: str) -> str:
    try:
        numerator, denominator = value.split("/", 1)
        result = Decimal(numerator) / Decimal(denominator)
    except Exception as exc:
        raise RunbookError(f"invalid exact score ratio: {value!r}") from exc
    return format(result, "f")


def relative_pair(result: Path, score: Path) -> tuple[Path, str, str]:
    common = Path(os.path.commonpath((result, score)))
    if common == result or common == score:
        common = common.parent
    if not common.is_dir() or common.is_symlink():
        raise RunbookError("route artifact common root must be an existing non-symlink directory")
    return common, result.relative_to(common).as_posix(), score.relative_to(common).as_posix()


def math_route(path: Path, expected_sha: str) -> dict[str, Any]:
    route_path = checked_file(path, expected_sha, "MATH route input")
    value = load_object(route_path, "MATH route input")
    if (value.get("format") != MATH_FORMAT or value.get("candidate") != "thinking"
            or value.get("population_n") != 500 or value.get("strictly_exceeds_target") is not True):
        raise RunbookError("MATH route input is not a promoted complete thinking route")
    evidence = value.get("evidence")
    if not isinstance(evidence, Mapping):
        raise RunbookError("MATH route input lacks evidence")
    result_pin, score_pin = evidence.get("result"), evidence.get("score")
    lock_pin = evidence.get("full_item_lock")
    if (not isinstance(result_pin, Mapping) or not isinstance(score_pin, Mapping)
            or not isinstance(lock_pin, Mapping)):
        raise RunbookError("MATH route input lacks result/score/full-lock pins")
    result = route_file(route_path, result_pin, "MATH result")
    score = route_file(route_path, score_pin, "MATH score")
    full_lock = route_file(route_path, lock_pin, "MATH full item lock")
    try:
        exact_header, selected_rows, resolved_lock, ordered_ids, physical_rows = (
            math_integration.validate_result(result, {
                "result_key": value.get("result_key"),
                "full_lock_path": str(full_lock),
                "full_lock_sha256": sha256_file(full_lock),
            }))
        correct = math_integration.validate_scores(score, str(value.get("result_key")), selected_rows)
    except math_integration.IntegrationError as exc:
        raise RunbookError(f"MATH route exact evidence is invalid: {exc}") from exc
    if resolved_lock != full_lock:
        raise RunbookError("MATH route full-lock path changed during validation")
    header, count, population, schema = rowlog_identity(result)
    if (header != exact_header or count != physical_rows
            or value.get("physical_result_rows") != physical_rows
            or value.get("ordered_ids_sha256") != math_integration.stable_sha(ordered_ids)):
        raise RunbookError("MATH result identity/population mismatch")
    expected_correct, denominator = str(value.get("strict_score")).split("/", 1)
    if denominator != "500" or correct != int(expected_correct):
        raise RunbookError("MATH route score or ordered population does not match pinned RowLogs")
    root, result_rel, score_rel = relative_pair(result, score)
    arm = header.get("arm_label")
    physical = header.get("eval_id")
    if not isinstance(arm, str) or not arm or not isinstance(physical, str) or not physical:
        raise RunbookError("MATH result header lacks arm_label/eval_id")
    return {
        "eval_id": MATH_EVAL, "source_kind": "explicit_substitution", "arm": arm,
        "root": str(root), "path": result_rel, "sha256": sha256_file(result),
        "score": decimal_ratio(str(value.get("strict_score"))), "total": 500,
        "physical_eval_id": physical, "result_key": value["result_key"],
        "score_rowlog": score_rel,
        "artifacts": [{"path": result_rel, "sha256": sha256_file(result)},
                      {"path": score_rel, "sha256": sha256_file(score)}],
        "row_count": count, "item_population_sha256": population, "item_schema_sha256": schema,
    }


def mrcr_route(path: Path, expected_sha: str) -> dict[str, Any]:
    route_path = checked_file(path, expected_sha, "MRCR route input")
    value = load_object(route_path, "MRCR route input")
    if (value.get("format") != MRCR_FORMAT or value.get("eval_id") != MRCR_EVAL
            or value.get("row_count") != 200 or value.get("strict_improvement") is not True):
        raise RunbookError("MRCR route input is not a promoted complete route")
    result_pin, score_pin = value.get("result"), value.get("score_rowlog")
    if not isinstance(result_pin, Mapping) or not isinstance(score_pin, Mapping):
        raise RunbookError("MRCR route input lacks result/score pins")
    root = route_path.parent.resolve()
    result = checked_file(root / str(result_pin.get("path")), str(result_pin.get("sha256")), "MRCR result")
    score = checked_file(root / str(score_pin.get("path")), str(score_pin.get("sha256")), "MRCR score")
    header, count, population, schema = rowlog_identity(result)
    if (count != 200 or population != value.get("item_population_sha256")
            or header.get("result_key") != value.get("result_key")
            or header.get("arm_label") != value.get("arm")
            or header.get("eval_id") != value.get("physical_eval_id")):
        raise RunbookError("MRCR result identity/population mismatch")
    result_rel = result.relative_to(root).as_posix()
    score_rel = score.relative_to(root).as_posix()
    return {
        "eval_id": MRCR_EVAL, "source_kind": "explicit_substitution", "arm": value["arm"],
        "root": str(root), "path": result_rel, "sha256": sha256_file(result),
        "score": str(value["score"]), "total": 200,
        "physical_eval_id": value["physical_eval_id"], "result_key": value["result_key"],
        "score_rowlog": score_rel,
        "artifacts": [{"path": result_rel, "sha256": sha256_file(result)},
                      {"path": score_rel, "sha256": sha256_file(score)}],
        "row_count": count, "item_population_sha256": population, "item_schema_sha256": schema,
    }


def merged_manifest(base: dict[str, Any], replacements: Sequence[dict[str, Any]]) -> dict[str, Any]:
    routes = base.get("routes")
    if not isinstance(routes, list) or len(routes) != 13:
        raise RunbookError("base manifest must contain exactly 13 routes")
    by_id = {route.get("eval_id"): dict(route) for route in routes if isinstance(route, Mapping)}
    if len(by_id) != 13:
        raise RunbookError("base manifest route IDs must be unique")
    for replacement in replacements:
        if replacement["eval_id"] not in by_id:
            raise RunbookError(f"replacement route absent from base manifest: {replacement['eval_id']}")
        by_id[replacement["eval_id"]] = replacement
    return {**base, "routes": [by_id[route["eval_id"]] for route in routes]}


def canonical(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def execute(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    base_path = checked_file(args.base_manifest, args.base_manifest_sha256, "base manifest")
    base = load_object(base_path, "base manifest")
    candidate = merged_manifest(base, [math_route(args.math_route, args.math_route_sha256),
                                      mrcr_route(args.mrcr_route, args.mrcr_route_sha256)])
    envelope = candidate.get("envelope")
    if not isinstance(envelope, Mapping) or set(envelope) != {"path", "sha256"}:
        raise RunbookError("base manifest envelope pin is malformed")
    envelope_source = checked_file(base_path.parent / str(envelope["path"]), str(envelope["sha256"]),
                                   "base envelope")
    candidate_bytes = canonical(candidate)

    if args.dry_run:
        temporary_root = Path(tempfile.mkdtemp(prefix="qwen38-promoted-routes-dry-run-"))
        retain = False
    else:
        temporary_root = args.output_dir.expanduser().resolve()
        if temporary_root.exists() or temporary_root.is_symlink():
            raise RunbookError(f"output directory already exists: {temporary_root}")
        temporary_root.mkdir(parents=True)
        retain = True
    try:
        manifest_path = temporary_root / "BENCHMARK_ROUTING_MANIFEST_PROMOTED.json"
        manifest_path.write_bytes(candidate_bytes)
        envelope_target = temporary_root / str(envelope["path"])
        envelope_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(envelope_source, envelope_target, follow_symlinks=False)
        if sha256_file(envelope_target) != envelope["sha256"]:
            raise RunbookError("post-copy base envelope checksum mismatch")
        materialized = temporary_root / "materialized-routes"
        materialize_benchmark_routes.validate_manifest(manifest_path)
        scorecard, provenance = materialize_benchmark_routes.materialize(manifest_path, materialized)
        gaps = competitor_gap_gate.compare(scorecard, provenance_path=provenance)
        result = {
            "mode": "dry-run" if args.dry_run else "materialized",
            "base_manifest": {"path": str(base_path), "sha256": sha256_file(base_path)},
            "math_route_input": {"path": str(args.math_route.expanduser().resolve()), "sha256": args.math_route_sha256},
            "mrcr_route_input": {"path": str(args.mrcr_route.expanduser().resolve()), "sha256": args.mrcr_route_sha256},
            "candidate_manifest": {"path": str(manifest_path) if retain else None,
                                   "sha256": hashlib.sha256(candidate_bytes).hexdigest()},
            "scorecard": {"path": str(scorecard) if retain else None, "sha256": sha256_file(scorecard)},
            "provenance": {"path": str(provenance) if retain else None, "sha256": sha256_file(provenance)},
            "strict_gap_gate": competitor_gap_gate.report(gaps),
        }
        if retain:
            report_path = temporary_root / "scratch-run-report.json"
            report_path.write_bytes(canonical(result))
            result["report"] = {"path": str(report_path), "sha256": sha256_file(report_path)}
        return (0 if all(gap.passed for gap in gaps) else 1), result
    finally:
        if not retain:
            shutil.rmtree(temporary_root, ignore_errors=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--base-manifest-sha256", required=True)
    parser.add_argument("--math-route", type=Path, required=True)
    parser.add_argument("--math-route-sha256", required=True)
    parser.add_argument("--mrcr-route", type=Path, required=True)
    parser.add_argument("--mrcr-route-sha256", required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run == (args.output_dir is not None):
        parser.error("choose exactly one of --dry-run or --output-dir")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if any(Path(value).name in FORBIDDEN_EXECUTABLES for value in os.environ.get("SHELL", "").split()):
        raise SystemExit("refusing suspicious remote-command shell configuration")
    try:
        status, result = execute(args)
    except (RunbookError, materialize_benchmark_routes.RoutingError,
            competitor_gap_gate.GateError, OSError, ValueError) as exc:
        print(f"promoted-route runbook error: {exc}")
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
