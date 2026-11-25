#!/usr/bin/env python3
"""Validate a completed thinking-arm MATH-500 promotion and emit a pinned route.

This tool is local-only and fail-closed. It reads checksum-pinned promotion
provenance plus its result and score RowLogs, computes the exact strict score,
and writes new immutable routing artifacts outside the input artifact trees.
It never invokes a runner, scorer, network client, or remote workload.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SCORE_PROVENANCE_FORMAT = "qwen38-math500-full-score-provenance-v1"
RESULT_PROVENANCE_FORMAT = "qwen38-math500-full-promotion-v1"
ROUTE_FORMAT = "qwen38-math500-thinking-full-route-input-v1"
REPORT_FORMAT = "qwen38-math500-thinking-full-route-report-v1"
SCORER = "math500@v1"
POPULATION = 500
FROZEN_TARGET = 0.965


class IntegrationError(RuntimeError):
    """Input evidence or requested output is unsafe or inconsistent."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_sha(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def load_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise IntegrationError(f"{label} must be a regular non-symlink file: {path}")
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise IntegrationError(f"cannot read {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise IntegrationError(f"{label} must be a JSON object")
    return value


def pinned_path(raw: object, expected_sha: object, label: str) -> Path:
    if not isinstance(raw, str) or not raw:
        raise IntegrationError(f"{label} path is missing")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise IntegrationError(f"{label} SHA256 is missing or malformed")
    path = Path(raw).expanduser().resolve()
    if not path.is_file() or path.is_symlink():
        raise IntegrationError(f"{label} must be a regular non-symlink file: {path}")
    if sha256_file(path) != expected_sha:
        raise IntegrationError(f"{label} SHA256 mismatch")
    return path


def read_jsonl(
    path: Path,
    label: str,
    *,
    expected_rows: int | None = None,
    minimum_rows: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not path.is_file() or path.is_symlink():
        raise IntegrationError(f"{label} must be a regular non-symlink file: {path}")
    try:
        lines = path.read_text().splitlines()
        values = [json.loads(line) for line in lines if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        raise IntegrationError(f"cannot read {label}: {exc}") from exc
    row_count = len(values) - 1
    if expected_rows is not None and row_count != expected_rows:
        raise IntegrationError(f"{label} must contain exactly one header and {expected_rows} rows")
    if minimum_rows is not None and row_count < minimum_rows:
        raise IntegrationError(f"{label} must contain one header and at least {minimum_rows} rows")
    first = values[0]
    if not isinstance(first, dict) or set(first) != {"header"} or not isinstance(first["header"], dict):
        raise IntegrationError(f"{label} has an invalid RowLog header envelope")
    rows = values[1:]
    if not all(isinstance(row, dict) for row in rows):
        raise IntegrationError(f"{label} contains a non-object row")
    return first["header"], rows


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def locked_ids(provenance: Mapping[str, Any], eval_id: str) -> tuple[Path, list[str]]:
    lock_path = pinned_path(
        provenance.get("full_lock_path"), provenance.get("full_lock_sha256"), "full item lock")
    lock = load_object(lock_path, "full item lock")
    evals = lock.get("evals")
    entry = evals.get(eval_id) if isinstance(evals, Mapping) else None
    items = entry.get("items") if isinstance(entry, Mapping) else None
    if (lock.get("schema_version") != 2 or not isinstance(entry, Mapping)
            or entry.get("n") != POPULATION or not isinstance(items, list) or len(items) != POPULATION):
        raise IntegrationError("full item lock is not the exact schema-v2 500-item population")
    ids = [row.get("id") if isinstance(row, Mapping) else None for row in items]
    if (any(not isinstance(item_id, str) or not item_id for item_id in ids)
            or len(set(ids)) != POPULATION):
        raise IntegrationError("full item lock has malformed or duplicate item IDs")
    return lock_path, ids  # type: ignore[return-value]


def validate_result(
    path: Path,
    provenance: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], Path, list[str], int]:
    header, rows = read_jsonl(path, "result RowLog", minimum_rows=POPULATION)
    if header.get("format") != "kvt-results-v1":
        raise IntegrationError("result RowLog header is not exact kvt-results-v1 schema")
    result_key = provenance.get("result_key")
    if not isinstance(result_key, str) or not result_key or header.get("result_key") != result_key:
        raise IntegrationError("result RowLog result_key does not match result provenance")
    eval_id = header.get("eval_id")
    if not isinstance(eval_id, str) or not eval_id:
        raise IntegrationError("result RowLog header lacks a pinned eval_id")
    lock_path, ordered_ids = locked_ids(provenance, eval_id)
    wanted = set(ordered_ids)
    by_id: dict[str, dict[str, dict[str, Any]]] = {}
    seen_rids: set[str] = set()
    for index, row in enumerate(rows):
        item_id, pass_name, rid = row.get("id"), row.get("pass"), row.get("rid")
        if not isinstance(item_id, str) or item_id not in wanted:
            raise IntegrationError(f"result row {index} has a foreign or malformed item ID")
        if pass_name not in {"first", "retry"} or rid != f"{item_id}|{pass_name}":
            raise IntegrationError(f"result row {index} has an invalid pass/RID identity")
        if rid in seen_rids or pass_name in by_id.setdefault(item_id, {}):
            raise IntegrationError(f"result RowLog has a duplicate effective result RID: {rid}")
        if not isinstance(row.get("text"), str) or not isinstance(row.get("looped"), bool):
            raise IntegrationError(f"result row {index} has malformed completion fields")
        finish = row.get("finish")
        if finish is not None and not isinstance(finish, str):
            raise IntegrationError(f"result row {index} has a malformed finish reason")
        seen_rids.add(rid)
        by_id[item_id][pass_name] = row

    selected: list[dict[str, Any]] = []
    for item_id in ordered_ids:
        passes = by_id.get(item_id, {})
        first = passes.get("first")
        retry = passes.get("retry")
        if first is None:
            raise IntegrationError(f"result RowLog is missing locked first-pass ID: {item_id}")
        out_of_budget = not first["looped"] and first.get("finish") not in ("stop", None)
        if out_of_budget and retry is None:
            raise IntegrationError(f"result RowLog still requires retry for locked ID: {item_id}")
        if not out_of_budget and retry is not None:
            raise IntegrationError(f"result RowLog has an unexpected retry for completed ID: {item_id}")
        final = retry if out_of_budget else first
        if final.get("finish") is None:
            raise IntegrationError(f"result RowLog has a pending final row for locked ID: {item_id}")
        selected.append(final)
    if len(by_id) != POPULATION:
        raise IntegrationError("result RowLog does not cover exactly 500 locked IDs")
    return header, selected, lock_path, ordered_ids, len(rows)


def validate_scores(path: Path, result_key: str, result_rows: Sequence[Mapping[str, Any]]) -> int:
    header, rows = read_jsonl(path, "score RowLog", expected_rows=POPULATION)
    if header.get("format") != "kvt-scores-v1" or header.get("scorer") != SCORER:
        raise IntegrationError("score RowLog header is not exact math500@v1 schema")
    header_lock = header.get("harness_lock")
    if not isinstance(header_lock, str) or not header_lock:
        raise IntegrationError("score RowLog header lacks a pinned harness_lock")
    if header.get("result_key") != result_key:
        raise IntegrationError("score RowLog result_key does not match result provenance")

    required = {"id", "pass", "text_sha", "scorer", "harness_lock", "correct", "score", "detail", "rid"}
    selected = {row["id"]: row for row in result_rows}
    required_rids = {
        f"{item_id}|{row['pass']}|{text_sha(row['text'])}"
        for item_id, row in selected.items()
    }
    seen_rids: set[str] = set()
    correct = 0
    for index, row in enumerate(rows):
        if set(row) != required:
            raise IntegrationError(f"score row {index} does not match exact math500@v1 row schema")
        item_id, pass_name, row_text_sha = row["id"], row["pass"], row["text_sha"]
        rid = row["rid"]
        if not all(isinstance(value, str) and value for value in (item_id, pass_name, row_text_sha, rid)):
            raise IntegrationError(f"score row {index} has malformed identity fields")
        if rid != f"{item_id}|{pass_name}|{row_text_sha}":
            raise IntegrationError(f"score row {index} has an invalid rid")
        result_row = selected.get(item_id)
        if (result_row is None or pass_name != result_row["pass"]
                or row_text_sha != text_sha(result_row["text"])):
            raise IntegrationError(f"score row {index} does not bind the exact effective result row")
        if rid in seen_rids:
            raise IntegrationError(f"score RowLog has a duplicate rid: {rid}")
        if row["scorer"] != SCORER or row["harness_lock"] != header_lock:
            raise IntegrationError(f"score row {index} is not pinned to math500@v1")
        score_value = row["score"]
        if (not isinstance(row["correct"], bool) or isinstance(score_value, bool)
                or not isinstance(score_value, (int, float)) or score_value not in (0, 1)):
            raise IntegrationError(f"score row {index} is not an exact strict binary score")
        if bool(score_value) != row["correct"] or not isinstance(row["detail"], dict):
            raise IntegrationError(f"score row {index} has inconsistent strict score fields")
        seen_rids.add(rid)
        correct += int(row["correct"])
    if seen_rids != required_rids:
        raise IntegrationError("score population does not exactly match the 500 effective result rows")
    return correct


def write_once(path: Path, value: Mapping[str, Any]) -> None:
    encoded = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError as exc:
        if path.is_symlink() or path.read_bytes() != encoded:
            raise IntegrationError(f"refusing to clobber immutable output: {path}") from exc
        return
    with os.fdopen(fd, "wb") as target:
        target.write(encoded)


def copy_once(source: Path, destination: Path) -> None:
    data = source.read_bytes()
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError as exc:
        if destination.is_symlink() or destination.read_bytes() != data:
            raise IntegrationError(f"refusing to clobber immutable evidence copy: {destination}") from exc
        return
    with os.fdopen(fd, "wb") as target:
        target.write(data)


def portable_evidence(output_dir: Path, sources: Mapping[str, Path]) -> dict[str, dict[str, str]]:
    evidence: dict[str, dict[str, str]] = {}
    for label, source in sources.items():
        digest = sha256_file(source)
        suffix = "".join(source.suffixes) or ".bin"
        relative = Path("evidence") / f"{label}-{digest}{suffix}"
        copy_once(source, output_dir / relative)
        evidence[label] = {"path": relative.as_posix(), "sha256": digest}
    return evidence


def _inside(path: Path, parent: Path) -> bool:
    return path == parent or path.is_relative_to(parent)


def integrate(score_provenance_path: Path, expected_sha256: str, output_dir: Path) -> dict[str, Any]:
    provenance_path = score_provenance_path.expanduser().resolve()
    if len(expected_sha256) != 64 or sha256_file(provenance_path) != expected_sha256:
        raise IntegrationError("score provenance SHA256 mismatch")
    score_provenance = load_object(provenance_path, "score provenance")
    if score_provenance.get("format") != SCORE_PROVENANCE_FORMAT:
        raise IntegrationError("unsupported full-promotion score provenance format")
    if score_provenance.get("candidate") != "thinking":
        raise IntegrationError("score provenance is not the final thinking arm")
    if (score_provenance.get("scorer") != SCORER
            or score_provenance.get("population_n") != POPULATION
            or score_provenance.get("physical_score_rows") != POPULATION):
        raise IntegrationError("score provenance is not exact 500-row math500@v1 evidence")

    result_provenance_path = pinned_path(
        score_provenance.get("result_provenance_path"),
        score_provenance.get("result_provenance_sha256"), "result provenance")
    result_provenance = load_object(result_provenance_path, "result provenance")
    if (result_provenance.get("format") != RESULT_PROVENANCE_FORMAT
            or result_provenance.get("candidate") != "thinking"
            or result_provenance.get("population_n") != POPULATION
            or result_provenance.get("complete") is not True):
        raise IntegrationError("result provenance is not a complete 500-row thinking arm")

    result_path = pinned_path(result_provenance.get("result_path"), result_provenance.get("result_sha256"), "result RowLog")
    score_path = pinned_path(score_provenance.get("score_path"), score_provenance.get("score_sha256"), "score RowLog")
    output_dir = output_dir.expanduser().resolve()
    _header, result_rows, lock_path, ids, physical_result_rows = validate_result(
        result_path, result_provenance)
    for artifact in (provenance_path, result_provenance_path, result_path, score_path, lock_path):
        if _inside(output_dir, artifact.parent):
            raise IntegrationError("output directory must be outside all input artifact directories")

    result_key = result_provenance["result_key"]
    correct = validate_scores(score_path, result_key, result_rows)
    score = correct / POPULATION
    if not score > FROZEN_TARGET:
        raise IntegrationError(f"strict score {correct}/{POPULATION}={score:.3f} does not exceed frozen target {FROZEN_TARGET:.3f}")

    sources = {
        "score_provenance": provenance_path,
        "result_provenance": result_provenance_path,
        "result": result_path,
        "score": score_path,
        "full_item_lock": lock_path,
    }
    source_evidence = {
        label: {"path": str(path), "sha256": sha256_file(path)}
        for label, path in sources.items()
    }
    evidence = portable_evidence(output_dir, sources)
    route_input = {
        "format": ROUTE_FORMAT,
        "route": "math500-thinking-full-500",
        "candidate": "thinking",
        "scorer": SCORER,
        "population_n": POPULATION,
        "physical_result_rows": physical_result_rows,
        "ordered_ids_sha256": stable_sha(ids),
        "correct": correct,
        "strict_score": f"{correct}/{POPULATION}",
        "frozen_target": "0.965",
        "strictly_exceeds_target": True,
        "result_key": result_key,
        "evidence": evidence,
    }
    route_path = output_dir / f"math500-thinking-route-input-{stable_sha(route_input)}.json"
    write_once(route_path, route_input)
    report = {
        "format": REPORT_FORMAT,
        "status": "pass",
        "checks": {
            "score_provenance_checksum": True,
            "result_provenance_checksum": True,
            "result_checksum": True,
            "score_checksum": True,
            "exact_population_500": True,
            "retry_enriched_result_validated": True,
            "exact_math500_v1_schema": True,
            "portable_evidence_copied": True,
            "strict_score_exceeds_frozen_target": True,
            "input_artifacts_read_only": True,
        },
        "correct": correct,
        "population_n": POPULATION,
        "strict_score": f"{correct}/{POPULATION}",
        "frozen_target": "0.965",
        "route_input": {"path": str(route_path), "sha256": sha256_file(route_path)},
        "evidence": evidence,
        "source_evidence": source_evidence,
    }
    report_path = output_dir / f"math500-thinking-route-report-{stable_sha(report)}.json"
    write_once(report_path, report)
    return {"route_input": str(route_path), "route_input_sha256": sha256_file(route_path),
            "report": str(report_path), "report_sha256": sha256_file(report_path),
            "correct": correct, "population_n": POPULATION, "strict_score": f"{correct}/{POPULATION}"}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-provenance", type=Path, required=True)
    parser.add_argument("--score-provenance-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = integrate(args.score_provenance, args.score_provenance_sha256, args.output_dir)
    except (IntegrationError, OSError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
