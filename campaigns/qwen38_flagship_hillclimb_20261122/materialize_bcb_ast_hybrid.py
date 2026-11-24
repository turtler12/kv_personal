#!/usr/bin/env python3
"""Materialize the frozen BigCodeBench AST-validity hybrid without mutating its sources."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from kvt.store.rowlog import read_rowlog

FORMAT = "qwen38-bcb-ast-hybrid-v1"
RULE = "choose-b-iff-a-extracted-python-is-ast-invalid-and-b-is-ast-valid"
EXPECTED_EVAL = "parity_bcb100@off"
EXPECTED_COUNT = 100
EXPECTED_SOURCES = {
    "a": ("1d3622b6a7dfcfd4", "1f645a4050a63d36fa5d4a7e7f1c2b1622f15a262516d604c0edc0011fbf4b8d"),
    "b": ("8df4c06a514c9394", "91fc35f87138db196a17d7d42521f4abd4003714d5a2210e52c0f14a95cdab9b"),
}


class HybridError(ValueError):
    """Raised when materialization cannot preserve the frozen hybrid contract."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extracted_code(text: str) -> str:
    match = re.search(r"```(?:python)?\s*\n(.*?)(?:```|\Z)", text, re.DOTALL | re.IGNORECASE)
    return match.group(1) if match else text


def ast_valid(text: str) -> bool:
    try:
        ast.parse(extracted_code(text))
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        return False
    return True


def _load(path: Path, label: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]], bytes]:
    if path.is_symlink() or not path.is_file():
        raise HybridError(f"{label} must be a regular file: {path}")
    data = path.read_bytes()
    if not data.endswith(b"\n"):
        raise HybridError(f"{label} is empty or torn: {path}")
    expected_key, expected_sha = EXPECTED_SOURCES[label]
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha != expected_sha:
        raise HybridError(f"{label} checksum changed: {actual_sha} != {expected_sha}")
    header, rows = read_rowlog(path)
    if header.get("format") != "kvt-results-v1" or header.get("eval_id") != EXPECTED_EVAL:
        raise HybridError(f"{label} has incompatible result schema")
    if header.get("result_key") != expected_key or path.stem != expected_key:
        raise HybridError(f"{label} result identity changed")
    if label == "b" and len(rows) != EXPECTED_COUNT:
        raise HybridError(f"{label} must contain exactly {EXPECTED_COUNT} rows, got {len(rows)}")
    if label == "a" and len(rows) < EXPECTED_COUNT:
        raise HybridError(f"{label} cannot cover {EXPECTED_COUNT} locked rows, got {len(rows)}")
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows.values():
        if row.get("pass") != "first":
            continue
        item_id = row.get("id")
        if not isinstance(item_id, str) or not item_id:
            raise HybridError(f"{label} has a row with a missing item ID")
        if item_id in by_id:
            raise HybridError(f"{label} repeats first-pass item ID {item_id}")
        if row.get("rid") != f"{item_id}|first":
            raise HybridError(f"{label} contains a non-canonical first-pass row for {item_id}")
        if not isinstance(row.get("text"), str) or row.get("finish") is None:
            raise HybridError(f"{label} contains an incomplete row for {item_id}")
        by_id[item_id] = row
    return header, by_id, data


def _json_line(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def materialize(arm_a: Path, arm_b: Path, destination: Path, item_lock: Path) -> dict[str, Any]:
    if destination.exists() or destination.is_symlink():
        raise HybridError(f"destination already exists: {destination}")
    before = {"a": sha256(arm_a), "b": sha256(arm_b), "lock": sha256(item_lock)}
    header_a, rows_a, _ = _load(arm_a, "a")
    _header_b, rows_b, _ = _load(arm_b, "b")
    try:
        lock = json.loads(item_lock.read_text())
        entry = lock["evals"][EXPECTED_EVAL]
        locked_ids = tuple(row["id"] for row in entry["items"])
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise HybridError(f"invalid item lock: {exc}") from exc
    if lock.get("schema_version") != 2 or entry.get("n") != EXPECTED_COUNT:
        raise HybridError("hybrid requires the frozen schema-v2 100-item lock")
    if len(locked_ids) != EXPECTED_COUNT or len(set(locked_ids)) != EXPECTED_COUNT:
        raise HybridError("item lock does not contain exactly 100 unique IDs")
    if not set(locked_ids).issubset(rows_a) or set(rows_b) != set(locked_ids):
        raise HybridError("source IDs do not cover the frozen item lock exactly")

    schemas_a = {item_id: frozenset(rows_a[item_id]) for item_id in locked_ids}
    schemas_b = {item_id: frozenset(rows_b[item_id]) for item_id in locked_ids}
    if schemas_a != schemas_b:
        raise HybridError("source row schemas differ")

    identity = {"format": FORMAT, "rule": RULE, "source_sha256": before, "ids": locked_ids}
    result_key = hashlib.sha256(_json_line(identity)).hexdigest()[:16]
    base = destination / "results" / EXPECTED_EVAL / "hybrid" / f"{result_key}.jsonl"
    manifest_path = destination / "bcb-ast-hybrid-manifest.json"
    base.parent.mkdir(parents=True)

    header = dict(header_a)
    header.update({
        "result_key": result_key,
        "arm_label": "hybrid:bcb_ast_validity_a_then_b",
        "arm": {"kind": "hybrid", "rule": RULE, "sources": [EXPECTED_SOURCES["a"][0], EXPECTED_SOURCES["b"][0]]},
        "shard": None,
        "n_shards": 1,
        "notes": [*header_a.get("notes", []), "deterministic AST-validity hybrid materialized from immutable complete arms"],
    })
    provenance: list[dict[str, Any]] = []
    with base.open("xb") as stream:
        stream.write(_json_line({"header": header}))
        for item_id in locked_ids:
            valid_a = ast_valid(rows_a[item_id]["text"])
            valid_b = ast_valid(rows_b[item_id]["text"])
            source = "b" if not valid_a and valid_b else "a"
            selected = dict((rows_b if source == "b" else rows_a)[item_id])
            selected["arm"] = header["arm_label"]
            stream.write(_json_line(selected))
            provenance.append({
                "id": item_id,
                "source": source,
                "source_result_key": EXPECTED_SOURCES[source][0],
                "source_row_sha256": hashlib.sha256(_json_line((rows_b if source == "b" else rows_a)[item_id])).hexdigest(),
                "a_ast_valid": valid_a,
                "b_ast_valid": valid_b,
            })

    after = {"a": sha256(arm_a), "b": sha256(arm_b), "lock": sha256(item_lock)}
    if after != before:
        raise HybridError("source or item-lock checksum changed during materialization")
    manifest = {
        "format": FORMAT,
        "rule": RULE,
        "result": {"path": str(base.relative_to(destination)), "result_key": result_key, "sha256": sha256(base)},
        "item_lock": {"path": str(item_lock.resolve()), "sha256": before["lock"]},
        "sources": {
            label: {"path": str(path.resolve()), "result_key": EXPECTED_SOURCES[label][0], "sha256": before[label]}
            for label, path in (("a", arm_a), ("b", arm_b))
        },
        "count": len(provenance),
        "routed_to_b": [row["id"] for row in provenance if row["source"] == "b"],
        "rows": provenance,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-a", type=Path, required=True)
    parser.add_argument("--arm-b", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--item-lock", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = materialize(args.arm_a, args.arm_b, args.destination, args.item_lock)
    except (HybridError, OSError) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
