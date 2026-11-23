#!/usr/bin/env python3
"""Materialize lock-exact retry cells without modifying source artifacts.

The source root may contain broader first-pass RowLogs and score sidecars. This
command selects cells with retry shards, filters base rows to the schema-v2 lock,
keeps only lock-owned retry rows, and filters the canonical score RowLog to rows
whose result identity is present in the selected result artifacts. All headers,
result keys, relative paths, and source provenance are preserved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from campaigns.frozen_scoring_parity_20261122.extract_evidence import canonical_arm
from campaigns.qwen38_flagship_hillclimb_20261122.audit_provider_results import load_lock
from kvt.analysis.results import merge_retry, read_result
from kvt.scoring.common import text_sha
from kvt.store.rowlog import shard_paths

FORMAT = "qwen38-lock-exact-retry-materialization-v1"


class MaterializeError(ValueError):
    """Raised when exact retry artifacts cannot be selected safely."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if path.is_symlink() or not path.is_file():
        raise MaterializeError(f"refusing missing or non-regular RowLog: {path}")
    data = path.read_bytes()
    if not data or not data.endswith(b"\n"):
        raise MaterializeError(f"torn or empty RowLog: {path}")
    values: list[Any] = []
    for number, line in enumerate(data.splitlines(), 1):
        try:
            values.append(json.loads(line))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MaterializeError(f"malformed JSON at {path}:{number}: {exc}") from exc
    first = values[0]
    header = first.get("header") if isinstance(first, Mapping) else None
    if not isinstance(header, Mapping):
        raise MaterializeError(f"RowLog has no canonical header: {path}")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for number, value in enumerate(values[1:], 2):
        if not isinstance(value, dict):
            raise MaterializeError(f"non-object row at {path}:{number}")
        rid = value.get("rid")
        if not isinstance(rid, str) or not rid:
            raise MaterializeError(f"row lacks rid at {path}:{number}")
        if rid in seen:
            raise MaterializeError(f"duplicate rid {rid!r} in {path}")
        seen.add(rid)
        rows.append(value)
    return dict(header), rows


def _write(path: Path, header: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps({"header": header}, sort_keys=True, separators=(",", ":")) + "\n")
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def _result_identity(row: Mapping[str, Any], *, path: Path) -> str:
    item_id, pass_, text = row.get("id"), row.get("pass"), row.get("text")
    if not isinstance(item_id, str) or not isinstance(pass_, str) or not isinstance(text, str):
        raise MaterializeError(f"result row lacks score identity in {path}: {row.get('rid')!r}")
    return f"{item_id}|{pass_}|{text_sha(text)}"


def _select_cell(base: Path, locked_ids: tuple[str, ...]) -> tuple[list[tuple[Path, dict[str, Any], list[dict[str, Any]]]], dict[str, Any]]:
    locked = set(locked_ids)
    base_header, base_rows = _read(base)
    selected_base = [row for row in base_rows if row.get("id") in locked]
    foreign_base = len(base_rows) - len(selected_base)
    first_counts = Counter(row.get("id") for row in selected_base if row.get("pass") == "first")
    missing = [item_id for item_id in locked_ids if first_counts[item_id] == 0]
    repeated = sorted(str(item_id) for item_id, count in first_counts.items() if count != 1)
    nonfirst = [row.get("rid") for row in selected_base if row.get("pass") != "first"]
    if missing or repeated or nonfirst:
        raise MaterializeError(
            f"{base}: lock-selected base is not exact first pass: missing={missing[:3]}, "
            f"repeated={repeated[:3]}, nonfirst={nonfirst[:3]}"
        )

    artifacts: list[tuple[Path, dict[str, Any], list[dict[str, Any]]]] = [(base, base_header, selected_base)]
    result_rows = list(selected_base)
    seen_rids = {str(row["rid"]) for row in selected_base}
    retry_count = 0
    shards = shard_paths(base)
    if not shards:
        raise MaterializeError(f"cell has no retry shard: {base}")
    for shard in shards:
        header, rows = _read(shard)
        if header.get("result_key") != base_header.get("result_key") or header.get("eval_id") != base_header.get("eval_id"):
            raise MaterializeError(f"retry shard header disagrees with base: {shard}")
        unknown = [row.get("id") for row in rows if row.get("id") not in locked]
        wrong_pass = [row.get("rid") for row in rows if row.get("pass") != "retry"]
        duplicate = [row.get("rid") for row in rows if row.get("rid") in seen_rids]
        if unknown or wrong_pass or duplicate:
            raise MaterializeError(
                f"unsafe retry shard {shard}: unknown={unknown[:3]}, wrong_pass={wrong_pass[:3]}, duplicate={duplicate[:3]}"
            )
        seen_rids.update(str(row["rid"]) for row in rows)
        retry_count += len(rows)
        result_rows.extend(rows)
        artifacts.append((shard, header, rows))

    score_dir = base.parent / f"{base.stem}.scores"
    score_paths = [] if not score_dir.is_dir() else sorted(
        path for path in score_dir.iterdir() if path.is_file() and not path.name.startswith("._")
    )
    if len(score_paths) > 1:
        raise MaterializeError(f"multiple canonical score artifacts for {base}: {[p.name for p in score_paths]}")
    score_count = 0
    dropped_scores = 0
    if score_paths:
        score = score_paths[0]
        score_header, score_rows = _read(score)
        if score_header.get("result_key") != base_header.get("result_key"):
            raise MaterializeError(f"score/result key mismatch: {score}")
        accepted = {_result_identity(row, path=base): row for row in result_rows}
        selected_scores: list[dict[str, Any]] = []
        for row in score_rows:
            item_id = row.get("id")
            if item_id not in locked:
                dropped_scores += 1
                continue
            rid = row.get("rid")
            if rid not in accepted:
                raise MaterializeError(f"score row for locked ID has no selected result identity: {score}:{rid}")
            identity = (row.get("id"), row.get("pass"), row.get("text_sha"))
            result = accepted[str(rid)]
            expected = (result.get("id"), result.get("pass"), text_sha(str(result.get("text"))))
            if identity != expected:
                raise MaterializeError(f"score row identity disagrees with selected result: {score}:{rid}")
            selected_scores.append(row)
        score_count = len(selected_scores)
        artifacts.append((score, score_header, selected_scores))

    return artifacts, {
        "base_rows": len(selected_base),
        "foreign_base_rows_dropped": foreign_base,
        "retry_rows": retry_count,
        "score_rows": score_count,
        "foreign_score_rows_dropped": dropped_scores,
    }


def materialize(*, source_root: Path, item_lock: Path, destination: Path) -> dict[str, Any]:
    """Create a new root containing only lock-exact completed retry cells."""
    if destination.exists() or destination.is_symlink():
        raise MaterializeError(f"destination already exists: {destination}")
    source_root = source_root.resolve()
    results = source_root / "results"
    if results.is_symlink() or not results.is_dir():
        raise MaterializeError(f"source has no regular results directory: {source_root}")
    locked = load_lock(item_lock)
    bases = sorted({shard.with_name(shard.name.split(".shard", 1)[0] + ".jsonl") for shard in results.rglob("*.shard*.jsonl")})
    if not bases:
        raise MaterializeError(f"source has no completed retry cells: {source_root}")

    staging = destination.parent / f".{destination.name}.materializing-{os.getpid()}"
    if staging.exists() or staging.is_symlink():
        raise MaterializeError(f"staging path already exists: {staging}")
    cells: list[dict[str, Any]] = []
    try:
        staging.mkdir(parents=True)
        for base in bases:
            header, _ = _read(base)
            eval_id, arm, result_key = header.get("eval_id"), canonical_arm(header), header.get("result_key")
            if not isinstance(eval_id, str) or eval_id not in locked or arm is None or not isinstance(result_key, str):
                raise MaterializeError(f"base lacks locked campaign identity: {base}")
            artifacts, counts = _select_cell(base, locked[eval_id])
            recorded = []
            for source, artifact_header, rows in artifacts:
                relative = source.relative_to(source_root)
                target = staging / relative
                _write(target, artifact_header, rows)
                recorded.append({
                    "path": relative.as_posix(),
                    "source_bytes": source.stat().st_size,
                    "source_sha256": _sha256(source),
                    "output_bytes": target.stat().st_size,
                    "output_sha256": _sha256(target),
                })
            cells.append({
                "eval_id": eval_id,
                "arm": arm,
                "result_key": result_key,
                **counts,
                "artifacts": recorded,
            })
        manifest = {
            "format": FORMAT,
            "source_root": str(source_root),
            "item_lock": str(item_lock.resolve()),
            "item_lock_sha256": _sha256(item_lock),
            "cell_count": len(cells),
            "cells": cells,
        }
        (staging / "lock-exact-retry-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging.rename(destination)

        # Exercise the same result merge semantics used by audit_provider_results.
        for cell in cells:
            base_relative = next(a["path"] for a in cell["artifacts"] if a["path"].endswith(f"/{cell['result_key']}.jsonl"))
            _, rows = read_result(destination / base_relative)
            merged, firsts, retry_pending = merge_retry(rows)
            expected = locked[str(cell["eval_id"])]
            if len(firsts) != len(expected) or set(firsts) != set(expected) or set(merged) != set(expected) or retry_pending:
                missing = [item_id for item_id in expected if item_id not in merged]
                unknown = sorted(set(merged) - set(expected))
                raise MaterializeError(
                    f"materialized cell does not satisfy exact merge semantics: {cell['eval_id']} {cell['arm']}: "
                    f"firsts={len(firsts)}/{len(expected)}, merged={len(merged)}, "
                    f"missing={missing[:3]}, unknown={unknown[:3]}, "
                    f"retry_pending={sorted(retry_pending)[:3]}"
                )
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        if destination.exists():
            shutil.rmtree(destination, ignore_errors=True)
        raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--item-lock", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = materialize(source_root=args.source_root, item_lock=args.item_lock, destination=args.destination)
    except (MaterializeError, OSError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps({"destination": str(args.destination), "cells": manifest["cell_count"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
