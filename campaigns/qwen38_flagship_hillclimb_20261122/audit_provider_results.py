#!/usr/bin/env python3
"""Audit exact completion of all 52 provider-owned flagship result cells.

The command is read-only. It discovers the campaign-owned cell in each provider
root, validates every result against the executable schema-v2 item lock, and
requires one finite score for every canonical item's final merged row, with no
pending out-of-budget first passes.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from campaigns.qwen38_flagship_hillclimb_20261122.curate_provider_results import (
    Candidate,
    discover,
    requested_cells,
)
from kvt.analysis.results import merge_retry, read_result, read_scores
from kvt.config.load import load_evals
from kvt.scoring.base import score_file_name
from kvt.scoring.common import text_sha

FORMAT = "qwen38-provider-cell-audit-v1"
EXPECTED_CELLS = 52


class AuditError(ValueError):
    """Raised when provider-owned campaign results are not exactly complete."""


def load_lock(path: Path) -> dict[str, tuple[str, ...]]:
    """Load the executable lock and return exact ordered IDs by evaluation."""
    try:
        lock = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditError(f"cannot read item lock {path}: {exc}") from exc
    if not isinstance(lock, Mapping) or lock.get("schema_version") != 2:
        raise AuditError("audit requires a schema-v2 executable item lock")
    selection = lock.get("selection")
    if not isinstance(selection, Mapping) or selection.get("kind") != "pair_items_of":
        raise AuditError("schema-v2 lock lacks executable pair_items_of selection provenance")
    evals = lock.get("evals")
    expected_evals = {cell.eval_id for cell in requested_cells()}
    if not isinstance(evals, Mapping) or set(evals) != expected_evals:
        raise AuditError("item lock eval membership does not exactly match the 52-cell campaign")

    locked: dict[str, tuple[str, ...]] = {}
    for eval_id in sorted(expected_evals):
        entry = evals[eval_id]
        rows = entry.get("items") if isinstance(entry, Mapping) else None
        if not isinstance(rows, list) or not rows:
            raise AuditError(f"item lock has no canonical rows for {eval_id}")
        ids: list[str] = []
        for row in rows:
            item_id = row.get("id") if isinstance(row, Mapping) else None
            if not isinstance(item_id, str) or not item_id:
                raise AuditError(f"item lock has a malformed row for {eval_id}")
            if item_id in ids:
                raise AuditError(f"item lock repeats canonical ID {item_id} in {eval_id}")
            ids.append(item_id)
        if entry.get("n") != len(ids):
            raise AuditError(f"item lock count mismatch for {eval_id}")
        locked[eval_id] = tuple(ids)
    return locked


def _score_value(row: Mapping[str, object], *, where: str) -> float:
    score = row.get("score")
    correct = row.get("correct")
    if score is not None:
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise AuditError(f"{where}: score is not numeric")
        value = float(score)
    elif isinstance(correct, bool):
        value = float(correct)
    else:
        raise AuditError(f"{where}: scorer produced neither score nor correctness")
    if not math.isfinite(value):
        raise AuditError(f"{where}: scorer produced a non-finite value")
    return value


def audit_cell(candidate: Candidate, locked_ids: tuple[str, ...], scorer_name: str | None) -> dict[str, Any]:
    """Audit exact result and configured score completion for one provider-owned cell."""
    header, rows = read_result(candidate.base)
    if header.get("result_key") != candidate.result_key or header.get("eval_id") != candidate.eval_id:
        raise AuditError(f"{candidate.base}: result header changed during discovery")

    merged, firsts, retry_pending = merge_retry(rows)
    expected = set(locked_ids)
    first_ids = [row.id for row in firsts.values()]
    counts = Counter(first_ids)
    duplicates = sorted(item_id for item_id, count in counts.items() if count != 1)
    missing = [item_id for item_id in locked_ids if item_id not in counts]
    unknown = sorted(set(row.id for row in rows.values()) - expected)
    selected_rids = {row.rid for row in firsts.values()} | {
        row.rid for item_id, row in merged.items() if row is not firsts[item_id]
    }
    extra_rows = sorted(set(rows) - selected_rids)
    if duplicates or missing or unknown or extra_rows or len(merged) != len(locked_ids):
        raise AuditError(
            f"{candidate.eval_id} {candidate.arm}: finished IDs are not exact: "
            f"expected={len(locked_ids)}, merged={len(merged)}, missing={missing[:3]}, "
            f"unknown={unknown[:3]}, repeated={duplicates[:3]}, extra_rows={extra_rows[:3]}"
        )

    by_id = {item_id: merged[item_id] for item_id in locked_ids}
    unfinished = [item_id for item_id in locked_ids if by_id[item_id].text is None or by_id[item_id].finish is None]
    if unfinished:
        raise AuditError(f"{candidate.eval_id} {candidate.arm}: unfinished canonical IDs {unfinished[:3]}")
    if retry_pending:
        pending = [item_id for item_id in locked_ids if item_id in retry_pending]
        raise AuditError(f"{candidate.eval_id} {candidate.arm}: first-pass rows still require retry: {pending[:3]}")

    score_dir = candidate.base.parent / f"{candidate.base.stem}.scores"
    if score_dir.is_symlink() or (score_dir.exists() and not score_dir.is_dir()):
        raise AuditError(f"{candidate.eval_id} {candidate.arm}: invalid score artifact directory {score_dir}")
    score_paths = sorted(score_dir.iterdir()) if score_dir.is_dir() else []

    if scorer_name is None:
        if score_paths:
            raise AuditError(
                f"{candidate.eval_id} {candidate.arm}: inline-scored eval has external score artifacts: "
                f"{[path.name for path in score_paths[:3]]}"
            )
        for item_id, row in by_id.items():
            _score_value({"score": row.score, "correct": row.correct}, where=f"{candidate.base}:{item_id}")
        scorer = "inline"
        score_count = len(locked_ids)
    else:
        canonical = score_dir / f"{score_file_name(scorer_name)}.jsonl"
        if score_paths != [canonical] or canonical.is_symlink() or not canonical.is_file():
            raise AuditError(
                f"{candidate.eval_id} {candidate.arm}: expected only canonical score artifact {canonical}, "
                f"found {[path.name for path in score_paths[:3]]}"
            )
        ambiguous = [item_id for item_id, row in by_id.items() if row.score is not None or row.correct is not None]
        if ambiguous:
            raise AuditError(
                f"{candidate.eval_id} {candidate.arm}: external scorer conflicts with inline scores: {ambiguous[:3]}"
            )

        score_path = canonical
        score_header, scores = read_scores(score_path)
        scorer = score_header.get("scorer")
        if scorer != score_file_name(scorer_name) or score_header.get("result_key") != candidate.result_key:
            raise AuditError(f"{score_path}: invalid scorer status header")

        required = {
            f"{row.id}|{row.pass_}|{text_sha(row.text or '')}": row
            for row in by_id.values()
        }
        accepted = {
            f"{row.id}|{row.pass_}|{text_sha(row.text or '')}": row
            for rid, row in rows.items()
            if rid in selected_rids
        }
        missing_scores = sorted(set(required) - scores.keys())
        extra_scores = sorted(set(scores) - set(accepted))
        if missing_scores or extra_scores:
            raise AuditError(
                f"{candidate.eval_id} {candidate.arm}: score completeness mismatch: "
                f"required={len(locked_ids)}, scores={len(scores)}, missing={missing_scores[:3]}, "
                f"extra={extra_scores[:3]}"
            )
        for rid in sorted(scores):
            score_row = scores[rid]
            result_row = accepted[rid]
            identity = (score_row.get("id"), score_row.get("pass"), score_row.get("text_sha"))
            expected_identity = (result_row.id, result_row.pass_, text_sha(result_row.text or ""))
            if identity != expected_identity:
                raise AuditError(f"{score_path}: score row {rid} has wrong result identity")
            if score_row.get("scorer") not in (None, scorer):
                raise AuditError(f"{score_path}: score row {rid} has wrong scorer status")
            _score_value(score_row, where=f"{score_path}:{rid}")
        score_count = len(scores)

    return {
        "provider": candidate.provider,
        "eval_id": candidate.eval_id,
        "arm": candidate.arm,
        "result_key": candidate.result_key,
        "finished_ids": len(locked_ids),
        "scorer": scorer,
        "scores": score_count,
        "status": "ok",
    }


def audit(*, lambda_root: Path, runpod_aux_root: Path, runpod_root: Path, item_lock: Path) -> dict[str, Any]:
    """Audit the deterministic 52-cell provider partition without modifying it."""
    cells = requested_cells()
    if len(cells) != EXPECTED_CELLS or len({(c.provider, c.eval_id, c.arm) for c in cells}) != EXPECTED_CELLS:
        raise AuditError("campaign provider partition is not exactly 52 unique cells")
    locked = load_lock(item_lock)
    specs = load_evals().evals
    missing_specs = sorted(set(locked) - set(specs))
    if missing_specs:
        raise AuditError(f"loaded eval config lacks campaign evals: {missing_specs}")
    found = discover({"lambda": lambda_root, "runpod_aux": runpod_aux_root, "runpod": runpod_root})
    reports = [
        audit_cell(found[(cell.eval_id, cell.arm)], locked[cell.eval_id], specs[cell.eval_id].scorer)
        for cell in cells
    ]
    return {
        "format": FORMAT,
        "status": "ok",
        "cells": reports,
        "cell_count": len(reports),
        "provider_counts": dict(sorted(Counter(row["provider"] for row in reports).items())),
        "finished_ids": sum(row["finished_ids"] for row in reports),
        "scores": sum(row["scores"] for row in reports),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lambda-root", type=Path, required=True)
    parser.add_argument("--runpod-aux-root", type=Path, required=True)
    parser.add_argument("--runpod-root", type=Path, required=True)
    parser.add_argument("--item-lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="write the deterministic JSON report; must not already exist")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = audit(
            lambda_root=args.lambda_root,
            runpod_aux_root=args.runpod_aux_root,
            runpod_root=args.runpod_root,
            item_lock=args.item_lock,
        )
        rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
        if args.output is not None:
            if args.output.exists() or args.output.is_symlink():
                raise AuditError(f"refusing to replace output: {args.output}")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered)
        else:
            print(rendered, end="")
    except (AuditError, OSError, RuntimeError) as exc:
        print(f"error: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
