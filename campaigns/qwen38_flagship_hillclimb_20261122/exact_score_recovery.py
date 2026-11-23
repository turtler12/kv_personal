#!/usr/bin/env python3
"""Incrementally score one exact recovered canonical result RowLog.

The pipeline's exact ScoreBody key, schema-v2 item lock, and canonical result path
must all agree. Any ambiguity, incomplete result row, or pending score fails closed.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from kvt.analysis.results import merge_retry, read_result, read_scores
from kvt.evals.base import ResultRow
from kvt.pipeline.base import StepKey
from kvt.pipeline.dag import load_context, nodes
from kvt.pipeline.steps import ScoreBody
from kvt.scoring.common import text_sha
from kvt.scoring.score import ScoreSummary, score_result


class ExactScoringError(ValueError):
    """The requested score operation is unsafe, incomplete, or inconsistent."""


@dataclass(frozen=True)
class ExactScoreTarget:
    body: ScoreBody
    base: Path
    score: Path
    locked_ids: tuple[str, ...]


def load_locked_ids(path: Path, eval_id: str) -> tuple[str, ...]:
    """Load the exact ordered canonical IDs and validate their schema-v2 count."""
    try:
        lock = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ExactScoringError(f"cannot read item lock {path}: {exc}") from exc
    if not isinstance(lock, Mapping) or lock.get("schema_version") != 2:
        raise ExactScoringError("exact scoring requires a canonical schema-v2 item lock")
    evals = lock.get("evals")
    entry = evals.get(eval_id) if isinstance(evals, Mapping) else None
    rows = entry.get("items") if isinstance(entry, Mapping) else None
    if not isinstance(rows, list) or not rows:
        raise ExactScoringError(f"item lock has no canonical rows for {eval_id}")
    ids: list[str] = []
    for row in rows:
        item_id = row.get("id") if isinstance(row, Mapping) else None
        if not isinstance(item_id, str) or not item_id:
            raise ExactScoringError(f"item lock has a malformed row for {eval_id}")
        if item_id in ids:
            raise ExactScoringError(f"item lock repeats canonical ID {item_id}")
        ids.append(item_id)
    if entry.get("n") != len(ids):
        raise ExactScoringError(f"item lock count mismatch for {eval_id}: n={entry.get('n')!r}, rows={len(ids)}")
    return tuple(ids)


def resolve_target(pipeline: Path, score_key: str, lock: Path, base: Path) -> ExactScoreTarget:
    """Resolve one exact ScoreBody and require its canonical paths and items."""
    try:
        key = StepKey.parse(score_key)
    except ValueError as exc:
        raise ExactScoringError(str(exc)) from exc
    if key.kind != "score":
        raise ExactScoringError(f"{score_key}: expected an exact score DAG key")
    dag = nodes(load_context(pipeline))
    node = dag.steps.get(key)
    if node is None:
        raise ExactScoringError(f"{score_key}: exact score DAG key not found in {pipeline}")
    body = node.body()
    if not isinstance(body, ScoreBody):
        raise ExactScoringError(f"{score_key}: DAG node is not a ScoreBody")
    paths = body._paths()
    if paths is None:
        raise ExactScoringError(f"{score_key}: canonical result path is unresolved")
    canonical_base, canonical_score = (path.resolve() for path in paths)
    requested_base = base.resolve()
    if requested_base != canonical_base:
        raise ExactScoringError(f"base is not canonical for {score_key}: {requested_base} != {canonical_base}")
    locked_ids = load_locked_ids(lock, body.spec.id)
    wanted_ids = tuple(item.id for item in body.wanted())
    wanted_iter = iter(wanted_ids)
    if any(not any(candidate == locked_id for candidate in wanted_iter) for locked_id in locked_ids):
        raise ExactScoringError(
            f"{score_key}: schema-v2 lock is not an ordered subset of the pipeline items "
            f"(pipeline={len(wanted_ids)}, lock={len(locked_ids)})"
        )
    return ExactScoreTarget(body, canonical_base, canonical_score, locked_ids)


def validate_base(target: ExactScoreTarget) -> tuple[dict[str, ResultRow], dict[str, ResultRow]]:
    """Validate result provenance and exact canonical item completion before scoring."""
    header, rows = read_result(target.base)
    if not header:
        raise ExactScoringError(f"{target.base}: no result RowLog")
    expected_key = target.base.stem
    if header.get("result_key") != expected_key:
        raise ExactScoringError(
            f"{target.base}: header result_key {header.get('result_key')!r} != canonical {expected_key!r}"
        )
    if header.get("eval_id") != target.body.spec.id:
        raise ExactScoringError(
            f"{target.base}: header eval_id {header.get('eval_id')!r} != {target.body.spec.id!r}"
        )
    merged, firsts, retry_pending = merge_retry(rows)
    locked = set(target.locked_ids)
    first_counts = Counter(row.id for row in rows.values() if row.pass_ == "first")
    unknown = sorted({row.id for row in rows.values()} - locked)
    missing = [item_id for item_id in target.locked_ids if item_id not in first_counts]
    repeated = sorted(item_id for item_id, count in first_counts.items() if count != 1)
    selected_rids = {row.rid for row in firsts.values()} | {
        row.rid for item_id, row in merged.items() if row is not firsts[item_id]
    }
    extra_rows = sorted(set(rows) - selected_rids)
    if unknown or missing or repeated or extra_rows or len(merged) != len(target.locked_ids):
        raise ExactScoringError(
            f"{target.base}: finished IDs are not exact: expected={len(target.locked_ids)}, merged={len(merged)}, "
            f"missing={missing[:3]}, unknown={unknown[:3]}, repeated={repeated[:3]}, extra_rows={extra_rows[:3]}"
        )
    final_rows = {item_id: merged[item_id] for item_id in target.locked_ids}
    incomplete = [item_id for item_id, row in final_rows.items() if row.text is None or row.finish is None]
    if incomplete:
        raise ExactScoringError(f"{target.base}: pending result rows for canonical IDs {incomplete[:3]}")
    if retry_pending:
        pending = [item_id for item_id in target.locked_ids if item_id in retry_pending]
        raise ExactScoringError(f"{target.base}: first-pass rows still require retry for canonical IDs {pending[:3]}")
    accepted_rows = {rid: rows[rid] for rid in selected_rids}
    return final_rows, accepted_rows


def validate_score_ids(
    target: ExactScoreTarget,
    final_rows: Mapping[str, ResultRow],
    accepted_rows: Mapping[str, ResultRow],
    *,
    require_complete: bool,
) -> None:
    """Allow accepted raw-row provenance, while requiring finite final-row scores."""
    header, scores = read_scores(target.score)
    if not header and not scores and not require_complete:
        return
    if header.get("result_key") != target.base.stem or header.get("scorer") != target.body.scorer:
        raise ExactScoringError(f"{target.score}: score header does not preserve canonical result/scorer names")
    required = {f"{row.id}|{row.pass_}|{text_sha(row.text or '')}" for row in final_rows.values()}
    accepted = {f"{row.id}|{row.pass_}|{text_sha(row.text or '')}" for row in accepted_rows.values()}
    missing = sorted(required - scores.keys()) if require_complete else []
    extra = sorted(scores.keys() - accepted)
    invalid: list[str] = []
    if require_complete:
        for key in sorted(required & scores.keys()):
            row = scores[key]
            value = row.get("score")
            if value is None and isinstance(row.get("correct"), bool):
                value = float(row["correct"])
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                invalid.append(key)
    if missing or extra or invalid:
        raise ExactScoringError(
            f"{target.score}: score IDs are not exact: required={len(required)}, accepted={len(accepted)}, "
            f"scores={len(scores)}, missing={missing[:3]}, extra={extra[:3]}, invalid={invalid[:3]}"
        )


def validate_scores(
    target: ExactScoreTarget,
    summary: ScoreSummary,
    final_rows: Mapping[str, ResultRow],
    accepted_rows: Mapping[str, ResultRow],
) -> None:
    """Require the incremental scorer to leave every exact result row scored."""
    if summary.path.resolve() != target.score or summary.scorer != target.body.scorer:
        raise ExactScoringError(
            f"scorer changed canonical output: {summary.path} / {summary.scorer}, "
            f"expected {target.score} / {target.body.scorer}"
        )
    expected_rows = len(final_rows)
    if summary.rows != expected_rows or summary.pending:
        raise ExactScoringError(
            f"{target.score}: unscored results remain: rows={summary.rows}/{expected_rows}, pending={summary.pending}"
        )
    validate_score_ids(target, final_rows, accepted_rows, require_complete=True)


def run_exact_score(target: ExactScoreTarget) -> ScoreSummary:
    final_rows, accepted_rows = validate_base(target)
    validate_score_ids(target, final_rows, accepted_rows, require_complete=False)
    summary = score_result(
        target.body.spec,
        target.base,
        items=target.body.items_by_id(),
        rules=target.body.ctx.rules,
        ids=target.locked_ids,
        rids={row.rid for row in final_rows.values()},
    )
    validate_scores(target, summary, final_rows, accepted_rows)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--score-key", required=True, help="exact <kind>-<name> DAG key, which must be a ScoreBody")
    parser.add_argument("--item-lock", type=Path, required=True, help="canonical schema-v2 item lock")
    parser.add_argument("--base", type=Path, required=True, help="exact canonical recovered base .jsonl")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        target = resolve_target(args.pipeline, args.score_key, args.item_lock, args.base)
        summary = run_exact_score(target)
    except (ExactScoringError, OSError, RuntimeError) as exc:
        print(f"error: {exc}")
        return 2
    print(
        f"scored {target.body.node.key}: {summary.rows} rows, {summary.had} existing, "
        f"{summary.new} new, {summary.pending} pending -> {summary.path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
