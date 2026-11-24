#!/usr/bin/env python3
"""Materialize and score a provenance-preserving MATH-500 formatting arm.

The arm selects the canonical final pass for each locked item, extracts the same
answer used by the repository's lenient diagnostic, and appends exactly one
strict ``\\boxed{...}`` line before the model stop marker. It never edits the
existing response body, item order, gold labels, or any non-text row field.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from kvt.analysis.results import merge_retry, read_result
from kvt.evals.base import BenchItem, ResultRow
from kvt.models.chat import chat_format
from kvt.scoring import math500
from kvt.scoring.common import Reply, gen_outcome

EVAL_ID = "parity_math500@off"
FORMAT_SUFFIX = "\n\n\\boxed{{{answer}}}"
STOP_MARKERS = ("<|im_end|>", "<|endoftext|>")


class FormatArmError(ValueError):
    """Input provenance or formatting invariants are not satisfied."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def stable_sha(value: object) -> str:
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def locked_ids(path: Path, eval_id: str = EVAL_ID) -> tuple[str, ...]:
    lock = json.loads(path.read_text())
    entry = lock.get("evals", {}).get(eval_id, {})
    rows = entry.get("items")
    if lock.get("schema_version") != 2 or not isinstance(rows, list):
        raise FormatArmError("requires a schema-v2 item lock")
    ids = tuple(row.get("id") for row in rows if isinstance(row, Mapping))
    if len(ids) != entry.get("n") or len(ids) != 500 or any(not isinstance(x, str) for x in ids):
        raise FormatArmError(f"requires exactly 500 valid locked IDs, got {len(ids)}")
    if len(set(ids)) != len(ids):
        raise FormatArmError("item lock contains duplicate IDs")
    return ids  # type: ignore[return-value]


def selected_rows(source: Path, ids: tuple[str, ...]) -> tuple[dict[str, object], list[ResultRow]]:
    header, raw = read_result(source)
    if header.get("eval_id") != EVAL_ID or header.get("bench") != "math500":
        raise FormatArmError("source is not the frozen parity_math500@off result")
    merged, firsts, retry_pending = merge_retry(raw)
    unknown = sorted(set(merged) - set(ids))
    missing = [item_id for item_id in ids if item_id not in merged]
    if unknown or missing or retry_pending:
        raise FormatArmError(
            f"source population is not exact: missing={missing[:3]}, unknown={unknown[:3]}, "
            f"retry_pending={sorted(retry_pending)[:3]}"
        )
    rows = [merged[item_id] for item_id in ids]
    if len(rows) != 500 or any(row.text is None or row.gold is None for row in rows):
        raise FormatArmError("all 500 selected rows must have text and gold labels")
    # Ensure every selected row is one of the source's canonical first/retry choices.
    if any(row.rid != firsts[row.id].rid and row.pass_ != "retry" for row in rows):
        raise FormatArmError("non-canonical selected pass")
    return dict(header), rows


def split_stop(text: str) -> tuple[str, str]:
    for marker in STOP_MARKERS:
        if text.endswith(marker):
            return text[: -len(marker)], marker
    return text, ""


def format_row(row: ResultRow, reply: Reply) -> tuple[ResultRow, str]:
    if row.text is None:
        raise FormatArmError(f"{row.id}: missing text")
    if gen_outcome(row) is not None:
        return row, "ineligible"
    scored = reply.text(row)
    answer, source = math500.lenient_answer(scored)
    if answer is None:
        return row, source
    body, stop = split_stop(row.text)
    suffix = FORMAT_SUFFIX.format(answer=answer)
    return replace(row, text=body + suffix + stop), source


def reasoning_body(row: ResultRow, formatted: ResultRow) -> str:
    """Recover and validate the byte-identical original body from a formatted row."""
    assert row.text is not None and formatted.text is not None
    if row.text == formatted.text:
        return row.text
    original_body, original_stop = split_stop(row.text)
    formatted_body, formatted_stop = split_stop(formatted.text)
    if formatted_stop != original_stop or not formatted_body.startswith(original_body):
        raise FormatArmError(f"{row.id}: formatting changed the response body or stop marker")
    inserted = formatted_body[len(original_body):]
    if not inserted.startswith("\n\n\\boxed{") or not inserted.endswith("}"):
        raise FormatArmError(f"{row.id}: formatting suffix is not canonical")
    return formatted_body[: len(original_body)] + formatted_stop


def write_jsonl(path: Path, header: Mapping[str, object], rows: Sequence[ResultRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"header": dict(header)}, separators=(",", ":"))]
    lines.extend(json.dumps(row.to_json(), separators=(",", ":")) for row in rows)
    path.write_text("\n".join(lines) + "\n")


def score_rows(rows: Sequence[ResultRow], header: Mapping[str, object], harness: Path, workers: int) -> list[object]:
    arm = header.get("arm")
    model = arm.get("model") if isinstance(arm, Mapping) else None
    if not isinstance(model, Mapping) or not isinstance(model.get("chat"), str):
        raise FormatArmError("source header lacks native model chat provenance")
    reply = Reply(chat_format(model["chat"], dict(model.get("chat_options") or {})), False, False, None, False)
    items = {
        row.id: BenchItem(id=row.id, doc=row.doc, context="", question="", options=(), gold=row.gold or "")
        for row in rows
    }
    return list(math500.score(rows, items, harness=harness, reply=reply, workers=workers, timeout_s=60))


def run(source: Path, lock: Path, output: Path, score_output: Path, report_output: Path,
        checksums_output: Path, harness: Path, workers: int) -> dict[str, object]:
    ids = locked_ids(lock)
    header, source_rows = selected_rows(source, ids)
    model = header["arm"]["model"]  # validated by score_rows
    reply = Reply(chat_format(model["chat"], dict(model.get("chat_options") or {})), False, False, None, False)
    formatted_with_sources = [format_row(row, reply) for row in source_rows]
    formatted = [pair[0] for pair in formatted_with_sources]
    sources = Counter(pair[1] for pair in formatted_with_sources)

    if [r.id for r in formatted] != list(ids):
        raise FormatArmError("formatting changed the ordered population")
    if [r.gold for r in formatted] != [r.gold for r in source_rows]:
        raise FormatArmError("formatting changed gold labels")
    def non_text_fields(row: ResultRow) -> dict[str, object]:
        return {k: v for k, v in row.to_json().items() if k != "text"}

    if any(non_text_fields(a) != non_text_fields(b) for a, b in zip(source_rows, formatted, strict=True)):
        raise FormatArmError("formatting changed a non-text result field")
    recovered = [reasoning_body(a, b) for a, b in zip(source_rows, formatted, strict=True)]
    if recovered != [r.text for r in source_rows]:
        raise FormatArmError("reasoning-content recovery invariant failed")

    source_sha = sha256_file(source)
    result_key = "math500-format-" + stable_sha({"source_sha256": source_sha, "ids": ids, "version": 1})[:16]
    out_header = dict(header)
    out_header.update({
        "result_key": result_key,
        "arm_label": f"format:{header.get('arm_label')}",
        "format_arm": {
            "version": 1,
            "source_path": str(source.resolve()),
            "source_result_key": header.get("result_key"),
            "source_sha256": source_sha,
            "item_lock_sha256": sha256_file(lock),
            "method": "append-last-lenient-answer-as-final-strict-box",
        },
    })
    write_jsonl(output, out_header, formatted)

    scores = score_rows(formatted, out_header, harness, workers)
    score_header = {
        "format": "kvt-scores-v1", "result_key": result_key, "scorer": math500.score_file_name(math500.NAME),
        "harness_lock": math500.harness_lock(harness), "settings": {"workers": workers, "timeout_s": 60},
    }
    score_output.parent.mkdir(parents=True, exist_ok=True)
    score_output.write_text("\n".join([
        json.dumps({"header": score_header}, separators=(",", ":")),
        *(json.dumps(score.to_json(), separators=(",", ":")) for score in scores),
    ]) + "\n")

    correct = sum(bool(score.correct) for score in scores)
    boxed = sum(math500.last_boxed(reply.text(row)) is not None for row in formatted if gen_outcome(row) is None)
    report: dict[str, object] = {
        "format": "math500-format-arm-report-v1",
        "eval_id": EVAL_ID,
        "source_result_key": header.get("result_key"),
        "result_key": result_key,
        "population": len(formatted),
        "ordered_ids_sha256": stable_sha(list(ids)),
        "gold_labels_sha256": stable_sha([row.gold for row in formatted]),
        "reasoning_text_sha256": stable_sha([row.text for row in source_rows]),
        "invariants": {
            "population_unchanged": True, "order_unchanged": True, "gold_labels_unchanged": True,
            "non_text_fields_unchanged": True, "reasoning_content_byte_preserved": True,
        },
        "extraction_sources": dict(sorted(sources.items())),
        "strict_boxed_finished_rows": boxed,
        "strict_scorer": math500.score_file_name(math500.NAME),
        "harness_lock": math500.harness_lock(harness),
        "correct": correct,
        "score": correct / len(scores),
    }
    report_output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    checksums = {
        "format": "math500-format-arm-checksums-v1",
        "source_result_sha256": source_sha,
        "item_lock_sha256": sha256_file(lock),
        "formatted_result_sha256": sha256_file(output),
        "strict_score_sha256": sha256_file(score_output),
        "report_sha256": sha256_file(report_output),
    }
    checksums_output.write_text(json.dumps(checksums, indent=2, sort_keys=True) + "\n")
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--item-lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-output", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, required=True)
    parser.add_argument("--checksums-output", type=Path, required=True)
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = run(args.source, args.item_lock, args.output, args.score_output, args.report_output,
                     args.checksums_output, args.harness, args.workers)
    except (FormatArmError, OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
