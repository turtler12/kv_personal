from __future__ import annotations

import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import math500_format_arm as tool
from kvt.evals.base import ResultRow, ScoreRow
from kvt.models.chat import chat_format
from kvt.scoring.common import Reply


def _row(item_id: str, text: str, *, finish: str = "stop", gold: str = "7") -> ResultRow:
    return ResultRow.from_json({
        "id": item_id, "doc": f"document:{item_id}", "arm": "native:qwen3.8-27b", "pass": "first",
        "pred": None, "gold": gold, "correct": None, "score": None, "finish": finish, "looped": False,
        "think_closed": False, "think_tokens": 1, "gen_tokens": 2, "prompt_tokens": 3, "context_tokens": 4,
        "max_new": 4096, "text": text, "gen_ids": None, "option_nll": None, "option_mass": None,
        "sampler": "continuous-v1", "served": {},
    })


def _reply() -> Reply:
    return Reply(chat_format("qwen3_8", {"reasoning_effort": "xhigh"}), False, False, None, False)


@pytest.mark.parametrize(("text", "expected", "source"), [
    ("Reasoning stays.\n\nAnswer: 18<|im_end|>", "Reasoning stays.\n\nAnswer: 18\n\n\\boxed{18}<|im_end|>", "number"),
    ("Proof with $x=\\frac{3}{4}$.<|im_end|>", "Proof with $x=\\frac{3}{4}$.\n\n\\boxed{\\frac{3}{4}}<|im_end|>", "math"),
    ("Proof. \\boxed{7}<|im_end|>", "Proof. \\boxed{7}\n\n\\boxed{7}<|im_end|>", "boxed"),
])
def test_format_row_appends_canonical_box_without_editing_reasoning(text: str, expected: str, source: str) -> None:
    original = _row("x", text)
    formatted, got_source = tool.format_row(original, _reply())

    assert formatted.text == expected
    assert got_source == source
    assert tool.reasoning_body(original, formatted) == original.text
    assert {k: v for k, v in original.to_json().items() if k != "text"} == {
        k: v for k, v in formatted.to_json().items() if k != "text"
    }


def test_format_row_leaves_unextractable_and_ineligible_rows_byte_identical() -> None:
    no_answer = _row("a", "I could not solve it.<|im_end|>")
    cut = _row("b", "Answer: 7", finish="length")

    assert tool.format_row(no_answer, _reply()) == (no_answer, "none")
    assert tool.format_row(cut, _reply()) == (cut, "ineligible")


def test_locked_ids_requires_exact_500_unique_schema_v2_rows(tmp_path: Path) -> None:
    ids = [f"item-{i}" for i in range(500)]
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({
        "schema_version": 2,
        "evals": {tool.EVAL_ID: {"n": 500, "items": [{"id": item_id} for item_id in ids]}},
    }))
    assert tool.locked_ids(lock) == tuple(ids)

    lock.write_text(json.dumps({
        "schema_version": 2,
        "evals": {tool.EVAL_ID: {"n": 499, "items": [{"id": item_id} for item_id in ids[:-1]]}},
    }))
    with pytest.raises(tool.FormatArmError, match="exactly 500"):
        tool.locked_ids(lock)


def test_run_emits_deterministic_report_checksums_and_preserves_all_invariants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids = tuple(f"item-{i:03d}" for i in range(500))
    source = tmp_path / "source.jsonl"
    source.write_text("source provenance bytes\n")
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({
        "schema_version": 2,
        "evals": {tool.EVAL_ID: {"n": 500, "items": [{"id": item_id} for item_id in ids]}},
    }))
    rows = [_row(item_id, f"Reasoning {i}.\n\nAnswer: {i}<|im_end|>", gold=str(i)) for i, item_id in enumerate(ids)]
    header = {
        "format": "kvt-results-v1", "result_key": "source-key", "eval_id": tool.EVAL_ID, "bench": "math500",
        "arm": {"kind": "native", "model": {"chat": "qwen3_8", "chat_options": {"reasoning_effort": "xhigh"}}},
        "arm_label": "native:qwen3.8-27b",
    }
    monkeypatch.setattr(tool, "selected_rows", lambda path, locked: (header, rows))
    monkeypatch.setattr(tool.math500, "harness_lock", lambda harness: "frozen-lock")
    monkeypatch.setattr(tool, "score_rows", lambda formatted, out_header, harness, workers: [
        ScoreRow(id=row.id, pass_=row.pass_, text_sha=f"sha{i:013d}"[:16], scorer="math500@v1",
                 harness_lock="frozen-lock", correct=True, score=1.0, detail={"kind": "ok"})
        for i, row in enumerate(formatted)
    ])

    def invoke(prefix: str) -> tuple[dict[str, object], list[str]]:
        paths = [tmp_path / f"{prefix}.{name}" for name in ("result.jsonl", "score.jsonl", "report.json", "checksums.json")]
        report = tool.run(source, lock, paths[0], paths[1], paths[2], paths[3], tmp_path / "harness", 4)
        return report, [tool.sha256_file(path) for path in paths]

    report1, hashes1 = invoke("one")
    report2, hashes2 = invoke("two")

    assert hashes1 == hashes2
    assert report1 == report2
    assert report1["population"] == 500 and report1["correct"] == 500 and report1["score"] == 1.0
    assert report1["strict_boxed_finished_rows"] == 500
    assert report1["invariants"] == {
        "population_unchanged": True, "order_unchanged": True, "gold_labels_unchanged": True,
        "non_text_fields_unchanged": True, "reasoning_content_byte_preserved": True,
    }
    result_lines = (tmp_path / "one.result.jsonl").read_text().splitlines()
    assert len(result_lines) == 501
    emitted = [json.loads(line) for line in result_lines[1:]]
    assert [row["id"] for row in emitted] == list(ids)
    assert [row["gold"] for row in emitted] == [str(i) for i in range(500)]
