from __future__ import annotations

import pytest

from subprompt_routing.ledger_verification import (
    build_ledger_reference,
    parse_ledger_question,
)


def _result(text: str, *, truncated: bool = False) -> dict:
    return {"text": text, "format_complete": bool(text), "truncated": truncated,
            "token_ids": [1], "generated_tokens": 1, "first_token_at": 10.0}


@pytest.mark.parametrize(("question", "kind", "count"), [
    ("What is the value of item-deadbeef? Return only the integer.", "lookup", 1),
    ("Add the values of item-deadbeef and item-0012abef. Return only the integer sum.",
     "addition", 2),
    ("Which has the larger value: item-deadbeef or item-0012abef? "
     "Return only its item identifier.", "comparison", 2),
])
def test_strict_parser_accepts_generated_free_grammar(question: str, kind: str, count: int) -> None:
    parsed = parse_ledger_question(question)
    assert parsed.kind == kind
    assert len(parsed.identifiers) == count


@pytest.mark.parametrize("question", [
    "What is the value of item-DEADBEEF? Return only the integer.",
    "What is the value of item-deadbeef?",
    "Which option is correct? A. item-deadbeef B. item-0012abef",
    "Add item-deadbeef and item-0012abef.",
])
def test_parser_rejects_unsupported_or_choice_tasks(question: str) -> None:
    with pytest.raises(ValueError, match="unsupported"):
        parse_ledger_question(question)


def test_build_reference_is_candidate_blind_and_computes_arithmetic_and_comparison() -> None:
    calls = []
    values = {"item-deadbeef": "41", "item-0012abef": "9"}

    def infer(question: str) -> dict:
        calls.append(question)
        identifier = question.split()[5].rstrip("?")
        return _result(values[identifier])

    addition = build_ledger_reference(
        "Add the values of item-deadbeef and item-0012abef. Return only the integer sum.", infer)
    comparison = build_ledger_reference(
        "Which has the larger value: item-deadbeef or item-0012abef? "
        "Return only its item identifier.", infer)

    assert addition["text"] == "50"
    assert comparison["text"] == "item-deadbeef"
    assert addition["reference_kind"] == "computed_from_model_evidence"
    assert "token_ids" not in addition
    assert len(calls) == 4
    assert all("Candidate" not in question for question in calls)
    assert all(question.startswith("What is the value of item-") for question in calls)


@pytest.mark.parametrize("bad", [
    {"text": "41.0", "format_complete": True, "truncated": False},
    {"text": "41", "format_complete": False, "truncated": False},
    {"text": "41", "format_complete": True, "truncated": True},
])
def test_malformed_or_truncated_evidence_fails_closed(bad: dict) -> None:
    result = build_ledger_reference(
        "What is the value of item-deadbeef? Return only the integer.", lambda _question: bad)
    assert result["text"] == ""
    assert result["format_complete"] is False


def test_comparison_tie_fails_closed() -> None:
    result = build_ledger_reference(
        "Which has the larger value: item-deadbeef or item-0012abef? "
        "Return only its item identifier.", lambda _question: _result("7"))
    assert result["text"] == ""
    assert result["invalid_reason"] == "comparison_tie"
