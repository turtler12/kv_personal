from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import pytest


DEMO = Path(__file__).parents[1]
ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(DEMO))

import musique_format_diagnostic as diagnostic  # noqa: E402


BASE = ROOT / "results/onetriangle-qwen-generalization-20261004"


def test_reference_span_uses_normalized_token_boundaries_and_aliases() -> None:
    assert diagnostic.contains_reference_span(
        "The answer is New York City.", ["unrelated", "New York"]
    )
    assert not diagnostic.contains_reference_span("scarlet", ["car"])
    assert not diagnostic.contains_reference_span("anything", [""])


def test_summary_separates_present_but_not_exact() -> None:
    rows = [
        {
            "normalized_final_tokens": 1,
            "f1": 1.0,
            "em": 1.0,
            "reference_span_present": True,
            "present_but_not_exact": False,
            "parse_ok": True,
        },
        {
            "normalized_final_tokens": 5,
            "f1": 0.5,
            "em": 0.0,
            "reference_span_present": True,
            "present_but_not_exact": True,
            "parse_ok": True,
        },
    ]
    summary = diagnostic.summarize(rows)
    assert summary["normalized_final_token_length"]["median"] == 3
    assert summary["full_answer"]["em_count"] == 1
    assert summary["normalized_contiguous_reference_span"] == {
        "present_count": 2,
        "present_rate": 1,
        "present_but_not_exact_count": 1,
        "present_but_not_exact_rate": 0.5,
    }


def test_complete_frozen_artifacts_reproduce_expected_overall_counts() -> None:
    document = diagnostic.build_diagnostic(
        BASE / "musique-native-baseline-remote-v1.json",
        BASE / "musique-no-context-control.json",
        BASE / "data/musique-selection.json",
    )
    expected = {
        "source_native": (2, 10.5625, 26, 34, 8),
        "target_native": (29, 29.71875, 9, 45, 36),
        "target_native_no_context": (15.5, 19, 2, 6, 4),
    }
    for arm, values in expected.items():
        item = document["metrics"][arm]["overall"]
        length = item["normalized_final_token_length"]
        answer = item["full_answer"]
        span = item["normalized_contiguous_reference_span"]
        assert (
            length["median"],
            length["mean"],
            answer["em_count"],
            span["present_count"],
            span["present_but_not_exact_count"],
        ) == values
    selection = json.loads((BASE / "data/musique-selection.json").read_text())
    assert [item["id"] for item in document["examples"]] == [
        case["id"] for case in selection["cases"][:4]
    ]
    assert len(document["rows"]) == 192


def test_partial_or_duplicate_coverage_is_rejected() -> None:
    native = json.loads((BASE / "musique-native-baseline-remote-v1.json").read_text())
    no_context = json.loads((BASE / "musique-no-context-control.json").read_text())
    selection = json.loads((BASE / "data/musique-selection.json").read_text())
    partial = copy.deepcopy(native)
    partial["rows"].pop()
    with pytest.raises(AssertionError, match="exact 64x3 coverage"):
        diagnostic.require_complete(partial, no_context, selection)
    duplicate = copy.deepcopy(native)
    duplicate["rows"][-1] = duplicate["rows"][0]
    with pytest.raises(AssertionError, match="exact 64x3 coverage"):
        diagnostic.require_complete(duplicate, no_context, selection)


def test_markdown_keeps_interpretation_boundary() -> None:
    document = diagnostic.build_diagnostic(
        BASE / "musique-native-baseline-remote-v1.json",
        BASE / "musique-no-context-control.json",
        BASE / "data/musique-selection.json",
    )
    text = diagnostic.render_markdown(document)
    assert "not semantic accuracy, correctness, or an acceptance criterion" in text
    assert "first four cases in frozen selection order" in text
    assert document["examples"][0]["final_answers"]["target_native"] in text
