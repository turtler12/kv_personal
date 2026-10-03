from __future__ import annotations

import copy
import hashlib
import importlib.util
from pathlib import Path
from typing import Any

import pytest
import torch

SPEC = importlib.util.spec_from_file_location("mechanism_score", Path(__file__).with_name("score.py"))
assert SPEC is not None and SPEC.loader is not None
SCORE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCORE)


@pytest.fixture
def evidence(tmp_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Path]:
    cases = [{"id": str(i), "base_id": f"base{i}", "bucket": (90, 256, 512, 1024)[i // 6],
              "placement": ("before", "after", "between")[i % 3], "answer": "red",
              "gold_first_token_id": 0, "target_prefix_tokens": 90,
              "target_suffix_tokens": 5} for i in range(24)]
    rows = []
    for case_id, repeat, arm in SCORE.schedule(cases):
        case = cases[int(case_id)]
        # Native restores the strongest signal; local intervention improves over its control.
        strength = {"native": 3., "native_clone": 3., "mapped": 0.,
                    "fact_hybrid": 2., "nonfact_hybrid": 1.}[arm]
        logits = torch.tensor([strength, 0., 0., 0.])
        file = tmp_path / f"{case_id}-{repeat}-{arm}.pt"
        torch.save(logits, file)
        raw = file.read_bytes()
        rows.append({"case_id": case_id, "base_id": case["base_id"], "bucket": case["bucket"],
                     "placement": case["placement"], "repeat": repeat, "arm": arm,
                     "execution_id": file.stem, "generated_ids": [0], "generated_text": "red",
                     "terminated": True, "first_gold_token_id": 0,
                     "gold_first_token_nll": float(-logits.log_softmax(-1)[0]),
                     "prefix_tokens": 90, "suffix_tokens": 5,
                     "logits": {"path": file.name, "bytes": len(raw),
                                "sha256": hashlib.sha256(raw).hexdigest(),
                                "dtype": "torch.float32", "shape": [4]}})
    return cases, rows, tmp_path


def test_paired_effects_and_repeats_are_counted_as_24_bases(evidence: Any) -> None:
    cases, rows, output = evidence
    result = SCORE.score_rows(cases, rows, output, expected_vocab=4)
    assert result["numerical_validity_passed"]
    assert result["independent_bases"] == 24 and len(result["parity"]) == 168
    assert result["summaries"]["all"]["effects"]["nonfact_minus_fact"]["mean"] > 0
    assert result["summaries"]["512"]["effects"]["nonfact_minus_fact"]["cases"] == 6
    assert not result["quality_certified"] and not result["route_qualification"]


@pytest.mark.parametrize("change", ["missing", "duplicate", "reorder", "id"])
def test_reject_incomplete_or_ambiguous_coverage(evidence: Any, change: str) -> None:
    cases, rows, output = evidence
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows[1] = copy.deepcopy(rows[0])
    elif change == "reorder":
        rows[0], rows[1] = rows[1], rows[0]
    else:
        rows[1]["execution_id"] = rows[0]["execution_id"]
    with pytest.raises(ValueError, match="coverage/order/execution"):
        SCORE.score_rows(cases, rows, output, expected_vocab=4)


@pytest.mark.parametrize("change", ["bytes", "nll", "gold", "path", "vocab"])
def test_reject_tampered_evidence(evidence: Any, change: str) -> None:
    cases, rows, output = evidence
    if change == "bytes":
        rows[0]["logits"]["bytes"] += 1
    elif change == "nll":
        rows[0]["gold_first_token_nll"] += .01
    elif change == "gold":
        rows[0]["first_gold_token_id"] = 1
    elif change == "path":
        rows[0]["logits"]["path"] = "../escaped.pt"
    else:
        rows[0]["logits"]["shape"] = [3]
    with pytest.raises(ValueError):
        SCORE.score_rows(cases, rows, output, expected_vocab=4)


def test_parity_failure_is_retained_instead_of_dropping_cases(evidence: Any) -> None:
    cases, rows, output = evidence
    rows[0]["generated_ids"] = [1]
    result = SCORE.score_rows(cases, rows, output, expected_vocab=4)
    assert not result["numerical_validity_passed"] and len(result["per_case"]) == 24


def test_summary_retains_negative_and_zero_headroom() -> None:
    summary = SCORE.summarize([-2., 0., 1.])
    assert (summary["negative"], summary["zero"], summary["positive"]) == (1, 1, 1)
    assert summary["mean"] == pytest.approx(-1 / 3)
    assert summary == SCORE.summarize([-2., 0., 1.])
