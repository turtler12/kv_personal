from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def load() -> Any:
    path = HERE / "compare_film.py"
    spec = importlib.util.spec_from_file_location("film_comparator", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(
    subject: Any, *, favored: str = "bypass"
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    cases = [
        {
            "id": f"case-{index:02d}",
            "article_sha256": f"{index + 1:064x}",
            "prefix_bucket": subject.BUCKETS[index // 16],
            "study_split": "training",
        }
        for index in range(32)
    ]
    if favored == "bypass":
        values = {subject.CONTROL: (0.10, 0.02), subject.BYPASS: (0.07, 0.01)}
    elif favored == "control":
        values = {subject.CONTROL: (0.07, 0.01), subject.BYPASS: (0.10, 0.02)}
    else:
        values = {subject.CONTROL: (0.10, 0.01), subject.BYPASS: (0.095, 0.01)}
    rows: dict[str, list[dict[str, Any]]] = {}
    for condition in subject.CONDITIONS:
        kl, nll = values[condition]
        rows[condition] = []
        for case in cases:
            arms = {
                name: {
                    "film_condition": condition,
                    "kl": kl if name == "mapped_correct_source" else kl + 0.5,
                    "nll_delta": nll if name == "mapped_correct_source" else nll + 0.5,
                    "evidence": {"purpose": name},
                }
                for name in subject.ARMS
            }
            rows[condition].append(
                {
                    "case_id": case["id"],
                    "article_sha256": case["article_sha256"],
                    "bucket": case["prefix_bucket"],
                    "condition": condition,
                    "parity": {"passed": True},
                    "arms": arms,
                    **subject.FLAGS,
                }
            )
    return rows, cases


@pytest.mark.parametrize(
    ("favored", "classification"),
    (
        ("bypass", "FILM_BLOCK_BYPASS_DIRECTIONALLY_FAVORED_ON_TRAIN"),
        ("control", "LEARNED_FILM_BLOCK_DIRECTIONALLY_FAVORED_ON_TRAIN"),
        ("neither", "FILM_BLOCK_DIRECTIONAL_EVIDENCE_INCONCLUSIVE"),
    ),
)
def test_exact_symmetric_directional_gate(favored: str, classification: str) -> None:
    subject = load()
    rows, cases = fixture(subject, favored=favored)
    result = subject.summarize(rows, cases)
    assert result["classification"] == classification
    assert result["cases"] == 32 and result["condition_rows"] == 64
    assert result["quality_claimed"] is False
    assert result["mechanism_identified"] is False
    assert all(result[key] is False for key in subject.FLAGS)


def test_nan_metric_is_rejected() -> None:
    subject = load()
    rows, cases = fixture(subject)
    rows[subject.BYPASS][0]["arms"]["mapped_correct_source"]["kl"] = math.nan
    with pytest.raises(subject.ComparisonError, match="finite scalar"):
        subject.summarize(rows, cases)


@pytest.mark.parametrize("metric", ("kl", "nll_delta"))
def test_source_control_failure_stops_classification(metric: str) -> None:
    subject = load()
    rows, cases = fixture(subject)
    mapped = rows[subject.BYPASS][0]["arms"]["mapped_correct_source"]
    for name in subject.SOURCE_CONTROLS:
        rows[subject.BYPASS][0]["arms"][name][metric] = mapped[metric] - 0.01
    with pytest.raises(subject.ComparisonError, match="source controls failed"):
        subject.summarize(rows, cases)


def test_changed_case_or_bucket_count_is_rejected() -> None:
    subject = load()
    rows, cases = fixture(subject)
    with pytest.raises(subject.ComparisonError, match="case inventory"):
        subject.summarize(rows, cases[:-1])
    cases[0]["prefix_bucket"] = subject.BUCKETS[1]
    with pytest.raises(subject.ComparisonError, match="case inventory"):
        subject.summarize(rows, cases)


@pytest.mark.parametrize("failure", ("condition", "control", "parity", "extra"))
def test_condition_control_and_parity_proofs_fail_closed(failure: str) -> None:
    subject = load()
    rows, cases = fixture(subject)
    row = rows[subject.BYPASS][0]
    if failure == "condition":
        row["arms"]["mapped_correct_source"]["film_condition"] = subject.CONTROL
        message = "inconsistent FiLM condition"
    elif failure == "control":
        del row["arms"]["physical_source_zero"]
        message = "condition row or parity"
    elif failure == "parity":
        row["parity"]["passed"] = False
        message = "condition row or parity"
    else:
        row["unexpected"] = False
        message = "condition row or parity"
    with pytest.raises(subject.ComparisonError, match=message):
        subject.summarize(rows, cases)
