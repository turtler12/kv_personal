import json
import sys
import types

import pytest

from kvt.task_eval import (
    ARMS,
    Prediction,
    choice_score,
    contains_score,
    evaluate,
    exact_match_score,
    gap_closed,
    grouped_bootstrap_ci,
    grouped_bootstrap_gap_closed_ci,
    load_python_scorer,
    paired_grouped_bootstrap_ci,
    validate_selection,
    write_report,
)


def _rows():
    return [
        {
            "id": f"item-{index:03d}",
            "group_id": f"doc-{index // 10}",
            "context": "context",
            "query": "query",
            "reference": "yes",
        }
        for index in range(100)
    ]


def test_builtin_scorers_cover_normalization_choices_and_partial_contains():
    assert exact_match_score({"reference": "  Café  AU  LAIT "}, "café au lait") == 1.0
    assert exact_match_score({"reference": ["one", "two"]}, " TWO ") == 1.0
    assert choice_score({"reference": "B"}, "The answer is (b).") == 1.0
    assert choice_score({"reference": "B"}, "I choose C") == 0.0
    assert contains_score({"required_facts": ["Paris", "Seine"]}, "Paris is lovely") == 0.5
    assert contains_score({"required": "foo"}, "before FOO after") == 1.0


def test_python_plugin_supports_colon_and_dot_paths(monkeypatch):
    module = types.ModuleType("example_task_plugin")
    module.score = lambda row, prediction: float(prediction == row["wanted"])
    monkeypatch.setitem(sys.modules, module.__name__, module)
    assert load_python_scorer("example_task_plugin:score")({"wanted": "ok"}, "ok") == 1.0
    assert load_python_scorer("example_task_plugin.score")({"wanted": "ok"}, "no") == 0.0
    with pytest.raises(ValueError, match="import path"):
        load_python_scorer("invalid")


def test_prediction_validates_arm_and_serializes():
    prediction = Prediction("item", "doc", "task_map", "answer", 1.0, 6)
    assert prediction.to_dict()["arm"] == "task_map"
    with pytest.raises(ValueError, match="unknown evaluation arm"):
        Prediction("item", "doc", "other", "answer", 1.0, 6)  # type: ignore[arg-type]


def test_selection_requires_exactly_100_unique_identified_rows():
    rows = _rows()
    assert len(validate_selection(rows)) == 100
    with pytest.raises(ValueError, match="requires n=100"):
        validate_selection(rows, n=99)
    with pytest.raises(ValueError, match="exactly 100"):
        validate_selection(rows[:-1])
    rows[-1] = dict(rows[-1], id=rows[0]["id"])
    with pytest.raises(ValueError, match="duplicate"):
        validate_selection(rows)


def test_grouped_bootstrap_is_deterministic_and_paired():
    groups = ["a", "a", "b", "b"]
    interval = grouped_bootstrap_ci([0.0, 0.0, 1.0, 1.0], groups, n_resamples=500, seed=4)
    repeat = grouped_bootstrap_ci([0.0, 0.0, 1.0, 1.0], groups, n_resamples=500, seed=4)
    assert interval == repeat
    assert interval.estimate == 0.5
    assert interval.lower == 0.0
    assert interval.upper == 1.0
    paired = paired_grouped_bootstrap_ci([1, 1, 0, 0], [0, 0, 0, 0], groups, n_resamples=500)
    assert paired.estimate == 0.5
    constant = paired_grouped_bootstrap_ci([1, 1, 1, 1], [0, 0, 0, 0], groups, n_resamples=100)
    assert (constant.lower, constant.estimate, constant.upper) == (1.0, 1.0, 1.0)


def test_gap_closed_handles_zero_negative_and_overachievement():
    assert gap_closed(0.6, 0.4, 0.8) == pytest.approx(0.5)
    assert gap_closed(1.0, 0.4, 0.8) == pytest.approx(1.5)
    assert gap_closed(0.3, 0.4, 0.8) == pytest.approx(-0.25)
    assert gap_closed(0.6, 0.8, 0.4) == pytest.approx(0.5)
    assert gap_closed(0.5, 0.5, 0.5) is None
    with pytest.raises(ValueError, match="finite"):
        gap_closed(float("nan"), 0.0, 1.0)


def test_grouped_gap_closed_ci_uses_paired_groups_and_zero_gap_is_unavailable():
    groups = ["a", "a", "b", "b"]
    interval = grouped_bootstrap_gap_closed_ci(
        [0.5, 0.5, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        groups,
        n_resamples=500,
    )
    assert interval is not None
    assert interval.estimate == pytest.approx(0.75)
    assert interval.lower <= interval.estimate <= interval.upper
    assert grouped_bootstrap_gap_closed_ci([1, 1], [0, 0], [0, 0], ["a", "b"], n_resamples=20) is None


def test_evaluator_runs_four_arms_records_failures_and_builds_reports(tmp_path):
    rows = _rows()

    def predict(row, arm):
        index = int(row["id"].split("-")[1])
        if arm == "small_native":
            return "yes" if index < 20 else "no"
        if arm == "generic_map":
            return "yes" if index < 40 else "no"
        if arm == "task_map":
            if index == 99:
                raise RuntimeError("synthetic failure")
            return "yes" if index < 60 else "no"
        return "yes" if index < 80 else "no"

    report = evaluate(rows, predict, n_resamples=300, metadata={"adapter": "demo"})
    assert len(report.predictions) == 400
    assert {prediction.arm for prediction in report.predictions} == set(ARMS)
    assert report.arms["small_native"]["score"]["estimate"] == pytest.approx(0.2)
    assert report.arms["task_map"]["score"]["estimate"] == pytest.approx(0.6)
    assert report.arms["task_map"]["failures"] == 1
    assert report.paired_deltas["task_map_minus_small_native"].estimate == pytest.approx(0.4)
    assert report.gap_closed is not None
    assert report.gap_closed.estimate == pytest.approx(2 / 3)

    json_path = tmp_path / "report.json"
    markdown_path = tmp_path / "report.md"
    write_report(report, json_path, markdown_path)
    payload = json.loads(json_path.read_text())
    markdown = markdown_path.read_text()
    assert payload["n"] == 100
    assert payload["metadata"] == {"adapter": "demo", "scoring": "exact_match"}
    assert len(payload["predictions"]) == 400
    assert "| `task_map` |" in markdown
    assert "document-grouped bootstrap" in markdown
    assert "Gap closed" in markdown


def test_evaluator_accepts_callable_python_scorer_and_non_string_output_is_failure():
    rows = _rows()

    def predict(row, arm):
        if arm == "generic_map" and row["id"] == "item-000":
            return None
        return "anything"

    report = evaluate(
        rows,
        predict,  # type: ignore[arg-type]
        scoring="python",
        plugin=lambda row, prediction: 0.25,
        n_resamples=20,
    )
    assert report.arms["small_native"]["score"]["estimate"] == 0.25
    assert report.arms["generic_map"]["failures"] == 1
    assert report.arms["generic_map"]["score"]["estimate"] == pytest.approx(0.2475)
