"""Tests for the cross-family prefill held-out acceptance gate."""

from __future__ import annotations

import json
from typing import cast

from router.research.real_kv_transfer.cross_family_acceptance import (
    ARMS,
    build_acceptance_report,
    main,
)


def _rows(count: int = 48) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for case_index in range(count):
        for arm in ARMS:
            counterfactual = arm in {"wrong_source", "wrong_native"}
            answer = "blue" if counterfactual or arm in {"zero", "no_context"} else "red"
            target_input = 3
            if arm in {"native", "wrong_native"}:
                target_input = 21
            row = {
                "case": f"heldout-{case_index}",
                "arm": arm,
                "answer": answer,
                "gold": "red",
                "correct": answer == "red",
                "counterfactual_correct": answer == "blue",
                "counterfactual_gold": "blue",
                "terminated": True,
                "ttft_ms": 10.0 if arm == "native" else 5.0,
                "total_ms": 20.0,
                "prepare_ms": 2.0,
                "source_tokens": 20 if arm in {"mapped", "wrong_source", "zero"} else 0,
                "target_prefix_tokens": 18,
                "target_input_tokens": target_input,
                "target_context_prefilled": arm in {"native", "split_native", "wrong_native"},
                "target_forward_lengths": [target_input, 1, 1],
            }
            rows.append(row)
    return rows


def _gate(report, name: str):
    return next(gate for gate in report["gates"] if gate["name"] == name)


def test_success_recomputes_scores_and_reports_paired_timing() -> None:
    report = build_acceptance_report(_rows())
    assert report["outcome"] == "pass"
    assert report["passed"] is True
    assert all(gate["passed"] for gate in report["gates"])
    timing = report["summary"]["timing"]
    assert timing["paired_native_over_mapped_ttft_ratio_median"] == 2.0
    assert timing["acceleration_observed"] is True
    assert report["scope"]["pilot_only"] is True


def test_complete_but_failed_controls_are_rejected() -> None:
    rows = _rows()
    for row in rows:
        if row["arm"] == "wrong_source":
            row["answer"] = "red"
            row["correct"] = True
            row["counterfactual_correct"] = False
    report = build_acceptance_report(rows)
    assert report["outcome"] == "fail"
    assert _gate(report, "wrong_source_original_ceiling")["passed"] is False
    assert _gate(report, "wrong_source_counterfactual_accuracy")["passed"] is False


def test_incomplete_or_duplicate_case_is_invalid() -> None:
    incomplete = _rows()
    incomplete.pop()
    report = build_acceptance_report(incomplete)
    assert report["outcome"] == "invalid_experiment"
    assert any("arm set differs" in error for error in report["validation_errors"])

    duplicate = _rows()
    duplicate.append(dict(duplicate[0]))
    report = build_acceptance_report(duplicate)
    assert report["outcome"] == "invalid_experiment"
    assert any("duplicate row" in error for error in report["validation_errors"])


def test_claimed_correctness_booleans_are_not_trusted() -> None:
    rows = _rows()
    for row in rows:
        row["correct"] = not row["correct"]
        row["counterfactual_correct"] = not row["counterfactual_correct"]
    report = build_acceptance_report(rows)
    assert report["outcome"] == "pass"
    assert report["summary"]["accuracy"]["mapped"] == 1.0
    assert report["summary"]["counterfactual_accuracy"]["wrong_source"] == 1.0


def test_empty_answer_is_valid_failed_model_output() -> None:
    rows = _rows()
    zero = next(row for row in rows if row["arm"] == "zero")
    zero["answer"] = ""
    zero["correct"] = False
    zero["counterfactual_correct"] = False
    report = build_acceptance_report(rows)
    assert report["outcome"] == "pass"
    assert report["summary"]["accuracy"]["zero"] == 0.0


def test_mapped_forward_lengths_and_context_flag_are_gated() -> None:
    rows = _rows()
    mapped = next(row for row in rows if row["arm"] == "mapped")
    mapped["target_forward_lengths"] = [cast(int, mapped["target_input_tokens"]) + 1, 2]
    mapped["target_context_prefilled"] = True
    report = build_acceptance_report(rows)
    assert report["outcome"] == "fail"
    assert _gate(report, "mapped_no_target_context_prefill")["passed"] is False


def test_counterfactual_geometry_drift_is_gated() -> None:
    rows = _rows()
    wrong_source = next(row for row in rows if row["arm"] == "wrong_source")
    wrong_source["source_tokens"] = cast(int, wrong_source["source_tokens"]) + 1
    report = build_acceptance_report(rows)
    assert report["outcome"] == "fail"
    assert _gate(report, "counterfactual_cache_geometry")["passed"] is False


def test_unterminated_answers_fail_independent_correctness() -> None:
    rows = _rows()
    for row in rows:
        if row["arm"] == "mapped":
            row["terminated"] = False
            row["correct"] = True
    report = build_acceptance_report(rows)
    assert report["outcome"] == "fail"
    assert report["summary"]["accuracy"]["mapped"] == 0.0
    assert _gate(report, "mapped_accuracy")["passed"] is False


def test_timing_ratio_at_or_below_one_never_claims_acceleration() -> None:
    rows = _rows()
    for row in rows:
        if row["arm"] == "mapped":
            row["ttft_ms"] = 12.0
    report = build_acceptance_report(rows)
    timing = report["summary"]["timing"]
    assert timing["paired_native_over_mapped_ttft_ratio_median"] < 1.0
    assert timing["acceleration_observed"] is False
    assert timing["interpretation"].startswith("No acceleration")


def test_cli_writes_json_and_markdown_and_rejects_truncated_jsonl(tmp_path) -> None:
    rows_path = tmp_path / "heldout-rows.jsonl"
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in _rows()))
    (tmp_path / "config.json").write_text(json.dumps({"test_count": 48}) + "\n")
    (tmp_path / "test-cases.json").write_text(
        json.dumps(
            [
                {"id": f"heldout-{index}", "answer": "red", "wrong_answer": "blue"}
                for index in range(48)
            ]
        )
        + "\n"
    )
    assert main(["--run-dir", str(tmp_path)]) == 0
    acceptance = json.loads((tmp_path / "acceptance.json").read_text())
    assert acceptance["passed"] is True
    assert set(acceptance["provenance"]) == {
        "heldout_rows_sha256",
        "config_sha256",
        "test_cases_sha256",
        "acceptance_helper_sha256",
    }
    markdown = (tmp_path / "acceptance-report.md").read_text()
    assert "pilot only" in markdown
    assert "Median paired native/mapped TTFT ratio" in markdown

    rows_path.write_text('{"case": "truncated"')
    assert main([str(tmp_path)]) == 1
    invalid = json.loads((tmp_path / "acceptance.json").read_text())
    assert invalid["outcome"] == "invalid_experiment"
    assert "invalid JSON" in invalid["validation_errors"][0]


def test_cli_fails_closed_on_missing_or_mismatched_frozen_manifests(tmp_path) -> None:
    rows_path = tmp_path / "heldout-rows.jsonl"
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in _rows()))
    assert main([str(tmp_path)]) == 1
    missing = json.loads((tmp_path / "acceptance.json").read_text())
    assert "missing required run artifacts" in missing["validation_errors"][0]

    (tmp_path / "config.json").write_text(json.dumps({"test_count": 48}))
    cases = [
        {"id": f"heldout-{index}", "answer": "red", "wrong_answer": "blue"}
        for index in range(48)
    ]
    cases[0]["answer"] = "green"
    (tmp_path / "test-cases.json").write_text(json.dumps(cases))
    assert main([str(tmp_path)]) == 1
    mismatch = json.loads((tmp_path / "acceptance.json").read_text())
    assert "gold differs from frozen test case" in mismatch["validation_errors"][0]
