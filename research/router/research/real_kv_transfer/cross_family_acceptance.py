"""Fail-closed acceptance report for the cross-family prefill pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "cross-family-prefill-acceptance/v1"
ARMS = (
    "native",
    "split_native",
    "mapped",
    "wrong_source",
    "wrong_native",
    "zero",
    "no_context",
)
REQUIRED_FIELDS = {
    "case",
    "arm",
    "answer",
    "gold",
    "correct",
    "counterfactual_correct",
    "counterfactual_gold",
    "terminated",
    "ttft_ms",
    "total_ms",
    "prepare_ms",
    "source_tokens",
    "target_prefix_tokens",
    "target_input_tokens",
    "target_context_prefilled",
    "target_forward_lengths",
}


def load_rows(path: Path) -> list[dict[str, Any]]:
    """Read JSONL rows, rejecting malformed or non-object records."""
    rows: list[dict[str, Any]] = []
    try:
        lines = path.read_text().splitlines()
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on line {line_number}: {exc.msg}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"line {line_number} must contain a JSON object")
        rows.append(row)
    return rows


def _normalized_answer(value: str) -> str:
    return value.lower().strip().strip(". !\n")


def _independent_correct(row: dict[str, Any], *, counterfactual: bool = False) -> bool:
    gold_field = "counterfactual_gold" if counterfactual else "gold"
    return bool(row["terminated"]) and _normalized_answer(row["answer"]) == _normalized_answer(
        row[gold_field]
    )


def _validate_row(row: dict[str, Any], index: int) -> list[str]:
    errors: list[str] = []
    missing = sorted(REQUIRED_FIELDS - row.keys())
    if missing:
        return [f"row {index} missing required fields: {', '.join(missing)}"]
    if not isinstance(row["case"], str) or not row["case"]:
        errors.append(f"row {index} case must be a non-empty string")
    if row["arm"] not in ARMS:
        errors.append(f"row {index} has unknown arm {row['arm']!r}")
    if not isinstance(row["answer"], str):
        errors.append(f"row {index} answer must be a string")
    for field in ("gold", "counterfactual_gold"):
        if not isinstance(row[field], str) or not row[field].strip():
            errors.append(f"row {index} {field} must be a non-empty string")
    for field in ("correct", "counterfactual_correct", "terminated", "target_context_prefilled"):
        if not isinstance(row[field], bool):
            errors.append(f"row {index} {field} must be boolean")
    for field in ("ttft_ms", "total_ms", "prepare_ms"):
        value = row[field]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            errors.append(f"row {index} {field} must be a finite non-negative number")
    for field in ("source_tokens", "target_prefix_tokens", "target_input_tokens"):
        value = row[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            errors.append(f"row {index} {field} must be a non-negative integer")
    lengths = row["target_forward_lengths"]
    if not isinstance(lengths, list) or not lengths:
        errors.append(f"row {index} target_forward_lengths must be a non-empty list")
    elif any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in lengths):
        errors.append(f"row {index} target_forward_lengths must contain positive integers")
    return errors


def _invalid_report(errors: Sequence[str], *, case_count: int = 0) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "scope": {
            "pilot_only": True,
            "statement": (
                "Eight-record synthetic recall pilot only; this is not evidence for "
                "arbitrary language transfer, larger receivers, or acceleration."
            ),
        },
        "outcome": "invalid_experiment",
        "passed": False,
        "case_count": case_count,
        "validation_errors": list(errors),
        "gates": [],
        "summary": {},
    }


def _gate(name: str, passed: bool, observed: Any, requirement: str) -> dict[str, Any]:
    return {
        "name": name,
        "passed": bool(passed),
        "observed": observed,
        "requirement": requirement,
    }


def build_acceptance_report(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Validate held-out rows and evaluate the frozen pilot gates."""
    errors: list[str] = []
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            errors.append(f"row {index} must be an object")
            continue
        row_errors = _validate_row(row, index)
        errors.extend(row_errors)
        if row_errors or row.get("arm") not in ARMS or not isinstance(row.get("case"), str):
            continue
        case_id = row["case"]
        arm = row["arm"]
        if arm in grouped[case_id]:
            errors.append(f"duplicate row for case {case_id!r}, arm {arm!r}")
        else:
            grouped[case_id][arm] = row

    expected: set[str] = set(ARMS)
    for case_id, arms in sorted(grouped.items()):
        actual = set(arms)
        if actual != expected:
            errors.append(
                f"case {case_id!r} arm set differs: missing={sorted(expected - actual)}, "
                f"extra={sorted(actual - expected)}"
            )
            continue
        golds = {arms[arm]["gold"] for arm in ARMS}
        counterfactual_golds = {arms[arm]["counterfactual_gold"] for arm in ARMS}
        if len(golds) != 1:
            errors.append(f"case {case_id!r} has inconsistent gold values")
        if len(counterfactual_golds) != 1:
            errors.append(f"case {case_id!r} has inconsistent counterfactual gold values")
        if golds == counterfactual_golds:
            errors.append(f"case {case_id!r} original and counterfactual gold must differ")

    if len(grouped) < 48:
        errors.append(f"held-out case count is {len(grouped)}; at least 48 are required")
    if errors:
        return _invalid_report(errors, case_count=len(grouped))

    by_arm = {arm: [grouped[case_id][arm] for case_id in sorted(grouped)] for arm in ARMS}

    def accuracy(arm: str, *, counterfactual: bool = False) -> float:
        return statistics.mean(
            _independent_correct(row, counterfactual=counterfactual) for row in by_arm[arm]
        )

    accuracies = {arm: accuracy(arm) for arm in ARMS}
    counterfactual_accuracies = {arm: accuracy(arm, counterfactual=True) for arm in ARMS}
    native_accuracy = accuracies["native"]
    mapped_accuracy = accuracies["mapped"]

    split_matches = all(
        native["answer"] == split["answer"]
        and native["terminated"] == split["terminated"]
        for native, split in zip(by_arm["native"], by_arm["split_native"], strict=True)
    )
    mapped_no_prefill = all(
        not row["target_context_prefilled"]
        and row["target_forward_lengths"][0] == row["target_input_tokens"]
        and all(length == 1 for length in row["target_forward_lengths"][1:])
        for row in by_arm["mapped"]
    )
    geometry_matches = all(
        mapped["source_tokens"] == wrong["source_tokens"]
        and mapped["target_prefix_tokens"] == wrong["target_prefix_tokens"]
        and mapped["target_input_tokens"] == wrong["target_input_tokens"]
        for mapped, wrong in zip(by_arm["mapped"], by_arm["wrong_source"], strict=True)
    )

    gates = [
        _gate("heldout_case_count", len(grouped) >= 48, len(grouped), ">= 48"),
        _gate("native_accuracy", native_accuracy >= 0.95, native_accuracy, ">= 0.95"),
        _gate("mapped_accuracy", mapped_accuracy >= 0.90, mapped_accuracy, ">= 0.90"),
        _gate(
            "mapped_native_deficit",
            native_accuracy - mapped_accuracy <= 0.05 + 1e-12,
            native_accuracy - mapped_accuracy,
            "native - mapped <= 0.05",
        ),
        _gate("split_native_answer_match", split_matches, split_matches, "all cases match native"),
        _gate(
            "mapped_no_target_context_prefill",
            mapped_no_prefill,
            mapped_no_prefill,
            "first forward equals target_input_tokens, later forwards equal 1, prefilled=false",
        ),
        _gate(
            "counterfactual_cache_geometry",
            geometry_matches,
            geometry_matches,
            "mapped and wrong_source source/target cache geometry is identical",
        ),
        _gate("no_context_ceiling", accuracies["no_context"] <= 0.35, accuracies["no_context"], "<= 0.35"),
        _gate("zero_cache_ceiling", accuracies["zero"] <= 0.35, accuracies["zero"], "<= 0.35"),
        _gate("wrong_source_original_ceiling", accuracies["wrong_source"] <= 0.35, accuracies["wrong_source"], "<= 0.35"),
        _gate(
            "wrong_source_counterfactual_accuracy",
            counterfactual_accuracies["wrong_source"] >= 0.80,
            counterfactual_accuracies["wrong_source"],
            ">= 0.80",
        ),
        _gate(
            "wrong_native_counterfactual_accuracy",
            counterfactual_accuracies["wrong_native"] >= 0.95,
            counterfactual_accuracies["wrong_native"],
            ">= 0.95",
        ),
    ]

    timing_by_arm = {
        arm: {
            "median_ttft_ms": statistics.median(row["ttft_ms"] for row in by_arm[arm]),
            "median_total_ms": statistics.median(row["total_ms"] for row in by_arm[arm]),
            "median_prepare_ms": statistics.median(row["prepare_ms"] for row in by_arm[arm]),
        }
        for arm in ARMS
    }
    ratios = [
        native["ttft_ms"] / mapped["ttft_ms"]
        for native, mapped in zip(by_arm["native"], by_arm["mapped"], strict=True)
        if mapped["ttft_ms"] > 0
    ]
    median_ratio = statistics.median(ratios) if ratios else None
    acceleration_observed = median_ratio is not None and median_ratio > 1.0
    timing = {
        "by_arm": timing_by_arm,
        "paired_native_over_mapped_ttft_ratio_median": median_ratio,
        "acceleration_observed": acceleration_observed,
        "interpretation": (
            "Mapped TTFT was lower than native in the paired pilot measurements; "
            "this is not evidence for larger-model acceleration."
            if acceleration_observed
            else "No acceleration was observed in the paired pilot TTFT measurements."
        ),
    }
    passed = all(gate["passed"] for gate in gates)
    return {
        "schema_version": SCHEMA_VERSION,
        "scope": {
            "pilot_only": True,
            "statement": (
                "Eight-record synthetic recall pilot only; this is not evidence for "
                "arbitrary language transfer, larger receivers, or acceleration."
            ),
        },
        "outcome": "pass" if passed else "fail",
        "passed": passed,
        "case_count": len(grouped),
        "validation_errors": [],
        "gates": gates,
        "summary": {
            "accuracy": accuracies,
            "counterfactual_accuracy": counterfactual_accuracies,
            "timing": timing,
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render a concise human-readable companion to the JSON verdict."""
    lines = [
        "# Cross-family prefill acceptance",
        "",
        f"Outcome: **{report['outcome']}**",
        "",
        f"Scope: {report['scope']['statement']}",
        "",
        f"Held-out cases: {report['case_count']}",
        "",
    ]
    if report["validation_errors"]:
        lines.append("## Validation errors")
        lines.append("")
        lines.extend(f"- {error}" for error in report["validation_errors"])
        lines.append("")
        return "\n".join(lines)

    lines.extend(("## Gates", ""))
    for gate in report["gates"]:
        mark = "PASS" if gate["passed"] else "FAIL"
        lines.append(
            f"- {mark}: `{gate['name']}` = {gate['observed']} ({gate['requirement']})"
        )
    accuracy = report["summary"]["accuracy"]
    counterfactual = report["summary"]["counterfactual_accuracy"]
    timing = report["summary"]["timing"]
    lines.extend(("", "## Measured pilot results", ""))
    lines.append(
        f"- Accuracy: native={accuracy['native']:.3f}, mapped={accuracy['mapped']:.3f}, "
        f"no_context={accuracy['no_context']:.3f}, zero={accuracy['zero']:.3f}."
    )
    lines.append(
        f"- Counterfactual accuracy: wrong_source={counterfactual['wrong_source']:.3f}, "
        f"wrong_native={counterfactual['wrong_native']:.3f}."
    )
    ratio = timing["paired_native_over_mapped_ttft_ratio_median"]
    ratio_text = "unavailable" if ratio is None else f"{ratio:.3f}"
    lines.append(f"- Median paired native/mapped TTFT ratio: {ratio_text}.")
    lines.append(f"- {timing['interpretation']}")
    lines.append("")
    return "\n".join(lines)


def _write_outputs(run_dir: Path, report: dict[str, Any]) -> None:
    (run_dir / "acceptance.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (run_dir / "acceptance-report.md").write_text(render_markdown(report))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_cli_manifests(
    run_dir: Path, rows: Sequence[dict[str, Any]]
) -> dict[str, str]:
    """Validate frozen test manifests and return their artifact hashes."""
    rows_path = run_dir / "heldout-rows.jsonl"
    config_path = run_dir / "config.json"
    cases_path = run_dir / "test-cases.json"
    missing = [path.name for path in (rows_path, config_path, cases_path) if not path.is_file()]
    if missing:
        raise ValueError(f"missing required run artifacts: {', '.join(missing)}")
    try:
        config = json.loads(config_path.read_text())
        cases = json.loads(cases_path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid manifest JSON: {exc.msg}") from exc
    if not isinstance(config, dict):
        raise ValueError("config.json must contain an object")
    test_count = config.get("test_count")
    if isinstance(test_count, bool) or not isinstance(test_count, int) or test_count <= 0:
        raise ValueError("config.json test_count must be a positive integer")
    if not isinstance(cases, list):
        raise ValueError("test-cases.json must contain a list")
    if len(cases) != test_count:
        raise ValueError(
            f"test-cases.json contains {len(cases)} cases but config test_count is {test_count}"
        )

    expected: dict[str, tuple[str, str]] = {}
    for index, case in enumerate(cases, 1):
        if not isinstance(case, dict):
            raise ValueError(f"test-cases.json case {index} must be an object")
        case_id = case.get("id")
        gold = case.get("answer")
        counterfactual_gold = case.get("wrong_answer")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"test-cases.json case {index} has invalid id")
        if not isinstance(gold, str) or not gold.strip():
            raise ValueError(f"test-cases.json case {index} has invalid answer")
        if not isinstance(counterfactual_gold, str) or not counterfactual_gold.strip():
            raise ValueError(f"test-cases.json case {index} has invalid wrong_answer")
        if case_id in expected:
            raise ValueError(f"test-cases.json contains duplicate id {case_id!r}")
        expected[case_id] = (gold, counterfactual_gold)

    row_case_ids: set[str] = set()
    for row in rows:
        row_case_id = row.get("case")
        if isinstance(row_case_id, str):
            row_case_ids.add(row_case_id)
    if row_case_ids != set(expected):
        raise ValueError(
            "heldout row case ids do not exactly match test-cases.json: "
            f"missing={sorted(set(expected) - row_case_ids)}, "
            f"extra={sorted(row_case_ids - set(expected))}"
        )
    for index, row in enumerate(rows, 1):
        case_id = row.get("case")
        if not isinstance(case_id, str) or case_id not in expected:
            continue
        gold, counterfactual_gold = expected[case_id]
        if row.get("gold") != gold:
            raise ValueError(f"row {index} gold differs from frozen test case {case_id!r}")
        if row.get("counterfactual_gold") != counterfactual_gold:
            raise ValueError(
                f"row {index} counterfactual_gold differs from frozen test case {case_id!r}"
            )

    return {
        "heldout_rows_sha256": _sha256(rows_path),
        "config_sha256": _sha256(config_path),
        "test_cases_sha256": _sha256(cases_path),
        "acceptance_helper_sha256": _sha256(Path(__file__)),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", type=Path)
    parser.add_argument("--run-dir", dest="run_dir_option", type=Path)
    args = parser.parse_args(argv)
    if args.run_dir is not None and args.run_dir_option is not None:
        parser.error("provide run_dir either positionally or through --run-dir, not both")
    run_dir = args.run_dir_option or args.run_dir
    if run_dir is None:
        parser.error("run_dir is required")
    provenance: dict[str, str] = {}
    try:
        rows = load_rows(run_dir / "heldout-rows.jsonl")
        provenance = _load_cli_manifests(run_dir, rows)
        report = build_acceptance_report(rows)
    except ValueError as exc:
        report = _invalid_report([str(exc)])
    report["provenance"] = provenance
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_outputs(run_dir, report)
    print(json.dumps({"outcome": report["outcome"], "passed": report["passed"]}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_acceptance_report", "load_rows", "main", "render_markdown"]
