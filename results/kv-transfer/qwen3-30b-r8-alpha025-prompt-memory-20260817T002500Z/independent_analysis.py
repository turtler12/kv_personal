#!/usr/bin/env python3
"""Independently validate and analyze the 30B learned-KV functional run.

This script deliberately imports no project scorer. It reproduces strict task
scores, exploratory answer-evidence scores, and native-trajectory agreement
directly from the frozen cases and raw result rows.
"""

from __future__ import annotations

import collections
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
CASES_PATH = REPO / "benchmarks/kv_transfer_functional_v1/cases.jsonl"
VARIANTS = ("target_native", "direct", "mapped", "ridge_nn", "no_context")
EXPECTED_MAPPER_SHA256 = "4dc482e7d0be2d1287407436b521798983567b2ce2230aa24c5cf5a4367eb51b"
EXPECTED_CHECKPOINT_SHA256 = "132c367c1127f15036bfa68f79e925ee485a9d6351713a7c269f47e4b25a1312"
EXPECTED_CHECKPOINT_STEP = 70
EXPECTED_RESIDUAL_SCALE = 0.25


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def normalize(text: str, *, case_sensitive: bool = False, unwrap_quotes: bool = False) -> str:
    value = re.sub(r"\s+", " ", text.strip())
    if unwrap_quotes and len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"`":
        value = value[1:-1].strip()
    return value if case_sensitive else value.casefold()


def score(case: dict[str, Any], response: str, *, evidence: bool) -> float:
    scorer = case["scorer"]
    case_sensitive = bool(scorer.get("case_sensitive", False))
    actual = normalize(response, case_sensitive=case_sensitive, unwrap_quotes=not evidence)
    if scorer["type"] == "exact":
        expected = normalize(
            scorer["expected"], case_sensitive=case_sensitive, unwrap_quotes=not evidence
        )
        return float(expected in actual) if evidence else float(expected == actual)
    hits = sum(
        any(
            normalize(term, case_sensitive=case_sensitive, unwrap_quotes=not evidence) in actual
            for term in group
        )
        for group in scorer["groups"]
    )
    return hits / len(scorer["groups"])


def continuation_agreement(reference: list[int], candidate: list[int]) -> float:
    assert reference
    return sum(
        index < len(candidate) and candidate[index] == token
        for index, token in enumerate(reference)
    ) / len(reference)


def mean(values: list[float | bool]) -> float:
    return statistics.fmean(values)


def paired(differences: list[float]) -> dict[str, Any]:
    average = mean(differences)
    standard_error = statistics.stdev(differences) / math.sqrt(len(differences))
    return {
        "mean_delta": average,
        "standard_error": standard_error,
        "normal_ci95": [average - 1.96 * standard_error, average + 1.96 * standard_error],
        "wins": sum(value > 0 for value in differences),
        "losses": sum(value < 0 for value in differences),
        "ties": sum(value == 0 for value in differences),
    }


def summarize(
    cases: list[dict[str, Any]],
    by_key: dict[tuple[str, str], dict[str, Any]],
    variant: str,
) -> dict[str, Any]:
    strict = [score(case, by_key[(case["id"], variant)]["response"], evidence=False) for case in cases]
    evidence = [score(case, by_key[(case["id"], variant)]["response"], evidence=True) for case in cases]
    result: dict[str, Any] = {
        "n": len(cases),
        "strict_mean_score": mean(strict),
        "strict_pass_rate": mean([value >= float(case["scorer"].get("pass_threshold", 1.0)) for case, value in zip(cases, strict, strict=True)]),
        "evidence_mean": mean(evidence),
        "evidence_complete_rate": mean([value == 1.0 for value in evidence]),
        "generation_truncation_rate": mean([by_key[(case["id"], variant)]["generation_truncated"] for case in cases]),
        "by_category": {},
    }
    for category in sorted({case["category"] for case in cases}):
        indices = [index for index, case in enumerate(cases) if case["category"] == category]
        result["by_category"][category] = {
            "n": len(indices),
            "strict_mean_score": mean([strict[index] for index in indices]),
            "evidence_mean": mean([evidence[index] for index in indices]),
            "evidence_complete_rate": mean([evidence[index] == 1.0 for index in indices]),
        }
    if variant != "target_native":
        first_token = []
        continuation = []
        exact_response = []
        for case in cases:
            native = by_key[(case["id"], "target_native")]
            candidate = by_key[(case["id"], variant)]
            first_token.append(candidate["first_token_id"] == native["first_token_id"])
            continuation.append(
                continuation_agreement(
                    native["continuation_token_ids"], candidate["continuation_token_ids"]
                )
            )
            exact_response.append(normalize(candidate["response"]) == normalize(native["response"]))
        result.update(
            {
                "first_token_native_agreement": mean(first_token),
                "continuation_native_agreement": mean(continuation),
                "exact_response_native_agreement": mean(exact_response),
            }
        )
    return result


def compare(
    cases: list[dict[str, Any]],
    by_key: dict[tuple[str, str], dict[str, Any]],
    candidate: str,
    reference: str,
) -> dict[str, Any]:
    per_case = []
    for case in cases:
        candidate_row = by_key[(case["id"], candidate)]
        reference_row = by_key[(case["id"], reference)]
        per_case.append(
            {
                "case_id": case["id"],
                "category": case["category"],
                "strict_delta": score(case, candidate_row["response"], evidence=False)
                - score(case, reference_row["response"], evidence=False),
                "evidence_delta": score(case, candidate_row["response"], evidence=True)
                - score(case, reference_row["response"], evidence=True),
            }
        )
    return {
        "candidate": candidate,
        "reference": reference,
        "strict_score": paired([row["strict_delta"] for row in per_case]),
        "evidence_score": paired([row["evidence_delta"] for row in per_case]),
        "changed_cases": [
            row for row in per_case if row["strict_delta"] != 0 or row["evidence_delta"] != 0
        ],
    }


def main() -> None:
    cases = read_jsonl(CASES_PATH)
    rows = read_jsonl(ROOT / "functional-results.jsonl")
    by_key = {(row["case_id"], row["variant"]): row for row in rows}

    assert len(cases) == 40
    assert len(rows) == len(by_key) == 200
    assert collections.Counter(row["variant"] for row in rows) == collections.Counter(
        {variant: 40 for variant in VARIANTS}
    )
    assert set(by_key) == {(case["id"], variant) for case in cases for variant in VARIANTS}
    assert {row["mapper_sha256"] for row in rows} == {EXPECTED_MAPPER_SHA256}
    assert {row["residual_checkpoint_sha256"] for row in rows} == {
        EXPECTED_CHECKPOINT_SHA256
    }
    assert {row["residual_checkpoint_step"] for row in rows} == {EXPECTED_CHECKPOINT_STEP}
    assert {row["residual_scale"] for row in rows} == {EXPECTED_RESIDUAL_SCALE}
    for case in cases:
        native = by_key[(case["id"], "target_native")]
        for variant in VARIANTS:
            row = by_key[(case["id"], variant)]
            assert row["prefix_token_sha256"] == native["prefix_token_sha256"]
            assert row["probe_token_sha256"] == native["probe_token_sha256"]

    metrics = {variant: summarize(cases, by_key, variant) for variant in VARIANTS}
    native = metrics["target_native"]
    floor = metrics["no_context"]
    for variant in ("direct", "mapped", "ridge_nn"):
        metrics[variant]["floor_normalized_mean_evidence_retention"] = (
            metrics[variant]["evidence_mean"] - floor["evidence_mean"]
        ) / (native["evidence_mean"] - floor["evidence_mean"])
        metrics[variant]["floor_normalized_complete_evidence_retention"] = (
            metrics[variant]["evidence_complete_rate"] - floor["evidence_complete_rate"]
        ) / (native["evidence_complete_rate"] - floor["evidence_complete_rate"])

    evidence_report = json.loads((ROOT / "answer-evidence-report.json").read_text())
    for variant in VARIANTS:
        official = evidence_report["variants"][variant]
        assert math.isclose(metrics[variant]["evidence_mean"], official["mean_evidence_score"])
        assert math.isclose(
            metrics[variant]["evidence_complete_rate"], official["complete_evidence_rate"]
        )
        for category, values in metrics[variant]["by_category"].items():
            official_category = official["by_category"][category]
            assert math.isclose(
                values["evidence_mean"], official_category["mean_evidence_score"]
            )
            assert math.isclose(
                values["evidence_complete_rate"],
                official_category["complete_evidence_rate"],
            )

    report = json.loads((ROOT / "functional-report.json").read_text())
    report_recheck = json.loads((ROOT / "functional-report-recheck.json").read_text())
    assert report == report_recheck
    for variant in VARIANTS:
        quality = report["task_quality"][variant]["overall"]
        assert math.isclose(metrics[variant]["strict_mean_score"], quality["mean_score"])
        assert math.isclose(metrics[variant]["strict_pass_rate"], quality["pass_rate"])
        assert math.isclose(
            metrics[variant]["generation_truncation_rate"],
            quality["generation_truncation_rate"],
        )
        if variant != "target_native":
            fidelity = report["native_cache_fidelity"][variant]
            assert math.isclose(
                metrics[variant]["first_token_native_agreement"],
                fidelity["native_first_token_agreement"]["rate"],
            )
            assert math.isclose(
                metrics[variant]["continuation_native_agreement"],
                fidelity["native_continuation_token_agreement_mean"],
            )
            assert math.isclose(
                metrics[variant]["exact_response_native_agreement"],
                fidelity["native_response_exact_agreement"]["rate"],
            )

    output = {
        "schema_version": "kv-transfer-30b-functional-independent-analysis/v1",
        "status": "PASS",
        "metrics": metrics,
        "ridge_nn_vs_target_native": compare(cases, by_key, "ridge_nn", "target_native"),
        "ridge_nn_vs_static_ridge": compare(cases, by_key, "ridge_nn", "mapped"),
        "verification": {
            "row_count": len(rows),
            "rows_per_variant": 40,
            "case_and_token_identity": True,
            "artifact_provenance": True,
            "public_functional_report_exact_recheck": True,
            "functional_metrics_recomputed": True,
            "answer_evidence_metrics_recomputed": True,
        },
        "interpretation_limits": [
            "The suite contains only five cases per category.",
            "Answer evidence is an exploratory post-hoc recall proxy, not final-answer precision.",
            "The no-context arm measures the expected-answer containment false-positive floor.",
            "The KL32 value was selected on a separate scale-selection validation set and is not recomputed by this functional benchmark.",
        ],
    }
    output_path = ROOT / "independent-analysis.json"
    output_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
