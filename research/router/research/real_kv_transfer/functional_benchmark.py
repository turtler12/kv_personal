"""Score the small functional KV-cache transfer benchmark.

The benchmark deliberately separates the cached prefix from the probe that the
recipient model sees after cache injection.  This module is model-agnostic: a
serving harness writes one JSONL result per case and variant, then this CLI
scores task quality and agreement with the target model's native cache.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

CASE_SCHEMA = "kv-transfer-functional-case/v1"
RESULT_SCHEMA = "kv-transfer-functional-result/v1"
CATEGORIES = (
    "exact_recall",
    "semantic_recall",
    "needle_retrieval",
    "instruction_execution",
    "reasoning",
    "distractor_resistance",
    "native_cache_agreement",
    "end_task_quality",
)
REQUIRED_VARIANTS = ("target_native", "direct", "mapped", "no_context")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read non-empty JSON objects from a JSONL file."""

    rows: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        rows.append(row)
    return rows


def validate_cases(
    cases: Sequence[Mapping[str, Any]], *, require_balanced: bool = True
) -> None:
    """Validate case IDs, categories, split prompts, and supported scorers."""

    seen: set[str] = set()
    category_counts: dict[str, int] = defaultdict(int)
    for index, case in enumerate(cases, 1):
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"case {index}: id must be a non-empty string")
        if case_id in seen:
            raise ValueError(f"duplicate case id: {case_id}")
        seen.add(case_id)
        if case.get("schema_version") != CASE_SCHEMA:
            raise ValueError(f"{case_id}: unsupported schema_version")
        category = case.get("category")
        if category not in CATEGORIES:
            raise ValueError(f"{case_id}: unsupported category {category!r}")
        category_counts[str(category)] += 1
        for field in ("prefix", "probe"):
            if not isinstance(case.get(field), str) or not case[field].strip():
                raise ValueError(f"{case_id}: {field} must be a non-empty string")
        _validate_scorer(case_id, case.get("scorer"))

    if require_balanced:
        expected = {category: 5 for category in CATEGORIES}
        if dict(category_counts) != expected:
            raise ValueError(
                f"expected five cases per category; got {dict(category_counts)}"
            )


def _validate_scorer(case_id: str, scorer: Any) -> None:
    if not isinstance(scorer, Mapping):
        raise ValueError(f"{case_id}: scorer must be an object")
    scorer_type = scorer.get("type")
    if scorer_type == "exact":
        expected = scorer.get("expected")
        if not isinstance(expected, str) or not expected:
            raise ValueError(f"{case_id}: exact scorer needs expected text")
    elif scorer_type == "concepts":
        groups = scorer.get("groups")
        if not isinstance(groups, list) or not groups:
            raise ValueError(f"{case_id}: concepts scorer needs non-empty groups")
        if any(
            not isinstance(group, list)
            or not group
            or any(not isinstance(term, str) or not term for term in group)
            for group in groups
        ):
            raise ValueError(f"{case_id}: each concept group needs one or more strings")
    else:
        raise ValueError(f"{case_id}: unsupported scorer type {scorer_type!r}")


def normalize_text(text: str, *, case_sensitive: bool = False) -> str:
    """Apply deliberately conservative output normalization."""

    normalized = re.sub(r"\s+", " ", text.strip())
    if (
        len(normalized) >= 2
        and normalized[0] == normalized[-1]
        and normalized[0] in "'\"`"
    ):
        normalized = normalized[1:-1].strip()
    return normalized if case_sensitive else normalized.casefold()


def score_response(case: Mapping[str, Any], response: str) -> tuple[float, bool]:
    """Return fractional task score and thresholded pass status."""

    scorer = case["scorer"]
    case_sensitive = bool(scorer.get("case_sensitive", False))
    actual = normalize_text(response, case_sensitive=case_sensitive)
    if scorer["type"] == "exact":
        expected = normalize_text(scorer["expected"], case_sensitive=case_sensitive)
        score = float(actual == expected)
    else:
        groups = scorer["groups"]
        hits = 0
        for group in groups:
            terms = [
                normalize_text(term, case_sensitive=case_sensitive) for term in group
            ]
            hits += int(any(term in actual for term in terms))
        score = hits / len(groups)
    threshold = float(scorer.get("pass_threshold", 1.0))
    return score, score >= threshold


def validate_results(
    results: Sequence[Mapping[str, Any]], cases: Sequence[Mapping[str, Any]]
) -> None:
    """Validate result identity and optional token-observation fields."""

    case_ids = {str(case["id"]) for case in cases}
    seen: set[tuple[str, str]] = set()
    for index, result in enumerate(results, 1):
        if result.get("schema_version") != RESULT_SCHEMA:
            raise ValueError(f"result {index}: unsupported schema_version")
        case_id = result.get("case_id")
        variant = result.get("variant")
        if case_id not in case_ids:
            raise ValueError(f"result {index}: unknown case_id {case_id!r}")
        if not isinstance(variant, str) or not variant:
            raise ValueError(f"result {index}: variant must be a non-empty string")
        key = (str(case_id), variant)
        if key in seen:
            raise ValueError(f"duplicate result for {case_id}/{variant}")
        seen.add(key)
        if not isinstance(result.get("response"), str):
            raise ValueError(f"result {index}: response must be a string")
        first_token = result.get("first_token_id")
        if first_token is not None and not isinstance(first_token, int):
            raise ValueError(f"result {index}: first_token_id must be an integer")
        token_ids = result.get("continuation_token_ids")
        if token_ids is not None and (
            not isinstance(token_ids, list)
            or any(not isinstance(token, int) for token in token_ids)
        ):
            raise ValueError(
                f"result {index}: continuation_token_ids must be integer list"
            )
        truncated = result.get("generation_truncated")
        if truncated is not None and not isinstance(truncated, bool):
            raise ValueError(f"result {index}: generation_truncated must be a boolean")


def wilson_interval(
    successes: int, total: int, *, z: float = 1.959963984540054
) -> list[float] | None:
    """Return the 95% Wilson interval for a binary proportion."""

    if total == 0:
        return None
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    margin = (
        z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denominator
    )
    return [max(0.0, center - margin), min(1.0, center + margin)]


def token_prefix_agreement(
    reference: Sequence[int], candidate: Sequence[int]
) -> float | None:
    """Measure token identity over the native continuation length.

    Missing candidate tokens count as disagreements. Extra tokens are ignored so
    callers can use a common native generation horizon.
    """

    if not reference:
        return None
    matches = sum(
        int(index < len(candidate) and candidate[index] == token)
        for index, token in enumerate(reference)
    )
    return matches / len(reference)


def paired_bootstrap_interval(
    candidate: Sequence[float],
    reference: Sequence[float],
    *,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> list[float] | None:
    """Return a deterministic percentile interval for a paired mean delta.

    Resampling pairs, rather than the two arms independently, preserves the
    prompt-level experimental design and removes prompt difficulty as a source
    of avoidable variance.
    """

    if len(candidate) != len(reference):
        raise ValueError(
            "candidate and reference must contain the same number of pairs"
        )
    if not candidate:
        return None
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    deltas = [
        float(left) - float(right)
        for left, right in zip(candidate, reference, strict=True)
    ]
    if any(not math.isfinite(value) for value in deltas):
        raise ValueError("paired values must be finite")
    rng = random.Random(seed)
    size = len(deltas)
    draws = sorted(
        sum(deltas[rng.randrange(size)] for _ in range(size)) / size
        for _ in range(n_resamples)
    )
    tail = (1.0 - confidence) / 2.0
    lower_index = max(0, math.floor(tail * (n_resamples - 1)))
    upper_index = min(n_resamples - 1, math.ceil((1.0 - tail) * (n_resamples - 1)))
    return [draws[lower_index], draws[upper_index]]


def evaluate(
    cases: Sequence[Mapping[str, Any]],
    results: Sequence[Mapping[str, Any]],
    *,
    native_variant: str = "target_native",
) -> dict[str, Any]:
    """Aggregate task quality and native-cache behavioral fidelity."""

    validate_cases(cases)
    validate_results(results, cases)
    case_by_id = {str(case["id"]): case for case in cases}
    result_by_key = {
        (str(result["case_id"]), str(result["variant"])): result for result in results
    }
    variants = sorted({str(result["variant"]) for result in results})

    scored_rows: list[dict[str, Any]] = []
    for result in results:
        case = case_by_id[str(result["case_id"])]
        score, passed = score_response(case, str(result["response"]))
        scored_rows.append(
            {
                "case_id": case["id"],
                "category": case["category"],
                "variant": result["variant"],
                "task_score": score,
                "passed": passed,
                "generation_truncated": result.get("generation_truncated"),
            }
        )

    summaries: dict[str, Any] = {}
    for variant in variants:
        rows = [row for row in scored_rows if row["variant"] == variant]
        summaries[variant] = {
            "overall": _summarize_rows(rows),
            "by_category": {
                category: _summarize_rows(
                    [row for row in rows if row["category"] == category]
                )
                for category in CATEGORIES
            },
        }

    agreement: dict[str, Any] = {}
    for variant in variants:
        if variant == native_variant:
            continue
        first_pairs: list[bool] = []
        response_pairs: list[bool] = []
        token_scores: list[float] = []
        category_pairs: dict[str, list[bool]] = defaultdict(list)
        for case in cases:
            case_id = str(case["id"])
            native = result_by_key.get((case_id, native_variant))
            candidate = result_by_key.get((case_id, variant))
            if native is None or candidate is None:
                continue
            response_same = normalize_text(str(native["response"])) == normalize_text(
                str(candidate["response"])
            )
            response_pairs.append(response_same)
            category_pairs[str(case["category"])].append(response_same)
            if (
                native.get("first_token_id") is not None
                and candidate.get("first_token_id") is not None
            ):
                first_pairs.append(
                    native["first_token_id"] == candidate["first_token_id"]
                )
            native_tokens = native.get("continuation_token_ids")
            candidate_tokens = candidate.get("continuation_token_ids")
            if isinstance(native_tokens, list) and isinstance(candidate_tokens, list):
                token_score = token_prefix_agreement(native_tokens, candidate_tokens)
                if token_score is not None:
                    token_scores.append(token_score)
        agreement[variant] = {
            "paired_cases": len(response_pairs),
            "native_response_exact_agreement": _binary_summary(response_pairs),
            "native_first_token_agreement": _binary_summary(first_pairs),
            "native_continuation_token_agreement_n": len(token_scores),
            "native_continuation_token_agreement_mean": (
                sum(token_scores) / len(token_scores) if token_scores else None
            ),
            "native_response_agreement_by_category": {
                category: _binary_summary(category_pairs.get(category, []))
                for category in CATEGORIES
            },
        }

    quality_retention: dict[str, Any] = {}
    for variant in variants:
        if variant == native_variant:
            continue
        quality_retention[variant] = {
            "overall": _paired_quality_summary(
                cases, result_by_key, variant=variant, native_variant=native_variant
            ),
            "by_category": {
                category: _paired_quality_summary(
                    [case for case in cases if case["category"] == category],
                    result_by_key,
                    variant=variant,
                    native_variant=native_variant,
                )
                for category in CATEGORIES
            },
        }

    missing = {
        variant: sorted(
            case_id for case_id in case_by_id if (case_id, variant) not in result_by_key
        )
        for variant in REQUIRED_VARIANTS
    }
    return {
        "schema_version": "kv-transfer-functional-report/v1",
        "case_count": len(cases),
        "result_count": len(results),
        "native_variant": native_variant,
        "task_quality": summaries,
        "task_quality_retention": quality_retention,
        "native_cache_fidelity": agreement,
        "missing_required_results": missing,
        "case_scores": scored_rows,
    }


def _summarize_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "n": 0,
            "mean_score": None,
            "pass_rate": None,
            "pass_rate_wilson_95": None,
            "generation_truncation_n": 0,
            "generation_truncation_rate": None,
        }
    passes = sum(bool(row["passed"]) for row in rows)
    truncation = [
        bool(row["generation_truncated"])
        for row in rows
        if isinstance(row.get("generation_truncated"), bool)
    ]
    return {
        "n": len(rows),
        "mean_score": sum(float(row["task_score"]) for row in rows) / len(rows),
        "pass_rate": passes / len(rows),
        "pass_rate_wilson_95": wilson_interval(passes, len(rows)),
        "generation_truncation_n": len(truncation),
        "generation_truncation_rate": (
            sum(truncation) / len(truncation) if truncation else None
        ),
    }


def _binary_summary(values: Sequence[bool]) -> dict[str, Any]:
    successes = sum(values)
    total = len(values)
    return {
        "n": total,
        "rate": successes / total if total else None,
        "wilson_95": wilson_interval(successes, total),
    }


def _paired_quality_summary(
    cases: Sequence[Mapping[str, Any]],
    result_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
    *,
    variant: str,
    native_variant: str,
) -> dict[str, Any]:
    candidate_scores: list[float] = []
    native_scores: list[float] = []
    candidate_passes: list[float] = []
    native_passes: list[float] = []
    no_context_scores: list[float] = []
    for case in cases:
        case_id = str(case["id"])
        candidate = result_by_key.get((case_id, variant))
        native = result_by_key.get((case_id, native_variant))
        no_context = result_by_key.get((case_id, "no_context"))
        if candidate is None or native is None:
            continue
        candidate_score, candidate_passed = score_response(
            case, str(candidate["response"])
        )
        native_score, native_passed = score_response(case, str(native["response"]))
        candidate_scores.append(candidate_score)
        native_scores.append(native_score)
        candidate_passes.append(float(candidate_passed))
        native_passes.append(float(native_passed))
        if no_context is not None:
            no_context_scores.append(
                score_response(case, str(no_context["response"]))[0]
            )

    if not candidate_scores:
        return {
            "n": 0,
            "candidate_mean": None,
            "native_mean": None,
            "no_context_mean": None,
            "absolute_delta": None,
            "absolute_delta_paired_bootstrap_95": None,
            "pass_rate_delta_paired_bootstrap_95": None,
            "pair_outcomes": {"better": 0, "same": 0, "worse": 0},
            "native_ratio": None,
            "floor_normalized_retention": None,
        }
    candidate_mean = sum(candidate_scores) / len(candidate_scores)
    native_mean = sum(native_scores) / len(native_scores)
    no_context_mean = (
        sum(no_context_scores) / len(no_context_scores)
        if len(no_context_scores) == len(candidate_scores)
        else None
    )
    floor_retention = None
    if no_context_mean is not None and native_mean > no_context_mean:
        floor_retention = (candidate_mean - no_context_mean) / (
            native_mean - no_context_mean
        )
    deltas = [
        candidate - native
        for candidate, native in zip(candidate_scores, native_scores, strict=True)
    ]
    return {
        "n": len(candidate_scores),
        "candidate_mean": candidate_mean,
        "native_mean": native_mean,
        "no_context_mean": no_context_mean,
        "absolute_delta": candidate_mean - native_mean,
        "absolute_delta_paired_bootstrap_95": paired_bootstrap_interval(
            candidate_scores, native_scores
        ),
        "pass_rate_delta_paired_bootstrap_95": paired_bootstrap_interval(
            candidate_passes, native_passes
        ),
        "pair_outcomes": {
            "better": sum(delta > 0 for delta in deltas),
            "same": sum(delta == 0 for delta in deltas),
            "worse": sum(delta < 0 for delta in deltas),
        },
        "native_ratio": candidate_mean / native_mean if native_mean > 0 else None,
        "floor_normalized_retention": floor_retention,
    }


def _write_report(report: Mapping[str, Any], output: str) -> None:
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if output == "-":
        print(payload, end="")
    else:
        Path(output).write_text(payload, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate_parser = subparsers.add_parser(
        "validate", help="validate the 40 case suite"
    )
    validate_parser.add_argument("--cases", type=Path, required=True)
    evaluate_parser = subparsers.add_parser("evaluate", help="score model result JSONL")
    evaluate_parser.add_argument("--cases", type=Path, required=True)
    evaluate_parser.add_argument("--results", type=Path, required=True)
    evaluate_parser.add_argument("--native-variant", default="target_native")
    evaluate_parser.add_argument("--output", default="-")
    args = parser.parse_args(argv)

    cases = read_jsonl(args.cases)
    validate_cases(cases)
    if args.command == "validate":
        print(
            json.dumps(
                {"valid": True, "case_count": len(cases), "categories": CATEGORIES}
            )
        )
        return 0
    results = read_jsonl(args.results)
    report = evaluate(cases, results, native_variant=args.native_variant)
    _write_report(report, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
