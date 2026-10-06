"""Pure prospective gate arithmetic for cache supervision versus pure KL.

Execution and physical acceptance are prerequisites.  This module performs no
file I/O and cannot certify or promote a route.
"""

from __future__ import annotations

import hashlib
import json
import math
from statistics import fmean
from typing import Any, Mapping, Sequence


PLAN_SHA256 = "0560a5355c063b13c3c45dc10a826420a4b0194880a8cd61ae7c5350691ff3af"
INPUTS_SHA256 = "54a6957505ccc23093ba69b5ee269908bb2b7db22045eac9db96b1c81ab92e6a"
CANDIDATES = ("pure_kl_primary_monotone", "kl_cache_primary_monotone")
BUCKETS = ("approximately-256", "approximately-512")
QUARTILES = ("q1", "q2", "q3", "q4")
ARMS = (
    "native_cached",
    "mapped_correct_source",
    "physical_source_zero",
    "within_bucket_wrong_source",
    "seeded_untrained",
)
CONTROLS = (
    "physical_source_zero",
    "within_bucket_wrong_source",
    "seeded_untrained",
)
GATES = {
    "maximum_treatment_mean_mapped_nll_delta": 0.10,
    "minimum_relative_mean_nll_gain": 0.20,
    "minimum_paired_nll_wins": 24,
    "maximum_treatment_to_reference_mean_kl_ratio": 1.05,
    "minimum_cases_beating_all_controls": 31,
    "maximum_large_nll_degradations": 3,
    "large_nll_degradation_threshold": 0.10,
    "required_native_parity_passes": 32,
}
ABSOLUTE = {
    "maximum_mean_mapped_native_kl": 0.02,
    "maximum_mean_mapped_nll_delta": 0.02,
}
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


class ComparisonError(ValueError):
    """Execution evidence is invalid, rather than a scientific gate failure."""


def _sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ComparisonError(f"{label} is not numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ComparisonError(f"{label} is nonfinite")
    return result


def _binding(value: Any, label: str) -> tuple[int, str]:
    if (
        not isinstance(value, Mapping)
        or type(value.get("bytes")) is not int
        or value["bytes"] <= 0
        or not _sha256(value.get("sha256"))
    ):
        raise ComparisonError(f"{label} binding changed")
    return int(value["bytes"]), str(value["sha256"])


def _cohort(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    if len(rows) != 64:
        raise ComparisonError("frozen cohort must contain 64 cases")
    cohort: list[dict[str, str]] = []
    ids: set[str] = set()
    articles: set[str] = set()
    for row in rows:
        case_id = row.get("id")
        article = row.get("article_sha256")
        bucket = row.get("prefix_bucket")
        quartile = row.get("granite_prefix_quantile_stratum")
        target = row.get("render_checks", {}).get("granite", {}).get("target_ids")
        if (
            not isinstance(case_id, str)
            or not case_id
            or not _sha256(article)
            or bucket not in BUCKETS
            or quartile not in QUARTILES
            or not isinstance(target, Mapping)
            or target.get("count") != 64
            or not _sha256(target.get("sha256"))
        ):
            raise ComparisonError("frozen cohort metadata changed")
        assert isinstance(case_id, str)
        assert isinstance(article, str)
        if case_id in ids or article in articles:
            raise ComparisonError("frozen cohort cases/articles are not unique")
        ids.add(case_id)
        articles.add(article)
        cohort.append(
            {
                "case_id": case_id,
                "article_sha256": article,
                "bucket": str(bucket),
                "quartile": str(quartile),
                "target_ids_sha256": str(target["sha256"]),
            }
        )
    for bucket in BUCKETS:
        if sum(row["bucket"] == bucket for row in cohort) != 32:
            raise ComparisonError("frozen bucket balance changed")
        for quartile in QUARTILES:
            if (
                sum(
                    row["bucket"] == bucket and row["quartile"] == quartile
                    for row in cohort
                )
                != 8
            ):
                raise ComparisonError("frozen bucket/quartile balance changed")
    return cohort


def _validate_row(
    row: Mapping[str, Any], expected: Mapping[str, str], candidate: str
) -> tuple[int, str]:
    if (
        row.get("case_id") != expected["case_id"]
        or row.get("article_sha256") != expected["article_sha256"]
        or row.get("bucket") != expected["bucket"]
        or row.get("granite_prefix_quantile_stratum") != expected["quartile"]
        or row.get("candidate") != candidate
        or set(row.get("arms", {})) != set(ARMS)
        or any(row.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ComparisonError("measurement metadata or arm inventory changed")
    native_reference = _binding(row.get("native_reference"), "native reference")
    parity = row.get("parity")
    if not isinstance(parity, Mapping):
        raise ComparisonError("native parity evidence changed")
    parity_kl = finite(parity.get("kl"), "native parity KL")
    parity_nll = finite(parity.get("nll_delta"), "native parity NLL")
    if (
        parity.get("passed") is not True
        or parity_kl < -1e-5
        or parity_kl > 1e-5
        or abs(parity_nll) > 1e-4
        or parity.get("argmax_matches") != 64
    ):
        raise ComparisonError("native parity failed; execution evidence is invalid")
    target_digests: set[str] = set()
    target_sequences: set[tuple[int, ...]] = set()
    for arm in ARMS:
        item = row["arms"][arm]
        if not isinstance(item, Mapping):
            raise ComparisonError("arm evidence changed")
        kl = finite(item.get("kl"), f"{arm} KL")
        finite(item.get("nll_delta"), f"{arm} NLL")
        if kl < -1e-5:
            raise ComparisonError("KL below frozen roundoff tolerance")
        suffix = item.get("evidence", {}).get("suffix_proof")
        targets = suffix.get("target_ids") if isinstance(suffix, Mapping) else None
        if (
            not isinstance(suffix, Mapping)
            or suffix.get("execution_kind") != "cached_suffix"
            or suffix.get("scored_tokens") != 64
            or suffix.get("input_tokens") != 64
            or type(suffix.get("prefix_tokens")) is not int
            or suffix["prefix_tokens"] <= 0
            or not isinstance(targets, list)
            or len(targets) != 64
            or any(type(value) is not int or value < 0 for value in targets)
            or canonical(targets) != expected["target_ids_sha256"]
            or suffix.get("target_ids_sha256") != canonical([targets])
        ):
            raise ComparisonError("64-token suffix proof changed")
        target_digests.add(str(suffix["target_ids_sha256"]))
        target_sequences.add(tuple(targets))
    if len(target_digests) != 1 or len(target_sequences) != 1:
        raise ComparisonError("scored target digest changed")
    return native_reference


def validate(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    frozen_cases: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    if set(rows) != set(CANDIDATES):
        raise ComparisonError("candidate inventory changed")
    cohort = _cohort(frozen_cases)
    native_by_case: dict[str, tuple[int, str]] = {}
    for candidate in CANDIDATES:
        values = rows[candidate]
        if len(values) != 64:
            raise ComparisonError("expected 64 measurements per candidate")
        for row, expected in zip(values, cohort, strict=True):
            observed = _validate_row(row, expected, candidate)
            prior = native_by_case.setdefault(expected["case_id"], observed)
            if prior != observed:
                raise ComparisonError("candidates did not share native references")
    return cohort


def _nll_gain_pass(reference: float, treatment: float) -> bool:
    if reference == 0.0:
        return treatment < 0.0
    return reference - treatment >= 0.20 * abs(reference)


def summarize(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    frozen_cases: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    cohort = validate(rows, frozen_cases)
    buckets: dict[str, Any] = {}
    relative_all = True
    absolute_all = True
    for bucket in BUCKETS:
        indexes = [index for index, row in enumerate(cohort) if row["bucket"] == bucket]
        reference = [rows[CANDIDATES[0]][index] for index in indexes]
        treatment = [rows[CANDIDATES[1]][index] for index in indexes]
        metrics: dict[str, Any] = {}
        for label, values in ((CANDIDATES[0], reference), (CANDIDATES[1], treatment)):
            metrics[label] = {
                "mean_mapped_native_kl": fmean(
                    finite(row["arms"]["mapped_correct_source"]["kl"], "mapped KL")
                    for row in values
                ),
                "mean_mapped_nll_delta": fmean(
                    finite(
                        row["arms"]["mapped_correct_source"]["nll_delta"],
                        "mapped NLL",
                    )
                    for row in values
                ),
                "native_parity_passes": 32,
            }
        reference_nll = metrics[CANDIDATES[0]]["mean_mapped_nll_delta"]
        treatment_nll = metrics[CANDIDATES[1]]["mean_mapped_nll_delta"]
        paired_nll = [
            finite(old["arms"]["mapped_correct_source"]["nll_delta"], "reference NLL")
            - finite(new["arms"]["mapped_correct_source"]["nll_delta"], "treatment NLL")
            for old, new in zip(reference, treatment, strict=True)
        ]
        degradations = [-value for value in paired_nll]
        control_wins = sum(
            all(
                finite(row["arms"][control][metric], "control")
                > finite(row["arms"]["mapped_correct_source"][metric], "mapped")
                for control in CONTROLS
                for metric in ("kl", "nll_delta")
            )
            for row in treatment
        )
        relative = {
            "native_parity": True,
            "treatment_mean_mapped_nll_delta": treatment_nll <= 0.10,
            "relative_mean_nll_gain": _nll_gain_pass(reference_nll, treatment_nll),
            "paired_nll_wins": sum(value > 0 for value in paired_nll) >= 24,
            "mean_kl_preservation": metrics[CANDIDATES[1]]["mean_mapped_native_kl"]
            <= 1.05 * metrics[CANDIDATES[0]]["mean_mapped_native_kl"],
            "beats_all_source_controls": control_wins >= 31,
            "large_nll_degradations": sum(value > 0.10 for value in degradations)
            <= 3,
        }
        absolute = {
            "mean_mapped_native_kl": metrics[CANDIDATES[1]][
                "mean_mapped_native_kl"
            ]
            <= 0.02,
            "mean_mapped_nll_delta": treatment_nll <= 0.02,
        }
        relative_passed = all(relative.values())
        absolute_passed = all(absolute.values())
        relative_all &= relative_passed
        absolute_all &= absolute_passed
        buckets[bucket] = {
            "candidates": metrics,
            "mean_nll_gain": reference_nll - treatment_nll,
            "relative_mean_nll_gain_denominator": abs(reference_nll),
            "paired_nll_wins": sum(value > 0 for value in paired_nll),
            "large_nll_degradations": sum(value > 0.10 for value in degradations),
            "cases_beating_all_controls": control_wins,
            "relative_gates": relative,
            "relative_gates_passed": relative_passed,
            "absolute_targets": absolute,
            "absolute_targets_passed": absolute_passed,
        }
    classification = (
        "CACHE_SUPERVISION_ABSOLUTE_EVIDENCE_SUPPORTED"
        if relative_all and absolute_all
        else "CACHE_SUPERVISION_RELATIVE_EVIDENCE_ONLY"
        if relative_all
        else "CACHE_SUPERVISION_INTERVENTION_NOT_SUPPORTED"
    )
    return {
        "schema": "olmo-granite-cache-supervision-comparison/v1",
        "baseline": CANDIDATES[0],
        "candidate": CANDIDATES[1],
        "classification": classification,
        "execution_evidence_valid": True,
        "plan_sha256": PLAN_SHA256,
        "prospective_inputs_sha256": INPUTS_SHA256,
        "cases": 64,
        "relative_gates": GATES,
        "absolute_targets": ABSOLUTE,
        "all_relative_gates_passed": relative_all,
        "absolute_evidence_conjunction_passed": relative_all and absolute_all,
        "buckets": buckets,
        "run_era_confounding_retained": True,
        "causal_mediation_claim_allowed": False,
        **FLAGS,
    }
