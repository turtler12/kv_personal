"""Prospective directional gate for the fixed FiLM-block TRAIN diagnostic."""

from __future__ import annotations

import math
from statistics import fmean
from typing import Any, Mapping, Sequence


CONTROL = "LEARNED_FILM_BLOCK"
BYPASS = "FILM_BLOCK_BYPASS"
CONDITIONS = (CONTROL, BYPASS)
BUCKETS = ("approximately-256", "approximately-512")
ARMS = {
    "native_cached",
    "mapped_correct_source",
    "physical_source_zero",
    "within_bucket_wrong_source",
    "seeded_untrained",
}
SOURCE_CONTROLS = (
    "physical_source_zero",
    "within_bucket_wrong_source",
    "seeded_untrained",
)
TOLERANCE = 1e-5
MATERIAL_KL_FLOOR = 0.02
FLAGS = {
    name: False
    for name in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}
ROW_KEYS = {
    "case_id",
    "article_sha256",
    "bucket",
    "condition",
    "parity",
    "arms",
    *FLAGS,
}
CLASSIFICATIONS = {
    BYPASS: "FILM_BLOCK_BYPASS_DIRECTIONALLY_FAVORED_ON_TRAIN",
    CONTROL: "LEARNED_FILM_BLOCK_DIRECTIONALLY_FAVORED_ON_TRAIN",
    "inconclusive": "FILM_BLOCK_DIRECTIONAL_EVIDENCE_INCONCLUSIVE",
}


class ComparisonError(ValueError):
    pass


def _metric(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ComparisonError(label + " is not a finite scalar")
    result = float(value)
    if not math.isfinite(result):
        raise ComparisonError(label + " is not a finite scalar")
    return result


def _validate(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    cases: Sequence[Mapping[str, Any]],
) -> None:
    if set(rows) != set(CONDITIONS) or len(cases) != 32:
        raise ComparisonError("fixed condition or case inventory changed")
    ids = [case.get("id") for case in cases]
    articles = [case.get("article_sha256") for case in cases]
    if (
        len(set(ids)) != 32
        or len(set(articles)) != 32
        or any(
            case.get("prefix_bucket") not in BUCKETS
            or case.get("study_split") != "training"
            for case in cases
        )
        or any(
            sum(case.get("prefix_bucket") == bucket for case in cases) != 16
            for bucket in BUCKETS
        )
    ):
        raise ComparisonError("fixed TRAIN32 case inventory changed")
    for condition in CONDITIONS:
        observed = rows[condition]
        if len(observed) != 32:
            raise ComparisonError("expected exactly32 rows per condition")
        for row, case in zip(observed, cases, strict=True):
            arms = row.get("arms")
            if (
                set(row) != ROW_KEYS
                or row.get("case_id") != case.get("id")
                or row.get("article_sha256") != case.get("article_sha256")
                or row.get("bucket") != case.get("prefix_bucket")
                or row.get("condition") != condition
                or row.get("parity", {}).get("passed") is not True
                or not isinstance(arms, Mapping)
                or set(arms) != ARMS
                or any(row.get(key) is not value for key, value in FLAGS.items())
            ):
                raise ComparisonError("condition row or parity changed")
            for name, arm in arms.items():
                if (
                    not isinstance(arm, Mapping)
                    or set(arm) != {"film_condition", "kl", "nll_delta", "evidence"}
                    or arm.get("film_condition") != condition
                    or not isinstance(arm.get("evidence"), Mapping)
                ):
                    raise ComparisonError("arm used an inconsistent FiLM condition")
                kl = _metric(arm.get("kl"), name + " KL")
                _metric(arm.get("nll_delta"), name + " NLL")
                if kl < 0:
                    raise ComparisonError(name + " KL is negative")


def _bucket(
    rows: Mapping[str, Sequence[Mapping[str, Any]]], bucket: str
) -> dict[str, Any]:
    selected = {
        condition: [row for row in rows[condition] if row["bucket"] == bucket]
        for condition in CONDITIONS
    }
    if any(len(value) != 16 for value in selected.values()):
        raise ComparisonError("bucket no longer contains16 paired cases")
    metrics: dict[str, dict[str, Any]] = {}
    for condition in CONDITIONS:
        mapped = [row["arms"]["mapped_correct_source"] for row in selected[condition]]
        control_passes = sum(
            all(
                float(row["arms"]["mapped_correct_source"]["kl"])
                < float(row["arms"][name]["kl"]) - TOLERANCE
                and float(row["arms"]["mapped_correct_source"]["nll_delta"])
                < float(row["arms"][name]["nll_delta"]) - TOLERANCE
                for name in SOURCE_CONTROLS
            )
            for row in selected[condition]
        )
        metrics[condition] = {
            "cases": 16,
            "mean_mapped_native_kl": fmean(float(row["kl"]) for row in mapped),
            "mean_mapped_nll_delta": fmean(float(row["nll_delta"]) for row in mapped),
            "native_parity_passes": sum(
                row["parity"]["passed"] for row in selected[condition]
            ),
            "source_control_passes": control_passes,
        }
        if control_passes != 16:
            raise ComparisonError(
                f"{condition} source controls failed in bucket {bucket}"
            )
    control_rows, bypass_rows = selected[CONTROL], selected[BYPASS]
    control_minus_bypass_kl = [
        float(control["arms"]["mapped_correct_source"]["kl"])
        - float(bypass["arms"]["mapped_correct_source"]["kl"])
        for control, bypass in zip(control_rows, bypass_rows, strict=True)
    ]
    control_minus_bypass_nll = [
        float(control["arms"]["mapped_correct_source"]["nll_delta"])
        - float(bypass["arms"]["mapped_correct_source"]["nll_delta"])
        for control, bypass in zip(control_rows, bypass_rows, strict=True)
    ]
    return {
        "conditions": metrics,
        "paired_cases": 16,
        "control_minus_bypass_kl": control_minus_bypass_kl,
        "mean_control_minus_bypass_kl": fmean(control_minus_bypass_kl),
        "bypass_kl_improvements": sum(
            value > TOLERANCE for value in control_minus_bypass_kl
        ),
        "control_kl_improvements": sum(
            value < -TOLERANCE for value in control_minus_bypass_kl
        ),
        "control_minus_bypass_nll": control_minus_bypass_nll,
        "mean_control_minus_bypass_nll": fmean(control_minus_bypass_nll),
    }


def summarize(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    frozen_cases: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    _validate(rows, frozen_cases)
    buckets = {bucket: _bucket(rows, bucket) for bucket in BUCKETS}

    def favored(condition: str) -> bool:
        for value in buckets.values():
            metrics = value["conditions"]
            if condition == BYPASS:
                if (
                    metrics[BYPASS]["mean_mapped_native_kl"]
                    > metrics[CONTROL]["mean_mapped_native_kl"]
                    - MATERIAL_KL_FLOOR
                    + TOLERANCE
                    or value["bypass_kl_improvements"] < 9
                    or metrics[BYPASS]["mean_mapped_nll_delta"]
                    > metrics[CONTROL]["mean_mapped_nll_delta"] + TOLERANCE
                ):
                    return False
            elif (
                metrics[CONTROL]["mean_mapped_native_kl"]
                > metrics[BYPASS]["mean_mapped_native_kl"]
                - MATERIAL_KL_FLOOR
                + TOLERANCE
                or value["control_kl_improvements"] < 9
                or metrics[CONTROL]["mean_mapped_nll_delta"]
                > metrics[BYPASS]["mean_mapped_nll_delta"] + TOLERANCE
            ):
                return False
        return True

    classification = (
        CLASSIFICATIONS[BYPASS]
        if favored(BYPASS)
        else CLASSIFICATIONS[CONTROL]
        if favored(CONTROL)
        else CLASSIFICATIONS["inconclusive"]
    )
    return {
        "schema": "qwen-granite-film-block-bypass-train-comparison/v1",
        "classification": classification,
        "conditions": list(CONDITIONS),
        "cases": 32,
        "condition_rows": 64,
        "buckets": buckets,
        "material_mean_kl_floor": MATERIAL_KL_FLOOR,
        "floating_tolerance": TOLERANCE,
        "paired_kl_improvements_required_per_bucket": 9,
        "training_split_only": True,
        "fresh_dev_values_read": False,
        "quality_claimed": False,
        "speedup_claimed": False,
        "mechanism_identified": False,
        **FLAGS,
    }
