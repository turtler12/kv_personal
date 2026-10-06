"""Pure descriptive comparison for the fixed 64-case TRAIN-fit diagnostic."""

from __future__ import annotations

import hashlib
import importlib.util
import math
from pathlib import Path
from statistics import fmean
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parent
REFERENCE = (
    ROOT.parent
    / "qwen-granite-coverage-extension-v1/evaluation-v1/compare_extension.py"
)
REFERENCE_SHA256 = "b0e2c315c15451bb6e9b2b0d4be10a615995572546ef2e296f8d40aa4c10c4a2"
CANDIDATES = ("current_endpoint_00576", "extended_endpoint_01536")
REFERENCE_ALIASES = {
    "current_endpoint": "current_endpoint_00576",
    "extended_endpoint": "extended_endpoint_01536",
}
BUCKETS = ("approximately-256", "approximately-512")
QUARTILES = ("q1", "q2", "q3", "q4")
ARMS = {
    "native_cached",
    "mapped_correct_source",
    "physical_source_zero",
    "within_bucket_wrong_source",
    "seeded_untrained",
}
CONTROLS = (
    "physical_source_zero",
    "within_bucket_wrong_source",
    "seeded_untrained",
)
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


class ComparisonError(ValueError):
    """Raised when execution evidence is not a valid paired TRAIN measurement."""


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ComparisonError(f"{label} is nonfinite")
    return float(value)


def _reference() -> Any:
    if (
        REFERENCE.is_symlink()
        or not REFERENCE.is_file()
        or hashlib.sha256(REFERENCE.read_bytes()).hexdigest() != REFERENCE_SHA256
    ):
        raise ComparisonError("frozen relative arithmetic changed")
    spec = importlib.util.spec_from_file_location("train_fit_reference", REFERENCE)
    if spec is None or spec.loader is None:
        raise ComparisonError("frozen relative arithmetic is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _validate(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    if set(rows) != set(CANDIDATES):
        raise ComparisonError("candidate inventory changed")
    expected_row = {
        "case_id",
        "article_sha256",
        "bucket",
        "granite_prefix_quantile_stratum",
        "scope",
        "selection",
        "parity",
        "arms",
        *FLAGS,
    }
    identities: dict[str, list[tuple[Any, Any, Any, Any]]] = {}
    for candidate in CANDIDATES:
        values = rows[candidate]
        if len(values) != 64:
            raise ComparisonError("expected 64 TRAIN rows per candidate")
        if len({row.get("case_id") for row in values}) != 64 or len(
            {row.get("article_sha256") for row in values}
        ) != 64:
            raise ComparisonError("TRAIN case or article identities changed")
        identities[candidate] = []
        for row in values:
            if set(row) != expected_row or any(row.get(key) is not value for key, value in FLAGS.items()):
                raise ComparisonError("measurement row fields or flags changed")
            bucket = row.get("bucket")
            quartile = row.get("granite_prefix_quantile_stratum")
            if bucket not in BUCKETS or quartile not in QUARTILES:
                raise ComparisonError("TRAIN bucket or quartile changed")
            selection = row.get("selection")
            if (
                row.get("scope") != "training_fit_diagnostic"
                or not isinstance(selection, Mapping)
                or set(selection) != {
                    "case_id", "article_sha256", "prefix_bucket",
                    "granite_prefix_quantile_stratum", "stratum_hash_rank",
                    "selection_hash", "original_training_step",
                    "corpus_source_file_sha256", "case_record_sha256", "render_checks",
                    "wrong_source_case_id", "wrong_source_article_sha256",
                }
                or selection.get("case_id") != row.get("case_id")
                or selection.get("article_sha256") != row.get("article_sha256")
                or selection.get("prefix_bucket") != bucket
                or selection.get("granite_prefix_quantile_stratum") != quartile
            ):
                raise ComparisonError("frozen TRAIN selection record changed")
            identities[candidate].append(
                (row.get("case_id"), row.get("article_sha256"), bucket, quartile)
            )
            parity = row.get("parity")
            if not isinstance(parity, Mapping) or set(parity) != {
                "passed",
                "kl",
                "nll_delta",
                "argmax_matches",
            }:
                raise ComparisonError("native parity evidence changed")
            parity_kl = _finite(parity.get("kl"), "native parity KL")
            parity_nll = _finite(parity.get("nll_delta"), "native parity NLL")
            if (
                parity.get("passed") is not True
                or parity_kl > 1e-5
                or abs(parity_nll) > 1e-4
                or parity.get("argmax_matches") != 64
            ):
                raise ComparisonError("native parity must pass before comparison")
            arms = row.get("arms")
            if not isinstance(arms, Mapping) or set(arms) != ARMS:
                raise ComparisonError("measurement arm inventory changed")
            for arm, measured in arms.items():
                if not isinstance(measured, Mapping) or set(measured) != {
                    "kl",
                    "nll_delta",
                    "evidence",
                } or not isinstance(measured.get("evidence"), Mapping):
                    raise ComparisonError("measurement arm fields changed")
                kl = _finite(measured.get("kl"), f"{arm} KL")
                _finite(measured.get("nll_delta"), f"{arm} NLL")
                if kl < -1e-5:
                    raise ComparisonError("KL below frozen roundoff tolerance")
        for bucket in BUCKETS:
            if sum(row["bucket"] == bucket for row in values) != 32:
                raise ComparisonError("TRAIN bucket balance changed")
            for quartile in QUARTILES:
                if sum(
                    row["bucket"] == bucket
                    and row["granite_prefix_quantile_stratum"] == quartile
                    for row in values
                ) != 8:
                    raise ComparisonError("TRAIN quartile balance changed")
    if identities[CANDIDATES[0]] != identities[CANDIDATES[1]]:
        raise ComparisonError("paired TRAIN order or identity changed")


def _metrics(values: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    mapped = [row["arms"]["mapped_correct_source"] for row in values]
    return {
        "cases": len(values),
        "mean_mapped_native_kl": fmean(_finite(row["kl"], "KL") for row in mapped),
        "mean_mapped_nll_delta": fmean(
            _finite(row["nll_delta"], "NLL") for row in mapped
        ),
        "native_parity_passes": sum(row["parity"]["passed"] for row in values),
        "cases_beating_all_three_controls": sum(
            all(
                _finite(row["arms"][control][metric], "control")
                > _finite(row["arms"]["mapped_correct_source"][metric], "mapped")
                for control in CONTROLS
                for metric in ("kl", "nll_delta")
            )
            for row in values
        ),
    }


def _paired(
    current: Sequence[Mapping[str, Any]], extended: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    gains = [
        _finite(left["arms"]["mapped_correct_source"]["kl"], "current KL")
        - _finite(right["arms"]["mapped_correct_source"]["kl"], "extended KL")
        for left, right in zip(current, extended, strict=True)
    ]
    degradations = [
        _finite(right["arms"]["mapped_correct_source"]["nll_delta"], "extended NLL")
        - _finite(left["arms"]["mapped_correct_source"]["nll_delta"], "current NLL")
        for left, right in zip(current, extended, strict=True)
    ]
    return {
        "paired_kl_gains": gains,
        "mean_kl_gain": fmean(gains),
        "paired_kl_improvements": sum(value > 0 for value in gains),
        "paired_cases": len(gains),
        "paired_nll_degradations": degradations,
        "mean_nll_degradation": fmean(degradations),
        "large_nll_degradations": sum(value > 0.10 for value in degradations),
    }


def summarize(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Validate and summarize the predeclared TRAIN-only paired diagnostic."""
    _validate(rows)
    reference = _reference().summarize(
        {name: rows[label] for name, label in REFERENCE_ALIASES.items()}
    )
    candidates = {name: _metrics(rows[name]) for name in CANDIDATES}
    buckets: dict[str, Any] = {}
    quartiles: dict[str, Any] = {}
    for bucket in BUCKETS:
        selected = {
            name: [row for row in rows[name] if row["bucket"] == bucket]
            for name in CANDIDATES
        }
        reference_bucket = reference["buckets"][bucket]
        bucket_metrics = {name: _metrics(selected[name]) for name in CANDIDATES}
        buckets[bucket] = {
            "candidates": bucket_metrics,
            **_paired(selected[CANDIDATES[0]], selected[CANDIDATES[1]]),
            "relative_gates": dict(reference_bucket["gates"]),
            "all_relative_gates_passed": reference_bucket["all_gates_passed"],
            "absolute_references_by_candidate": {
                name: {
                    "mean_kl_at_most_0_02": value["mean_mapped_native_kl"] <= 0.02,
                    "mean_nll_delta_at_most_0_02": value["mean_mapped_nll_delta"] <= 0.02,
                }
                for name, value in bucket_metrics.items()
            },
        }
        quartiles[bucket] = {}
        for quartile in QUARTILES:
            stratum = {
                name: [
                    row
                    for row in selected[name]
                    if row["granite_prefix_quantile_stratum"] == quartile
                ]
                for name in CANDIDATES
            }
            quartiles[bucket][quartile] = {
                "candidates": {name: _metrics(stratum[name]) for name in CANDIDATES},
                **_paired(stratum[CANDIDATES[0]], stratum[CANDIDATES[1]]),
            }
    return {
        "schema": "qwen-granite-1536-train-fit-comparison/v1",
        "classification": "TRAIN_FIT_DIAGNOSTIC_COMPLETE_UNQUALIFIED",
        "training_only": True,
        "baseline": CANDIDATES[0],
        "candidate": CANDIDATES[1],
        "baseline_cumulative_updates": 576,
        "candidate_cumulative_updates": 1536,
        "rows_per_candidate": 64,
        "candidates": candidates,
        "buckets": buckets,
        "quartiles": quartiles,
        "relative_gates": dict(reference["relative_gates"]),
        "relative_gates_descriptive_only": True,
        "absolute_references_descriptive_only": True,
        "reference_comparator_sha256": REFERENCE_SHA256,
        **FLAGS,
    }
