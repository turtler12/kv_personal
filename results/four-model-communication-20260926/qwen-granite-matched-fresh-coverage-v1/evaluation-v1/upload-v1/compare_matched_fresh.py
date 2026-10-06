"""Frozen DEV gates for the matched fresh-coverage versus repeat comparison.

Execution and physical acceptance are prerequisites. Historical comparison code
is loaded from verified bytes; this helper never reads experiment outcomes itself.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
from statistics import fmean
import types
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parent
CAMPAIGN = ROOT.parent.parent
CANDIDATES = ("repeat_pass_endpoint_02496", "fresh_coverage_endpoint_02496")
BUCKETS = ("approximately-256", "approximately-512")
QUARTILES = ("q1", "q2", "q3", "q4")
CONTROLS = ("physical_source_zero", "within_bucket_wrong_source", "seeded_untrained")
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
HELPERS = {
    "validation": (
        "olmo-granite-cache-supervision-v1/evaluation-v1/compare_cache_supervision.py",
        "fb94b8ce9e7c985b674eade826f44181d445d5092f4e0e59e4a6bd3be3962641",
    ),
    "gates": (
        "olmo-granite-route-v1/compare_route.py",
        "248f9f70f8ecc699d7f8875124ea862a67d60855d5da1d1aff4710df33cdc85c",
    ),
}
CLASSIFICATIONS = {
    "OLMO_GRANITE_ROUTE_GENERALIZATION_SUPPORTED": "FRESH_COVERAGE_RELATIVE_EVIDENCE_SUPPORTED",
    "OLMO_GRANITE_ROUTE_HARMFUL_TRADEOFF": "FRESH_COVERAGE_HARMFUL_TRADEOFF",
    "OLMO_GRANITE_ROUTE_GENERALIZATION_NOT_SUPPORTED": "FRESH_COVERAGE_NOT_SUPPORTED",
}


class ComparisonError(ValueError):
    """Invalid execution evidence cannot produce a scientific summary."""


def _helper(name: str) -> Any:
    relative, expected = HELPERS[name]
    path = CAMPAIGN / relative
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ComparisonError("comparison helper is not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read()
        after, current = os.fstat(fd), path.lstat()
        identities = {
            (x.st_dev, x.st_ino, x.st_size, x.st_mtime_ns)
            for x in (before, after, current)
        }
        if len(identities) != 1 or hashlib.sha256(raw).hexdigest() != expected:
            raise ComparisonError("frozen comparison helper changed")
    finally:
        os.close(fd)
    module = types.ModuleType("matched_fresh_" + name)
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def _validate_scope(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    cases: Sequence[Mapping[str, Any]],
    validator: Any,
) -> list[dict[str, str]]:
    if set(rows) != set(CANDIDATES):
        raise ComparisonError("candidate inventory changed")
    cohort = validator._cohort(cases)
    natives: dict[str, tuple[int, str]] = {}
    fields = {"case_id", "article_sha256", "bucket", "parity", "arms", *FLAGS}
    for candidate in CANDIDATES:
        if len(rows[candidate]) != 64:
            raise ComparisonError("expected exactly64 DEV rows per candidate")
        for row, expected in zip(rows[candidate], cohort, strict=True):
            if set(row) != fields:
                raise ComparisonError("measurement fields changed")
            native = (
                row.get("arms", {})
                .get("native_cached", {})
                .get("evidence", {})
                .get("frozen_native_reference")
            )
            projected = {
                **row,
                "candidate": candidate,
                "granite_prefix_quantile_stratum": expected["quartile"],
                "native_reference": native,
            }
            observed = validator._validate_row(projected, expected, candidate)
            previous_native = natives.setdefault(expected["case_id"], observed)
            if previous_native != observed:
                raise ComparisonError("candidates did not share native references")
    return cohort


def _metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    mapped = [r["arms"]["mapped_correct_source"] for r in rows]
    return {
        "cases": len(rows),
        "mean_mapped_native_kl": fmean(r["kl"] for r in mapped),
        "mean_mapped_nll_delta": fmean(r["nll_delta"] for r in mapped),
        "native_parity_passes": sum(r["parity"]["passed"] for r in rows),
        "cases_beating_all_controls": sum(
            all(
                r["arms"][c][metric] > r["arms"]["mapped_correct_source"][metric]
                for c in CONTROLS
                for metric in ("kl", "nll_delta")
            )
            for r in rows
        ),
    }


def _pair(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    left, right = (rows[name] for name in CANDIDATES)
    gains = [
        a["arms"]["mapped_correct_source"]["kl"]
        - b["arms"]["mapped_correct_source"]["kl"]
        for a, b in zip(left, right, strict=True)
    ]
    degradations = [
        b["arms"]["mapped_correct_source"]["nll_delta"]
        - a["arms"]["mapped_correct_source"]["nll_delta"]
        for a, b in zip(left, right, strict=True)
    ]
    metrics = {name: _metrics(rows[name]) for name in CANDIDATES}
    return {
        "candidates": metrics,
        "paired_cases": len(left),
        "paired_kl_gains": gains,
        "mean_kl_gain": fmean(gains),
        "paired_kl_improvements": sum(x > 0 for x in gains),
        "paired_nll_degradations": degradations,
        "mean_nll_degradation": fmean(degradations),
        "large_nll_degradations": sum(x > 0.10 for x in degradations),
        "absolute_references_by_candidate": {
            name: {
                "mean_kl_at_most_0_02": value["mean_mapped_native_kl"] <= 0.02,
                "mean_nll_delta_at_most_0_02": value["mean_mapped_nll_delta"] <= 0.02,
            }
            for name, value in metrics.items()
        },
    }


def _training_composition(
    cases: Sequence[Mapping[str, Any]], cohort: Sequence[Mapping[str, str]]
) -> dict[str, Any]:
    if len(cases) != 960:
        raise ComparisonError("expected frozen TRAIN960 metadata")
    counts = {bucket: {quartile: 0 for quartile in QUARTILES} for bucket in BUCKETS}
    seen_ids, seen_articles = set(), set()
    for case in cases:
        identity, article = case.get("id"), case.get("article_sha256")
        bucket, quartile = (
            case.get("prefix_bucket"),
            case.get("granite_prefix_quantile_stratum"),
        )
        if (
            not isinstance(identity, str)
            or not identity
            or not isinstance(article, str)
            or len(article) != 64
            or any(x not in "0123456789abcdef" for x in article)
            or identity in seen_ids
            or article in seen_articles
            or bucket not in BUCKETS
            or quartile not in QUARTILES
            or case.get("study_split") != "training"
        ):
            raise ComparisonError("invalid frozen TRAIN identity or stratum")
        seen_ids.add(identity)
        seen_articles.add(article)
        counts[bucket][quartile] += 1
    if any(sum(row.values()) != 480 for row in counts.values()):
        raise ComparisonError("TRAIN prefix bucket count changed")
    if seen_ids & {row["case_id"] for row in cohort} or seen_articles & {
        row["article_sha256"] for row in cohort
    }:
        raise ComparisonError("DEV and TRAIN identities overlap")
    return {"cases": 960, "buckets": counts, "descriptive_only": True}


def summarize(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    frozen_dev_cases: Sequence[Mapping[str, Any]],
    training_cases: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    validator, gates = _helper("validation"), _helper("gates")
    cohort = _validate_scope(rows, frozen_dev_cases, validator)
    composition = _training_composition(training_cases, cohort)
    reference = gates.summarize(
        {"initialized_start": rows[CANDIDATES[0]], "endpoint": rows[CANDIDATES[1]]}
    )
    buckets, quartiles = {}, {}
    for bucket in BUCKETS:
        selected = {
            name: [row for row in rows[name] if row["bucket"] == bucket]
            for name in CANDIDATES
        }
        buckets[bucket] = {
            **_pair(selected),
            "relative_gates": reference["buckets"][bucket]["gates"],
            "all_relative_gates_passed": reference["buckets"][bucket][
                "all_gates_passed"
            ],
        }
        quartiles[bucket] = {}
        for quartile in QUARTILES:
            ids = {
                row["case_id"]
                for row in cohort
                if row["bucket"] == bucket and row["quartile"] == quartile
            }
            quartiles[bucket][quartile] = _pair(
                {
                    name: [row for row in rows[name] if row["case_id"] in ids]
                    for name in CANDIDATES
                }
            )
    return {
        "schema": "qwen-granite-matched-fresh-coverage-comparison/v1",
        "classification": CLASSIFICATIONS[reference["classification"]],
        "buckets": buckets,
        "quartiles": quartiles,
        "training_composition": composition,
        "relative_gates": gates.GATES,
        "baseline": CANDIDATES[0],
        "candidate": CANDIDATES[1],
        "baseline_cumulative_updates": 2496,
        "candidate_cumulative_updates": 2496,
        "shared_starting_updates": 1536,
        "added_optimizer_steps_each": 960,
        "evaluation_rows": 128,
        "fresh_optimizer_each": True,
        "optimizer_state_resumed": False,
        "absolute_references_descriptive_only": True,
        "execution_acceptance_required": True,
        "mechanism_identified": False,
        "intervention_includes_training_composition_and_order": True,
        "helper_sha256s": {name: value[1] for name, value in HELPERS.items()},
        **FLAGS,
    }
