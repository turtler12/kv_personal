"""Frozen relative gates plus descriptive TRAIN evidence for one repeat pass.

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
CANDIDATES = ("accepted_endpoint_01536", "repeat_pass_endpoint_02496")
SCOPES = ("dev", "train")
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
    "OLMO_GRANITE_ROUTE_GENERALIZATION_SUPPORTED": "REPEAT_PASS_RELATIVE_EVIDENCE_SUPPORTED",
    "OLMO_GRANITE_ROUTE_HARMFUL_TRADEOFF": "REPEAT_PASS_HARMFUL_TRADEOFF",
    "OLMO_GRANITE_ROUTE_GENERALIZATION_NOT_SUPPORTED": "REPEAT_PASS_NOT_SUPPORTED",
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
    module = types.ModuleType("repeat_pass_" + name)
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def _validate_scope(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    cases: Sequence[Mapping[str, Any]],
    scope: str,
    validator: Any,
) -> list[dict[str, str]]:
    if set(rows) != set(CANDIDATES):
        raise ComparisonError("candidate inventory changed")
    cohort = validator._cohort(cases)
    natives: dict[str, tuple[int, str]] = {}
    selections: dict[str, Any] = {}
    fields = {"case_id", "article_sha256", "bucket", "parity", "arms", *FLAGS}
    if scope == "train":
        fields |= {"scope", "selection", "granite_prefix_quantile_stratum"}
    for candidate in CANDIDATES:
        if len(rows[candidate]) != 64:
            raise ComparisonError("expected exactly64 rows per scope and candidate")
        for row, expected, case in zip(rows[candidate], cohort, cases, strict=True):
            if set(row) != fields:
                raise ComparisonError("measurement fields changed")
            if scope == "train":
                selection = row["selection"]
                if (
                    row["scope"] != "training_fit_diagnostic"
                    or row["granite_prefix_quantile_stratum"] != expected["quartile"]
                    or not isinstance(selection, Mapping)
                    or selection.get("case_id") != expected["case_id"]
                    or selection.get("article_sha256") != expected["article_sha256"]
                    or selection.get("prefix_bucket") != expected["bucket"]
                    or selection.get("granite_prefix_quantile_stratum")
                    != expected["quartile"]
                    or selection.get("render_checks") != case.get("render_checks")
                    or selection.get("case_record_sha256") != validator.canonical(case)
                ):
                    raise ComparisonError("frozen TRAIN selection changed")
                previous = selections.setdefault(expected["case_id"], selection)
                if previous != selection:
                    raise ComparisonError("candidate TRAIN selections differ")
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


def summarize(
    rows_by_scope: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    frozen_cases: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    if set(rows_by_scope) != set(SCOPES) or set(frozen_cases) != set(SCOPES):
        raise ComparisonError("DEV and TRAIN scope inventory changed")
    validator, gates = _helper("validation"), _helper("gates")
    cohorts = {
        scope: _validate_scope(
            rows_by_scope[scope], frozen_cases[scope], scope, validator
        )
        for scope in SCOPES
    }
    for key in ("case_id", "article_sha256"):
        if {r[key] for r in cohorts["train"]} & {r[key] for r in cohorts["dev"]}:
            raise ComparisonError("DEV and TRAIN identities overlap")
    summaries = {}
    for scope in SCOPES:
        rows, cohort = rows_by_scope[scope], cohorts[scope]
        buckets, quartiles = {}, {}
        reference = gates.summarize(
            {"initialized_start": rows[CANDIDATES[0]], "endpoint": rows[CANDIDATES[1]]}
        )
        for bucket in BUCKETS:
            selected = {
                name: [r for r in rows[name] if r["bucket"] == bucket]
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
                    r["case_id"]
                    for r in cohort
                    if r["bucket"] == bucket and r["quartile"] == quartile
                }
                quartiles[bucket][quartile] = _pair(
                    {
                        name: [r for r in rows[name] if r["case_id"] in ids]
                        for name in CANDIDATES
                    }
                )
        summaries[scope] = {
            "classification": CLASSIFICATIONS[reference["classification"]]
            if scope == "dev"
            else "TRAIN_FIT_DIAGNOSTIC_COMPLETE_UNQUALIFIED",
            "buckets": buckets,
            "quartiles": quartiles,
            "relative_gates_descriptive_only": scope == "train",
            "absolute_references_descriptive_only": True,
            **FLAGS,
        }
    return {
        "schema": "qwen-granite-repeat-pass-comparison/v1",
        "classification": summaries["dev"]["classification"],
        "scopes": summaries,
        "relative_gates": gates.GATES,
        "baseline": CANDIDATES[0],
        "candidate": CANDIDATES[1],
        "baseline_cumulative_updates": 1536,
        "candidate_cumulative_updates": 2496,
        "added_optimizer_steps": 960,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        "execution_acceptance_required": True,
        "mechanism_identified": False,
        "helper_sha256s": {name: value[1] for name, value in HELPERS.items()},
        **FLAGS,
    }
