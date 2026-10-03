#!/usr/bin/env python3
"""Independently audit a completed grouped-pipeline final evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
DEFAULT_FINAL_CASES = HERE / "final-cases.json"
DEFAULT_FINAL_MANIFEST = HERE / "final-manifest.json"
DEFAULT_ORIGINAL_PROTOCOL = (
    HERE.parent
    / "cross-family-scale-20261001"
    / "remote-evidence"
    / "campaign-v2"
    / "14b-full"
)
EXPECTED_BUCKETS = (128, 256, 512, 1024, 2048, 4096, 8192)
EXPECTED_PER_BUCKET = 64
EXPECTED_CASES = EXPECTED_PER_BUCKET * len(EXPECTED_BUCKETS)
EXPECTED_REPEATS = 3
EXPECTED_DEV_COUNT_PER_BUCKET = 2
EXPECTED_QUESTIONS_PER_DEV_CASE = 8
EXPECTED_DEV_CASES = 64
KNOWN_CORE_ORDER = ("native", "original_serial", "serial_tf32", "mapped")
CONTROL_ARMS = ("wrong_source", "source_zero")
DEV_METHODS = (
    "native",
    "original_serial",
    "serial_tf32",
    "manual_sync",
    "group2_fp32",
    "group8_fp32",
    "group2_tf32",
    "group8_tf32",
)
PIPELINE_CANDIDATES = (
    "group2_fp32",
    "group8_fp32",
    "group2_tf32",
    "group8_tf32",
)


class AuditError(ValueError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path, expected: type | tuple[type, ...] = dict) -> Any:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditError(f"cannot read {path}: {exc}") from exc
    if not isinstance(value, expected):
        raise AuditError(f"{path} has unexpected JSON type")
    return value


def _jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditError(f"cannot read {path}: {exc}") from exc
    if any(not isinstance(row, dict) for row in rows):
        raise AuditError(f"{path} contains a non-object row")
    return rows


def _normalized(value: Any) -> str:
    if not isinstance(value, str):
        raise AuditError("answer fields must be strings")
    return value.casefold().strip().strip(". !\n")


def _finite(value: Any, *, positive: bool = False) -> bool:
    valid = (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )
    return valid and (not positive or float(value) > 0)


def _same_number(actual: Any, expected: float) -> bool:
    return _finite(actual) and math.isclose(
        float(actual), expected, rel_tol=1e-9, abs_tol=1e-9
    )


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise AuditError("metric group is empty")
    return {
        "unique_case_count": len({row["case"] for row in rows if row["repeat"] == 0}),
        "timing_observation_count": len(rows),
        "correct": sum(bool(row["correct"]) for row in rows if row["repeat"] == 0),
        "accuracy": statistics.fmean(
            bool(row["correct"]) for row in rows if row["repeat"] == 0
        ),
        "all_finite_logits": all(bool(row["finite_logits"]) for row in rows),
        "median_first_forward_ms": float(
            statistics.median(float(row["first_forward_ms"]) for row in rows)
        ),
        "median_completion_ms": float(
            statistics.median(float(row["completion_ms"]) for row in rows)
        ),
    }


def _paired(
    indexed: dict[tuple[str, int, str], dict[str, Any]],
    case_ids: list[str],
    reference: str,
) -> dict[str, Any]:
    pairs = []
    for case_id in case_ids:
        for repeat in range(EXPECTED_REPEATS):
            mapped = indexed[(case_id, repeat, "mapped")]
            baseline = indexed[(case_id, repeat, reference)]
            baseline_ms = float(baseline["first_forward_ms"])
            mapped_ms = float(mapped["first_forward_ms"])
            pairs.append(
                {
                    "first_forward_delta_ms": mapped_ms - baseline_ms,
                    "completion_delta_ms": float(mapped["completion_ms"])
                    - float(baseline["completion_ms"]),
                    "first_forward_percent_saved": 100.0
                    * (1.0 - mapped_ms / baseline_ms),
                }
            )
    return {
        "pair_count": len(pairs),
        "median_first_forward_delta_ms": float(
            statistics.median(pair["first_forward_delta_ms"] for pair in pairs)
        ),
        "median_completion_delta_ms": float(
            statistics.median(pair["completion_delta_ms"] for pair in pairs)
        ),
        "median_first_forward_percent_saved": float(
            statistics.median(
                pair["first_forward_percent_saved"] for pair in pairs
            )
        ),
    }


def _compare_summary(
    reported: dict[str, Any],
    selected: str,
    arm_metrics: dict[str, Any],
    per_bucket: dict[str, Any],
    paired: dict[str, Any],
) -> list[str]:
    mismatches: list[str] = []
    if reported.get("selected_pipeline") != selected:
        mismatches.append("selected_pipeline")
    if reported.get("repeats") != EXPECTED_REPEATS:
        mismatches.append("repeats")
    for arm, expected in arm_metrics.items():
        candidate = reported.get("arms", {}).get(arm, {})
        for field in (
            "unique_case_count",
            "timing_observation_count",
            "accuracy",
            "all_finite_logits",
            "median_first_forward_ms",
            "median_completion_ms",
        ):
            actual = candidate.get(field)
            value = expected[field]
            equal = actual == value if isinstance(value, (bool, int)) else _same_number(actual, value)
            if not equal:
                mismatches.append(f"arms.{arm}.{field}")
    for bucket, expected_bucket in per_bucket.items():
        candidate_bucket = reported.get("per_bucket", {}).get(bucket, {})
        for arm, expected in expected_bucket["arms"].items():
            candidate = candidate_bucket.get("arms", {}).get(arm, {})
            for field in (
                "unique_case_count",
                "timing_observation_count",
                "accuracy",
                "all_finite_logits",
                "median_first_forward_ms",
                "median_completion_ms",
            ):
                actual = candidate.get(field)
                value = expected[field]
                equal = actual == value if isinstance(value, (bool, int)) else _same_number(actual, value)
                if not equal:
                    mismatches.append(f"per_bucket.{bucket}.{arm}.{field}")
    for reference, expected in paired.items():
        candidate = reported.get(f"paired_mapped_vs_{reference}", {})
        for field in (
            "pair_count",
            "median_first_forward_delta_ms",
            "median_completion_delta_ms",
        ):
            actual = candidate.get(field)
            value = expected[field]
            equal = actual == value if isinstance(value, int) else _same_number(actual, value)
            if not equal:
                mismatches.append(f"paired_mapped_vs_{reference}.{field}")
    return mismatches


def _audit_development(
    result_dir: Path,
    checkpoint_sha: str,
    final_sha: str,
    expected_cases: list[tuple[str, Any]],
) -> tuple[str, dict[str, Any]]:
    rows_path = result_dir / "development" / "rows.jsonl"
    summary_path = result_dir / "development" / "summary.json"
    selection_path = result_dir / "selection.json"
    rows = _jsonl(rows_path)
    summary = _json(summary_path)
    selection = _json(selection_path)
    if not rows:
        raise AuditError("development rows are empty")

    expected_case_ids = [case_id for case_id, _ in expected_cases]
    expected_buckets = dict(expected_cases)
    if len(expected_case_ids) != len(set(expected_case_ids)):
        raise AuditError("frozen development expansion produced duplicate ids")
    indexed: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in rows:
        case_id = row.get("case")
        repeat = row.get("repeat")
        method = row.get("method")
        if (
            not isinstance(case_id, str)
            or not isinstance(repeat, int)
            or isinstance(repeat, bool)
            or not isinstance(method, str)
        ):
            raise AuditError("development row has invalid case/repeat/method key")
        key = (case_id, repeat, method)
        if key in indexed:
            raise AuditError(f"duplicate development row {key}")
        indexed[key] = row
        if method not in DEV_METHODS or repeat not in range(EXPECTED_REPEATS):
            raise AuditError(f"unexpected development row {key}")
        if case_id not in expected_buckets:
            raise AuditError(f"unexpected development case {case_id!r}")
        if row.get("bucket") != expected_buckets[case_id]:
            raise AuditError(f"development bucket mismatch for {case_id!r}")
        if row.get("stage") != "development":
            raise AuditError("non-development row leaked into selection evidence")
        if row.get("checkpoint_sha256") != checkpoint_sha:
            raise AuditError(f"development checkpoint mismatch for {key}")
        if row.get("finite_logits") is not True:
            raise AuditError(f"nonfinite development logits for {key}")
        if not _finite(row.get("first_forward_ms"), positive=True):
            raise AuditError(f"invalid development latency for {key}")
        if not isinstance(row.get("generated_tokens"), list) or not isinstance(
            row.get("terminated"), bool
        ):
            raise AuditError(f"invalid development behavior fields for {key}")
        if not _finite(row.get("serial_max_abs_logit_diff")):
            raise AuditError(f"invalid development serial logit difference for {key}")

    expected_keys = {
        (case_id, repeat, method)
        for case_id in expected_case_ids
        for repeat in range(EXPECTED_REPEATS)
        for method in DEV_METHODS
    }
    if set(indexed) != expected_keys:
        raise AuditError(
            "development coverage mismatch: "
            f"missing={len(expected_keys - set(indexed))}, "
            f"extra={len(set(indexed) - expected_keys)}"
        )

    for repeat in range(EXPECTED_REPEATS):
        for case_index, case_id in enumerate(expected_case_ids):
            offset = (repeat + case_index) % len(DEV_METHODS)
            expected_order = DEV_METHODS[offset:] + DEV_METHODS[:offset]
            case_rows = [
                indexed[(case_id, repeat, method)] for method in DEV_METHODS
            ]
            if any(
                not isinstance(row.get("order_index"), int)
                or isinstance(row.get("order_index"), bool)
                for row in case_rows
            ) or {row["order_index"] for row in case_rows} != set(
                range(len(DEV_METHODS))
            ):
                raise AuditError(
                    f"invalid development order index for {case_id} repeat {repeat}"
                )
            actual_order = tuple(
                row["method"]
                for row in sorted(case_rows, key=lambda row: row["order_index"])
            )
            if actual_order != expected_order:
                raise AuditError(
                    f"development rotation mismatch for {case_id} repeat {repeat}"
                )

    recomputed: dict[str, dict[str, Any]] = {}
    for method in DEV_METHODS:
        method_rows = [row for row in rows if row["method"] == method]
        exact_values = []
        for row in method_rows:
            reference = indexed[(row["case"], row["repeat"], "original_serial")]
            exact = (
                row["generated_tokens"] == reference["generated_tokens"]
                and row["terminated"] == reference["terminated"]
            )
            if row.get("serial_token_exact") is not exact:
                raise AuditError(
                    f"stored development parity mismatch for {row['case']} "
                    f"repeat {row['repeat']} {method}"
                )
            exact_values.append(exact)
        recomputed[method] = {
            "row_count": len(method_rows),
            "serial_behavior_exact": all(exact_values),
            "all_finite_logits": all(row["finite_logits"] is True for row in method_rows),
            "max_abs_logit_diff": max(
                float(row["serial_max_abs_logit_diff"]) for row in method_rows
            ),
            "median_first_forward_ms": float(
                statistics.median(
                    float(row["first_forward_ms"]) for row in method_rows
                )
            ),
        }
        candidate = summary.get("methods", {}).get(method, {})
        for field, expected in recomputed[method].items():
            actual = candidate.get(field)
            equal = actual == expected if isinstance(expected, (bool, int)) else _same_number(actual, expected)
            if not equal:
                raise AuditError(f"development summary mismatch: {method}.{field}")

    eligible = [
        (recomputed[name]["median_first_forward_ms"], name)
        for name in PIPELINE_CANDIDATES
        if recomputed[name]["serial_behavior_exact"]
        and recomputed[name]["all_finite_logits"]
        and math.isfinite(recomputed[name]["max_abs_logit_diff"])
    ]
    if not eligible:
        raise AuditError("no development pipeline candidate is eligible")
    selected = min(eligible)[1]
    if summary.get("selection", {}).get("selected") != selected:
        raise AuditError("development summary selected a different candidate")
    if selection.get("selected") != selected:
        raise AuditError("selection.json differs from independently recomputed winner")
    if selection.get("checkpoint_sha256") != checkpoint_sha:
        raise AuditError("development selection checkpoint mismatch")
    if selection.get("final_cases_sha256") != final_sha:
        raise AuditError("development selection final-manifest mismatch")
    if selection.get("rule") != summary.get("selection", {}).get("rule"):
        raise AuditError("development selection rule differs from summary")
    return selected, {
        "case_count": len(expected_case_ids),
        "methods": recomputed,
        "eligible_candidates": [name for _, name in sorted(eligible)],
        "selected": selected,
        "rows_sha256": _sha256(rows_path),
        "summary_sha256": _sha256(summary_path),
        "selection_sha256": _sha256(selection_path),
    }


def _expected_development_cases(
    original_protocol: Path, dev_count: int
) -> list[tuple[str, Any]]:
    if dev_count != EXPECTED_DEV_COUNT_PER_BUCKET:
        raise AuditError(
            "config argument 'dev_count' differs from "
            f"{EXPECTED_DEV_COUNT_PER_BUCKET!r}"
        )
    dev_cases = _json(original_protocol / "dev-cases.json", list)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for case in dev_cases:
        if not isinstance(case, dict):
            raise AuditError("frozen development manifest contains a non-object case")
        grouped.setdefault(str(case.get("bucket", "unbucketed")), []).append(case)
    selected = [
        case
        for bucket in sorted(grouped)
        for case in grouped[bucket][:dev_count]
    ]
    expected: list[tuple[str, Any]] = []
    for case in selected:
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id:
            raise AuditError("frozen development cases require nonempty string ids")
        for question in range(EXPECTED_QUESTIONS_PER_DEV_CASE):
            expected.append((f"{case_id}-q{question}", case.get("bucket")))
    if len(expected) != EXPECTED_DEV_CASES:
        raise AuditError("frozen development manifest lacks required cases per bucket")
    return expected


def audit(
    result_dir: Path,
    final_cases_path: Path,
    final_manifest_path: Path,
    original_protocol: Path,
    frozen_selection_path: Path | None = None,
) -> dict[str, Any]:
    if (result_dir / "FAILED.json").exists():
        raise AuditError("result contains FAILED.json")
    if not (result_dir / "DONE.json").is_file():
        raise AuditError("DONE.json is required; partial results are not auditable")

    done = _json(result_dir / "DONE.json")
    config = _json(result_dir / "config.json")
    result_manifest = _json(result_dir / "final" / "manifest.json")
    reported = _json(result_dir / "final" / "summary.json")
    cases = _json(final_cases_path, list)
    local_manifest = _json(final_manifest_path)

    if len(cases) != EXPECTED_CASES:
        raise AuditError(f"expected {EXPECTED_CASES} frozen final cases")
    ids = [case.get("id") for case in cases]
    if any(not isinstance(case_id, str) or not case_id for case_id in ids):
        raise AuditError("frozen final cases require nonempty string ids")
    if len(set(ids)) != EXPECTED_CASES:
        raise AuditError("frozen final case ids are not unique")
    bucket_counts = Counter(case.get("bucket") for case in cases)
    if bucket_counts != Counter(
        {bucket: EXPECTED_PER_BUCKET for bucket in EXPECTED_BUCKETS}
    ):
        raise AuditError(f"unexpected final bucket counts: {dict(bucket_counts)}")
    base_ids = {case.get("base_id") for case in cases}
    if None in base_ids or len(base_ids) != EXPECTED_PER_BUCKET:
        raise AuditError("expected 64 fact sets reused across seven length buckets")
    for base_id in base_ids:
        if {
            case["bucket"] for case in cases if case.get("base_id") == base_id
        } != set(EXPECTED_BUCKETS):
            raise AuditError(f"fact set {base_id!r} does not cover all buckets")
    cases_by_id = {case["id"]: case for case in cases}

    final_sha = _sha256(final_cases_path)
    if local_manifest.get("sha256") != final_sha:
        raise AuditError("local final-manifest hash mismatch")
    if config.get("final_cases_sha256") != final_sha:
        raise AuditError("config used a different frozen final manifest")
    if result_manifest.get("input_sha256") != final_sha:
        raise AuditError("result manifest used a different frozen final manifest")
    selected_ids = result_manifest.get("selected_ids")
    expected_selected_ids = [
        case["id"]
        for bucket in sorted({str(case["bucket"]) for case in cases})
        for case in cases
        if str(case["bucket"]) == bucket
    ]
    if selected_ids != expected_selected_ids:
        raise AuditError("final manifest order/ids differ from frozen bucket selection")
    ids = expected_selected_ids

    frozen = _json(original_protocol / "frozen-heldout.json")
    checkpoint_sha = frozen.get("checkpoint_sha256")
    if not isinstance(checkpoint_sha, str):
        raise AuditError("original protocol lacks checkpoint hash")
    for label, value in (
        ("config", config.get("checkpoint_sha256")),
        ("manifest", result_manifest.get("checkpoint_sha256")),
        ("DONE", done.get("checkpoint_sha256")),
    ):
        if value != checkpoint_sha:
            raise AuditError(f"{label} checkpoint differs from frozen checkpoint")
    protocol_names = (
        "config.json",
        "selection.json",
        "frozen-heldout.json",
        "train-cases.json",
        "dev-cases.json",
        "test-cases.json",
        "warmup-cases.json",
    )
    protocol_hashes = {
        name: _sha256(original_protocol / name) for name in protocol_names
    }
    if config.get("protocol_artifact_sha256") != protocol_hashes:
        raise AuditError("original-protocol hashes differ from frozen local evidence")
    arguments = config.get("arguments", {})
    for field, expected in (
        ("dev_count", EXPECTED_DEV_COUNT_PER_BUCKET),
        ("final_count", EXPECTED_PER_BUCKET),
        ("timing_repeats", EXPECTED_REPEATS),
        ("max_new_tokens", 8),
    ):
        if arguments.get(field) != expected:
            raise AuditError(f"config argument {field!r} differs from {expected!r}")
    if frozen_selection_path is None:
        if arguments.get("stage") != "all" or done.get("stage") != "all":
            raise AuditError("default audit requires the development-selected all-stage protocol")
        expected_dev_cases = _expected_development_cases(
            original_protocol, arguments["dev_count"]
        )
        selected, development = _audit_development(
            result_dir, checkpoint_sha, final_sha, expected_dev_cases
        )
    else:
        frozen_selection = _json(frozen_selection_path)
        selected = frozen_selection.get("selected")
        if not isinstance(selected, str) or selected not in PIPELINE_CANDIDATES:
            raise AuditError("external frozen selection is not a predeclared candidate")
        if frozen_selection.get("checkpoint_sha256") != checkpoint_sha:
            raise AuditError("external frozen selection checkpoint mismatch")
        if frozen_selection.get("final_cases_sha256") != final_sha:
            raise AuditError("external frozen selection final-manifest mismatch")
        development = {
            "mode": "external_frozen_selection",
            "selected": selected,
            "selection_sha256": _sha256(frozen_selection_path),
        }
    if done.get("selected_pipeline") != selected:
        raise AuditError("DONE selected pipeline differs from recomputed development winner")
    if result_manifest.get("selected_pipeline") != selected:
        raise AuditError("final manifest pipeline differs from development winner")
    if reported.get("selected_pipeline") != selected:
        raise AuditError("reported final pipeline differs from development winner")

    rows_path = result_dir / "final" / "rows.jsonl"
    rows = _jsonl(rows_path)
    reported_arms = tuple(reported.get("arms", {}))
    core_arms = tuple(arm for arm in KNOWN_CORE_ORDER if arm in reported_arms)
    controls = tuple(arm for arm in CONTROL_ARMS if arm in reported_arms)
    if not {"native", "original_serial", "mapped"}.issubset(core_arms):
        raise AuditError("final summary lacks required core methods")
    if set(controls) != set(CONTROL_ARMS):
        raise AuditError("final summary lacks required controls")
    if set(reported_arms) != set(core_arms) | set(controls):
        raise AuditError("final summary contains unsupported undeclared arms")

    expected_keys = {
        (case_id, repeat, arm)
        for case_id in ids
        for repeat in range(EXPECTED_REPEATS)
        for arm in core_arms
    } | {(case_id, 0, arm) for case_id in ids for arm in controls}
    indexed: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in rows:
        case_id = row.get("case")
        repeat = row.get("repeat")
        arm = row.get("arm")
        if (
            not isinstance(case_id, str)
            or not isinstance(repeat, int)
            or isinstance(repeat, bool)
            or not isinstance(arm, str)
        ):
            raise AuditError("final row has invalid case/repeat/arm key")
        key = (case_id, repeat, arm)
        if key in indexed:
            raise AuditError(f"duplicate final row {key}")
        indexed[key] = row
        if case_id not in cases_by_id or key not in expected_keys:
            raise AuditError(f"unexpected final row {key}")
        case = cases_by_id[case_id]
        if row.get("bucket") != case["bucket"]:
            raise AuditError(f"bucket mismatch for {case_id}")
        if row.get("stage") != "fresh_final":
            raise AuditError("warmup/development row leaked into final evidence")
        if row.get("checkpoint_sha256") != checkpoint_sha:
            raise AuditError(f"row checkpoint mismatch for {key}")
        expected_gold = case["wrong_answer"] if arm == "wrong_source" else case["answer"]
        if row.get("gold") != expected_gold:
            raise AuditError(f"gold mismatch for {key}")
        if not isinstance(row.get("terminated"), bool):
            raise AuditError(f"invalid termination flag for {key}")
        recomputed = row["terminated"] and _normalized(row.get("answer")) == _normalized(
            expected_gold
        )
        if row.get("correct") is not recomputed:
            raise AuditError(f"stored correctness mismatch for {key}")
        if row.get("finite_logits") is not True:
            raise AuditError(f"nonfinite logits for {key}")
        if not _finite(row.get("first_forward_ms"), positive=True):
            raise AuditError(f"invalid first-forward latency for {key}")
        if not _finite(row.get("completion_ms"), positive=True):
            raise AuditError(f"invalid completion latency for {key}")
        if float(row["completion_ms"]) < float(row["first_forward_ms"]):
            raise AuditError(f"completion precedes first-forward for {key}")
        if arm in core_arms:
            if not isinstance(row.get("generated_tokens"), list):
                raise AuditError(f"missing generated tokens for {key}")
        else:
            for field in (
                "serial_token_exact",
                "serial_max_abs_logit_diff",
                "matched_serial_token_exact",
                "matched_serial_max_abs_logit_diff",
            ):
                if row.get(field) is not None:
                    raise AuditError(f"control row unexpectedly reports {field} for {key}")
    if set(indexed) != expected_keys:
        raise AuditError(
            f"final row coverage mismatch: missing={len(expected_keys - set(indexed))}, "
            f"extra={len(set(indexed) - expected_keys)}"
        )

    position_counts: Counter[tuple[str, int]] = Counter()
    for case_index, case_id in enumerate(ids):
        for repeat in range(EXPECTED_REPEATS):
            expected_order = core_arms[
                (repeat + case_index) % len(core_arms) :
            ] + core_arms[: (repeat + case_index) % len(core_arms)]
            actual_order = tuple(
                row["arm"]
                for row in sorted(
                    (indexed[(case_id, repeat, arm)] for arm in core_arms),
                    key=lambda row: row["order_index"],
                )
            )
            if actual_order != expected_order:
                raise AuditError(f"unbalanced timing order for {case_id} repeat {repeat}")
            for position, arm in enumerate(actual_order):
                position_counts[(arm, position)] += 1
            original = indexed[(case_id, repeat, "original_serial")]
            mapped = indexed[(case_id, repeat, "mapped")]
            exact = (
                mapped["generated_tokens"] == original["generated_tokens"]
                and mapped["terminated"] == original["terminated"]
            )
            if mapped.get("serial_token_exact") is not exact:
                raise AuditError(f"stored serial parity mismatch for {case_id} repeat {repeat}")
            if not _finite(mapped.get("serial_max_abs_logit_diff")):
                raise AuditError(f"invalid serial logit difference for {case_id}")
            matched_name = mapped.get("matched_serial_reference")
            if matched_name not in core_arms:
                raise AuditError(f"unknown matched serial reference {matched_name!r}")
            matched = indexed[(case_id, repeat, matched_name)]
            matched_exact = (
                mapped["generated_tokens"] == matched["generated_tokens"]
                and mapped["terminated"] == matched["terminated"]
            )
            if mapped.get("matched_serial_token_exact") is not matched_exact:
                raise AuditError(f"stored matched parity mismatch for {case_id} repeat {repeat}")
            if not _finite(mapped.get("matched_serial_max_abs_logit_diff")):
                raise AuditError(f"invalid matched logit difference for {case_id}")
    expected_position_count = EXPECTED_CASES * EXPECTED_REPEATS // len(core_arms)
    if any(
        position_counts[(arm, position)] != expected_position_count
        for arm in core_arms
        for position in range(len(core_arms))
    ):
        raise AuditError("core methods are not balanced across timing positions")

    arm_metrics = {
        arm: _metrics([row for row in rows if row["arm"] == arm])
        for arm in (*core_arms, *controls)
    }
    per_bucket = {
        str(bucket): {
            "arms": {
                arm: _metrics(
                    [
                        row
                        for row in rows
                        if row["arm"] == arm and row["bucket"] == bucket
                    ]
                )
                for arm in (*core_arms, *controls)
            }
        }
        for bucket in EXPECTED_BUCKETS
    }
    paired = {
        reference: _paired(indexed, ids, reference)
        for reference in core_arms
        if reference != "mapped"
    }
    summary_mismatches = _compare_summary(
        reported, selected, arm_metrics, per_bucket, paired
    )
    matched_reference = "serial_tf32" if selected.endswith("_tf32") else "original_serial"
    matched_reported = reported.get("paired_mapped_vs_matched_serial", {})
    for field in (
        "pair_count",
        "median_first_forward_delta_ms",
        "median_completion_delta_ms",
    ):
        expected = paired[matched_reference][field]
        actual = matched_reported.get(field)
        equal = actual == expected if isinstance(expected, int) else _same_number(actual, expected)
        if not equal:
            summary_mismatches.append(f"paired_mapped_vs_matched_serial.{field}")
    if summary_mismatches:
        raise AuditError(f"reported final summary mismatch: {summary_mismatches}")

    gates = {
        "native_accuracy_at_least_95pct": arm_metrics["native"]["accuracy"] >= 0.95,
        "mapped_accuracy_gap_at_most_5pp": arm_metrics["mapped"]["accuracy"]
        >= arm_metrics["original_serial"]["accuracy"] - 0.05,
        "mapped_serial_behavior_exact": all(
            bool(row["serial_token_exact"])
            for row in rows
            if row["arm"] == "mapped"
        ),
        "mapped_matched_serial_behavior_exact": all(
            bool(row["matched_serial_token_exact"])
            for row in rows
            if row["arm"] == "mapped"
        ),
        "wrong_source_accuracy_at_least_90pct": arm_metrics["wrong_source"][
            "accuracy"
        ]
        >= 0.90,
        "source_zero_accuracy_at_most_40pct": arm_metrics["source_zero"][
            "accuracy"
        ]
        <= 0.40,
    }
    per_bucket_gates: dict[str, dict[str, bool]] = {}
    for bucket in EXPECTED_BUCKETS:
        metrics = per_bucket[str(bucket)]["arms"]
        bucket_rows = [
            row for row in rows if row["bucket"] == bucket and row["arm"] == "mapped"
        ]
        per_bucket_gates[str(bucket)] = {
            "native_accuracy_at_least_95pct": metrics["native"]["accuracy"] >= 0.95,
            "mapped_accuracy_gap_at_most_5pp": metrics["mapped"]["accuracy"]
            >= metrics["original_serial"]["accuracy"] - 0.05,
            "mapped_serial_behavior_exact": all(
                bool(row["serial_token_exact"]) for row in bucket_rows
            ),
            "mapped_matched_serial_behavior_exact": all(
                bool(row["matched_serial_token_exact"]) for row in bucket_rows
            ),
            "wrong_source_accuracy_at_least_90pct": metrics["wrong_source"][
                "accuracy"
            ]
            >= 0.90,
            "source_zero_accuracy_at_most_40pct": metrics["source_zero"][
                "accuracy"
            ]
            <= 0.40,
        }

    return {
        "validation_passed": True,
        "quality_acceptance_passed": all(gates.values())
        and all(all(values.values()) for values in per_bucket_gates.values()),
        "scope": {
            "case_ids": EXPECTED_CASES,
            "fact_sets_reused_across_lengths": EXPECTED_PER_BUCKET,
            "buckets": list(EXPECTED_BUCKETS),
            "cases_per_bucket": EXPECTED_PER_BUCKET,
            "timing_repeats": EXPECTED_REPEATS,
            "core_methods": list(core_arms),
            "controls": list(controls),
            "selected_pipeline": selected,
            "checkpoint_sha256": checkpoint_sha,
        },
        "quality_gates": gates,
        "development_selection": development,
        "per_bucket_quality_gates": per_bucket_gates,
        "arms": arm_metrics,
        "per_bucket": per_bucket,
        "paired_timing": paired,
        "timing_position_counts": {
            f"{arm}@{position}": position_counts[(arm, position)]
            for arm in core_arms
            for position in range(len(core_arms))
        },
        "reported_summary_matches": True,
        "hashes": {
            "DONE.json": _sha256(result_dir / "DONE.json"),
            "config.json": _sha256(result_dir / "config.json"),
            "final/manifest.json": _sha256(result_dir / "final" / "manifest.json"),
            "final/rows.jsonl": _sha256(rows_path),
            "final/summary.json": _sha256(result_dir / "final" / "summary.json"),
            "final-cases.json": final_sha,
            "final-manifest.json": _sha256(final_manifest_path),
            **{
                f"original-protocol/{name}": digest
                for name, digest in protocol_hashes.items()
            },
            **(
                {"external-frozen-selection.json": _sha256(frozen_selection_path)}
                if frozen_selection_path is not None
                else {}
            ),
            **(
                {"selection.json": _sha256(result_dir / "selection.json")}
                if (result_dir / "selection.json").is_file()
                else {}
            ),
        },
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", required=True, type=Path)
    parser.add_argument("--final-cases", type=Path, default=DEFAULT_FINAL_CASES)
    parser.add_argument("--final-manifest", type=Path, default=DEFAULT_FINAL_MANIFEST)
    parser.add_argument(
        "--frozen-selection",
        type=Path,
        help="Optional selection artifact for a future final-only run. By default, recompute this run's development selection.",
    )
    parser.add_argument(
        "--original-protocol", type=Path, default=DEFAULT_ORIGINAL_PROTOCOL
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Defaults to RESULT_DIR/independent-validation.json; use '-' for stdout.",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    output = args.output or args.result_dir / "independent-validation.json"
    try:
        result = audit(
            args.result_dir,
            args.final_cases,
            args.final_manifest,
            args.original_protocol,
            args.frozen_selection,
        )
    except AuditError as exc:
        result = {"validation_passed": False, "error": str(exc)}
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if str(output) != "-":
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x") as stream:
            stream.write(payload)
    print(payload, end="")
    return 0 if result.get("validation_passed") else 1


if __name__ == "__main__":
    sys.exit(main())
