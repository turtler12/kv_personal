"""Project accepted evaluation rows into the frozen comparator row contract.

The evaluation producer intentionally omitted three redundant top-level fields.
This module restores only those fields from already accepted metadata.  It does
not calculate metrics, alter arm evidence, or apply comparison gates.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Mapping, Sequence


CANDIDATES = (
    "fixed_primary_control_endpoint_02048",
    "independent_rank64_treatment_endpoint_02048",
)
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
ROW_KEYS = {
    "case_id",
    "article_sha256",
    "bucket",
    "parity",
    "arms",
    *FLAGS,
}
ADDED_KEYS = {
    "candidate",
    "granite_prefix_quantile_stratum",
    "native_reference",
}
QUARTILES = {"q1", "q2", "q3", "q4"}


class ProjectionError(ValueError):
    """Accepted metadata cannot be projected without contradiction."""


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _binding(value: Any, label: str) -> dict[str, Any]:
    if (
        not isinstance(value, Mapping)
        or set(value) != {"path", "bytes", "sha256"}
        or not isinstance(value.get("path"), str)
        or not value["path"]
        or type(value.get("bytes")) is not int
        or value["bytes"] <= 0
        or not _sha256(value.get("sha256"))
    ):
        raise ProjectionError(f"{label} binding changed")
    return dict(value)


def project_comparison_inputs(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    accepted_result: Mapping[str, Any],
    frozen_dev_cases: Sequence[Mapping[str, Any]],
    native_references: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Add exactly the three comparator metadata fields to accepted rows."""

    if (
        accepted_result.get("schema")
        != "olmo-granite-primary-capacity-evaluation-result/v1"
        or accepted_result.get("candidate_order") != list(CANDIDATES)
        or set(accepted_result.get("evaluations", {})) != set(CANDIDATES)
        or accepted_result.get("evaluation_rows") != 128
        or set(rows) != set(CANDIDATES)
    ):
        raise ProjectionError("accepted candidate inventory changed")
    if len(frozen_dev_cases) != 64:
        raise ProjectionError("frozen DEV inventory changed")
    case_rows: dict[str, Mapping[str, Any]] = {}
    case_order: list[str] = []
    for case in frozen_dev_cases:
        case_id = case.get("id")
        quartile = case.get("granite_prefix_quantile_stratum")
        if (
            not isinstance(case_id, str)
            or not case_id
            or case_id in case_rows
            or quartile not in QUARTILES
            or not _sha256(case.get("article_sha256"))
        ):
            raise ProjectionError("frozen DEV metadata changed")
        case_rows[case_id] = case
        case_order.append(case_id)

    if (
        native_references.get("schema")
        != "olmo-granite-primary-capacity-native-reference-manifest/v1"
        or native_references.get("files") != 64
        or native_references.get("records") is None
        or len(native_references["records"]) != 64
        or any(native_references.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ProjectionError("native reference manifest changed")
    native_by_case: dict[str, dict[str, Any]] = {}
    native_order: list[str] = []
    for record in native_references["records"]:
        if not isinstance(record, Mapping):
            raise ProjectionError("native reference record changed")
        case_id = record.get("case_id")
        if not isinstance(case_id, str) or case_id in native_by_case:
            raise ProjectionError("native reference case inventory changed")
        native_by_case[case_id] = _binding(record.get("file"), "native reference")
        native_order.append(case_id)
    if native_order != case_order:
        raise ProjectionError("native reference order changed")

    projected: dict[str, list[dict[str, Any]]] = {}
    for candidate in CANDIDATES:
        values = rows[candidate]
        evaluation = accepted_result["evaluations"][candidate]
        if (
            not isinstance(evaluation, Mapping)
            or evaluation.get("label") != candidate
            or evaluation.get("rows") != 64
            or evaluation.get("case_ids") != case_order
            or len(values) != 64
        ):
            raise ProjectionError("accepted evaluation order changed")
        output: list[dict[str, Any]] = []
        for row, case_id in zip(values, case_order, strict=True):
            if not isinstance(row, Mapping) or set(row) != ROW_KEYS:
                raise ProjectionError("producer row contract changed")
            case = case_rows[case_id]
            if (
                row.get("case_id") != case_id
                or row.get("article_sha256") != case.get("article_sha256")
                or row.get("bucket") != case.get("prefix_bucket")
                or any(row.get(key) is not value for key, value in FLAGS.items())
            ):
                raise ProjectionError("producer row contradicts frozen DEV metadata")
            evidence = row.get("arms", {}).get("native_cached", {}).get("evidence", {})
            nested = _binding(
                evidence.get("frozen_native_reference"), "nested native reference"
            )
            expected_native = native_by_case[case_id]
            if nested != expected_native:
                raise ProjectionError("native reference binding contradiction")
            original = _canonical(row)
            item = copy.deepcopy(dict(row))
            item["candidate"] = candidate
            item["granite_prefix_quantile_stratum"] = case[
                "granite_prefix_quantile_stratum"
            ]
            item["native_reference"] = copy.deepcopy(expected_native)
            if set(item) != ROW_KEYS | ADDED_KEYS:
                raise ProjectionError("projection changed the row contract")
            if _canonical({key: item[key] for key in ROW_KEYS}) != original:
                raise ProjectionError("projection changed metrics or evidence")
            output.append(item)
        projected[candidate] = output
    return projected
