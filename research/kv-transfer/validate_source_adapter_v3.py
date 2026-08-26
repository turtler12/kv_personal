#!/usr/bin/env python3
"""Validate and materialize the frozen source-adapter v3 campaign contract.

This utility is CPU-only. It validates the protocol, creates staged (not factorial)
arm plans, checks emitted sample manifests for leakage, selects promotions from a
normalized paired-metrics artifact, and evaluates the normalized 4K kill gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = (
    ROOT / "configs/kv-transfer/qwen3-32b-to-8b-source-adapter-v3-protocol.json"
)
DEFAULT_WINDOWS = (
    ROOT / "configs/kv-transfer/qwen3-32b-to-8b-source-adapter-v3-windows.json"
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ROUND_ORDER = ("architecture", "rank", "anchor", "warmup", "scale")


class ContractError(ValueError):
    """Raised when an artifact violates the frozen campaign contract."""


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ContractError(f"{path}: expected a JSON object")
    return payload


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _round(protocol: Mapping[str, Any], round_id: str) -> dict[str, Any]:
    for item in protocol["successive_halving"]:
        if item["id"] == round_id:
            return dict(item)
    raise ContractError(f"unknown round: {round_id}")


def validate_static(
    protocol: Mapping[str, Any], windows: Mapping[str, Any]
) -> dict[str, Any]:
    _require(
        protocol.get("schema_version") == "qwen3-32b-to-8b-source-adapter-campaign/v3",
        "unexpected protocol schema",
    )
    _require(
        protocol.get("status") == "frozen_not_launched",
        "protocol must remain frozen and unlaunched",
    )
    _require(
        protocol.get("automatic_launch") is False, "automatic launch must be disabled"
    )
    _require(
        protocol.get("campaign_id") == windows.get("campaign_id"), "campaign IDs differ"
    )
    _require(
        windows.get("created_before_measurement") is True,
        "windows were not predeclared",
    )

    source = protocol["models"]["source_prefill_and_native32"]
    target = protocol["models"]["target_decode_and_native8"]
    _require(
        bool(re.fullmatch(r"[0-9a-f]{40}", source["revision"])),
        "source revision is not pinned",
    )
    _require(
        bool(re.fullmatch(r"[0-9a-f]{40}", target["revision"])),
        "target revision is not pinned",
    )
    mapper = protocol["frozen_inputs"]["ridge_mapper"]
    _require(
        bool(SHA256_RE.fullmatch(mapper["sha256"])), "mapper digest is not SHA-256"
    )

    baselines = [item["id"] for item in protocol["fixed_baselines"]]
    _require(
        baselines == ["native8", "ridge", "current_mapped_only_residual", "native32"],
        "fixed baselines changed",
    )
    architectures = {
        item["id"]: item for item in protocol["architecture_screen"]["candidates"]
    }
    _require(
        set(architectures)
        == {
            "mapped_only_residual_control",
            "mapper_source_conditioned_residual",
            "mapper_source_gated_residual",
            "mapper_source_gated_value64",
        },
        "architecture screen is incomplete",
    )
    _require(
        architectures["mapped_only_residual_control"]["feature_mode"] == "base",
        "mapped-only control changed",
    )
    _require(
        architectures["mapper_source_conditioned_residual"]["feature_mode"]
        == "mapper_source_base",
        "mapper source conditioning missing",
    )
    _require(
        architectures["mapper_source_gated_residual"]["residual_kind"] == "gated"
        and architectures["mapper_source_gated_value64"]["residual_kind"]
        == "gated",
        "gated residual must use the gated adapter",
    )
    _require(
        all(
            item["key_rank"] == 4 and item["value_rank"] in {16, 64}
            for item in architectures.values()
        ),
        "architecture reference key/value ranks changed",
    )
    _require(
        architectures["mapper_source_gated_value64"]["value_rank"] == 64,
        "expanded value-capacity arm missing",
    )

    search = protocol["search_space"]
    _require(search["rank"] == [4, 16, 64], "rank search changed")
    _require(
        search["key_value_rank_pairs"] == [[4, 4], [4, 16], [4, 64]],
        "key/value rank pairs changed",
    )
    _require(search["residual_scale"] == [0.1, 0.3, 1.0], "scale search changed")
    _require(
        search["native_anchor_weight"] == [0.0, 0.05, 0.25], "anchor search changed"
    )
    _require(search["kv_warmup_steps"] == [0, 12], "warmup search changed")
    _require(
        search["full_factorial_forbidden"] is True, "full factorial must be forbidden"
    )

    rounds = protocol["successive_halving"]
    _require(
        [item["id"] for item in rounds] == list(ROUND_ORDER),
        "halving round order changed",
    )
    _require(
        all(item["promote_max"] < item["start_max"] for item in rounds),
        "a round does not halve",
    )
    _require(
        _round(protocol, "rank")["values"] == search["key_value_rank_pairs"],
        "rank stage does not cover search",
    )
    _require(
        _round(protocol, "anchor")["values"] == search["native_anchor_weight"],
        "anchor stage does not cover search",
    )
    _require(
        _round(protocol, "warmup")["values"] == search["kv_warmup_steps"],
        "warmup stage does not cover search",
    )
    _require(
        _round(protocol, "scale")["values"] == search["residual_scale"],
        "scale stage does not cover search",
    )
    _require(
        _round(protocol, "scale").get("evaluation_only") is True,
        "scale stage must not retrain",
    )

    numeric = windows["windows"]
    seen_ids: set[str] = set()
    intervals: list[tuple[int, int, str]] = []
    lower_bound = int(windows["prior_data_exclusion"]["minimum_offset_exclusive"])
    for window in numeric:
        window_id = str(window["id"])
        _require(window_id not in seen_ids, f"duplicate window ID: {window_id}")
        seen_ids.add(window_id)
        start = int(window["sample_offset"])
        count = int(window["train_samples"]) + int(window["validation_samples"])
        end = int(window["range_end_exclusive"])
        _require(start > lower_bound, f"{window_id}: overlaps historical offset region")
        _require(end == start + count, f"{window_id}: range/count mismatch")
        intervals.append((start, end, window_id))
    intervals.sort()
    for left, right in zip(intervals, intervals[1:], strict=False):
        _require(
            left[1] <= right[0], f"numeric windows overlap: {left[2]} and {right[2]}"
        )
    _require(
        {item["window"] for item in rounds} <= seen_ids, "a halving window is undefined"
    )

    partitions = windows["task_case_partitions"]
    roles = {item["role"] for item in partitions}
    _require(
        {"selection_proxy", "untouched_kill_gate", "final_only"} <= roles,
        "task role partition missing",
    )
    ruler_source = windows["ruler_case_source"]
    _require(len(ruler_source["tasks"]) == 4, "RULER task set changed")
    ruler_partitions = [item for item in partitions if "context_tokens" in item]
    ruler_ranges = sorted(
        (item["sample_index_start"], item["sample_index_end_inclusive"])
        for item in ruler_partitions
    )
    _require(
        ruler_ranges == [(0, 5), (6, 11), (12, 19)], "RULER case partition changed"
    )
    _require(
        ruler_ranges[-1][1] + 1
        == ruler_source["available_samples_per_task_length_cell"],
        "RULER partition does not cover the frozen 20-case cell",
    )
    suites = {item["id"] for item in protocol["final_evaluation"]["required_suites"]}
    _require(
        suites
        == {"ruler", "longbench_v2", "legal_qa", "stability_512", "causal_corruptions"},
        "final suite changed",
    )
    _require(
        protocol["kill_gate_4k_ruler"]["context_tokens"] == 4096, "4K kill gate changed"
    )
    ruler = next(
        item
        for item in protocol["final_evaluation"]["required_suites"]
        if item["id"] == "ruler"
    )
    _require(ruler["context_tokens"] == [4096, 16384], "final RULER lengths changed")
    stability = next(
        item
        for item in protocol["final_evaluation"]["required_suites"]
        if item["id"] == "stability_512"
    )
    _require(stability["generated_tokens"] == 512, "stability horizon changed")

    budget = protocol["budget"]
    _require(
        budget["maximum_reserved_h100_hours"]
        == budget["h100_count"] * budget["maximum_wall_clock_hours"],
        "budget arithmetic mismatch",
    )
    expected_cost = budget["maximum_reserved_h100_hours"] * budget["usd_per_h100_hour"]
    _require(
        math.isclose(budget["maximum_reserved_cost_usd"], expected_cost),
        "budget cost mismatch",
    )
    _require(
        sum(budget["stage_wall_clock_hours"].values())
        == budget["maximum_wall_clock_hours"],
        "stage budgets do not sum to cap",
    )

    return {
        "valid": True,
        "campaign_id": protocol["campaign_id"],
        "numeric_window_count": len(numeric),
        "task_partition_count": len(partitions),
        "rounds": list(ROUND_ORDER),
    }


def _window(windows: Mapping[str, Any], window_id: str) -> dict[str, Any]:
    for item in windows["windows"]:
        if item["id"] == window_id:
            return dict(item)
    raise ContractError(f"unknown sample window: {window_id}")


def _hashes_for_key(payload: Any, wanted: set[str], *, parent: str = "") -> set[str]:
    found: set[str] = set()
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            key_lower = str(key).lower()
            if key_lower in wanted:
                values = value if isinstance(value, list) else [value]
                found.update(
                    str(item) for item in values if isinstance(item, (str, int))
                )
            found.update(_hashes_for_key(value, wanted, parent=key_lower))
    elif isinstance(payload, list):
        if parent in wanted:
            found.update(
                str(item)
                for item in payload
                if isinstance(item, str) and SHA256_RE.fullmatch(item)
            )
        for item in payload:
            found.update(_hashes_for_key(item, wanted, parent=parent))
    return found


def manifest_identity_sets(payload: Mapping[str, Any]) -> dict[str, set[str]]:
    return {
        "row": _hashes_for_key(payload, {"row_id", "dataset_row_id", "sample_id"}),
        "content": _hashes_for_key(
            payload, {"content_hash", "content_sha256", "normalized_content_hash"}
        ),
        "token": _hashes_for_key(
            payload,
            {
                "token_hash",
                "token_sha256",
                "token_hashes",
                "train",
                "validation",
                "final",
            },
        ),
    }


def verify_sample_manifest(
    *,
    windows: Mapping[str, Any],
    window_id: str,
    generated_path: Path,
    prior_paths: Iterable[Path],
    frozen_path: Path | None,
) -> dict[str, Any]:
    spec = _window(windows, window_id)
    generated = load_json(generated_path)
    _require(
        generated.get("sample_offset") == spec["sample_offset"],
        "generated sample offset differs",
    )
    train = generated.get("train")
    validation = generated.get("validation")
    _require(
        isinstance(train, list) and len(train) == spec["train_samples"],
        "generated train count differs",
    )
    _require(
        isinstance(validation, list) and len(validation) == spec["validation_samples"],
        "generated validation count differs",
    )
    _require(
        len(set(map(str, train + validation))) == len(train) + len(validation),
        "generated train/validation hashes overlap",
    )

    generated_ids = manifest_identity_sets(generated)
    prior_paths = list(prior_paths)
    _require(bool(prior_paths), "at least one prior manifest is required")
    overlaps: dict[str, list[str]] = {kind: [] for kind in generated_ids}
    for prior_path in prior_paths:
        prior = load_json(prior_path)
        prior_ids = manifest_identity_sets(prior)
        for kind in overlaps:
            overlaps[kind].extend(sorted(generated_ids[kind] & prior_ids[kind]))
    for kind, values in overlaps.items():
        _require(not values, f"{kind} overlap with prior manifests: {values[:3]}")

    if frozen_path is not None and frozen_path.exists():
        frozen = load_json(frozen_path)
        _require(
            frozen.get("sample_offset") == generated["sample_offset"],
            "frozen offset mismatch",
        )
        _require(frozen.get("train") == train, "frozen training token order mismatch")
        _require(
            frozen.get("validation") == validation,
            "frozen validation token order mismatch",
        )

    return {
        "valid": True,
        "window": window_id,
        "sample_offset": spec["sample_offset"],
        "train_samples": len(train),
        "validation_samples": len(validation),
        "token_manifest_sha256": hashlib.sha256(
            json.dumps([train, validation], separators=(",", ":")).encode()
        ).hexdigest(),
        "prior_manifest_count": len(prior_paths),
    }


def _slug(value: float | int) -> str:
    return str(value).replace(".", "p")


def _base_architecture_plan(protocol: Mapping[str, Any]) -> list[dict[str, Any]]:
    ref = protocol["architecture_screen"]["reference_hyperparameters"]
    return [
        {
            "candidate_id": item["id"],
            "configuration": {
                "architecture": item["id"],
                "base_mode": item["base_mode"],
                "feature_mode": item["feature_mode"],
                "residual_kind": item["residual_kind"],
                "rank": ref["rank"],
                "key_rank": item["key_rank"],
                "value_rank": item["value_rank"],
                "residual_scale": ref["residual_scale"],
                "native_anchor_weight": ref["native_anchor_weight"],
                "kv_warmup_steps": ref["kv_warmup_steps"],
            },
            "conditional": bool(item.get("required_if_supported", False)),
        }
        for item in protocol["architecture_screen"]["candidates"]
    ]


def materialize_plan(
    protocol: Mapping[str, Any], round_id: str, parents: Mapping[str, Any] | None
) -> dict[str, Any]:
    stage = _round(protocol, round_id)
    if round_id == "architecture":
        arms = _base_architecture_plan(protocol)
    else:
        _require(
            parents is not None, f"{round_id} requires a parent promotion artifact"
        )
        expected_parent = ROUND_ORDER[ROUND_ORDER.index(round_id) - 1]
        _require(
            parents.get("round") == expected_parent,
            f"{round_id} parents must come from {expected_parent}",
        )
        promoted = parents.get("promoted")
        _require(
            isinstance(promoted, list) and promoted, "parent promotion list is empty"
        )
        arms = []
        key_by_round = {
            "anchor": "native_anchor_weight",
            "warmup": "kv_warmup_steps",
            "scale": "residual_scale",
        }
        key = key_by_round.get(round_id)
        for parent in promoted:
            parent_config = parent.get("configuration")
            _require(
                isinstance(parent_config, dict), "promoted parent lacks configuration"
            )
            for value in stage["values"]:
                config = dict(parent_config)
                if round_id == "rank":
                    _require(
                        isinstance(value, list) and len(value) == 2,
                        "rank values must be [key_rank, value_rank] pairs",
                    )
                    key_rank, value_rank = map(int, value)
                    config["rank"] = max(key_rank, value_rank)
                    config["key_rank"] = key_rank
                    config["value_rank"] = value_rank
                else:
                    assert key is not None
                    config[key] = value
                arms.append(
                    {
                        "candidate_id": (
                            f"{parent['candidate_id']}__{round_id}-k{key_rank}-v{value_rank}"
                            if round_id == "rank"
                            else f"{parent['candidate_id']}__{round_id}-{_slug(value)}"
                        ),
                        "parent_id": parent["candidate_id"],
                        "configuration": config,
                        "evaluation_only": bool(stage.get("evaluation_only", False)),
                    }
                )
    _require(
        len(arms) <= stage["start_max"], f"{round_id} plan exceeds frozen start_max"
    )
    return {
        "schema_version": "source-adapter-v3-round-plan/v1",
        "campaign_id": protocol["campaign_id"],
        "round": round_id,
        "window": stage["window"],
        "steps": stage.get("steps", 0),
        "arms": arms,
    }


def select_promotions(
    protocol: Mapping[str, Any], metrics: Mapping[str, Any]
) -> dict[str, Any]:
    round_id = str(metrics.get("round"))
    stage = _round(protocol, round_id)
    rows = metrics.get("rows")
    _require(isinstance(rows, list) and rows, "metrics rows are empty")
    thresholds = protocol["promotion"]["eligibility"]
    eligible: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows:
        candidate_id = str(row.get("candidate_id", ""))
        _require(
            candidate_id and candidate_id not in seen,
            f"duplicate or empty candidate ID: {candidate_id!r}",
        )
        seen.add(candidate_id)
        _require(
            isinstance(row.get("configuration"), dict),
            f"{candidate_id}: missing configuration",
        )
        _require(
            row.get("paired") is True, f"{candidate_id}: proxy metrics are not paired"
        )
        _require(
            int(row.get("paired_case_count", 0)) >= 16,
            f"{candidate_id}: fewer than 16 paired cases",
        )
        ci = row.get("prefix_proxy_delta_ci95")
        stability = row.get("stability_512")
        _require(
            isinstance(ci, list) and len(ci) == 2 and float(ci[0]) <= float(ci[1]),
            f"{candidate_id}: bad CI",
        )
        _require(
            isinstance(stability, dict), f"{candidate_id}: missing 512-token stability"
        )
        values = [
            row.get("prefix_proxy_delta_vs_current"),
            row.get("prefix_gap_recovery"),
            row.get("source_teacher_kl"),
            *ci,
            stability.get("finite_fraction"),
            stability.get("loop_rate_delta_vs_native8"),
            stability.get("p95_kl32_vs_native8"),
        ]
        _require(
            all(
                isinstance(value, (int, float)) and math.isfinite(float(value))
                for value in values
            ),
            f"{candidate_id}: non-finite metric",
        )
        reasons = []
        if float(stability["finite_fraction"]) < thresholds["finite_fraction"]:
            reasons.append("finite_fraction")
        if (
            float(stability["loop_rate_delta_vs_native8"])
            > thresholds["loop_rate_delta_vs_native8_max"]
        ):
            reasons.append("loop_rate")
        if (
            float(stability["p95_kl32_vs_native8"])
            > thresholds["p95_kl32_vs_native8_max"]
        ):
            reasons.append("p95_kl32")
        if float(ci[0]) < thresholds["paired_proxy_delta_ci_lower_min"]:
            reasons.append("proxy_ci_lower")
        if reasons:
            rejected.append({"candidate_id": candidate_id, "reason": ",".join(reasons)})
        else:
            eligible.append(dict(row))

    eligible.sort(
        key=lambda row: (
            -float(row["prefix_proxy_delta_ci95"][0]),
            -float(row["prefix_gap_recovery"]),
            float(row["stability_512"]["p95_kl32_vs_native8"]),
            float(row["stability_512"]["loop_rate_delta_vs_native8"]),
            float(row["source_teacher_kl"]),
            int(row["configuration"]["rank"]),
            str(row["candidate_id"]),
        )
    )
    _require(
        len(eligible) >= stage["minimum_promotable"],
        f"{round_id}: only {len(eligible)} promotable candidates",
    )
    promoted = eligible[: stage["promote_max"]]
    return {
        "schema_version": "source-adapter-v3-promotion/v1",
        "campaign_id": protocol["campaign_id"],
        "round": round_id,
        "selection_primary": "paired downstream prefix proxy and 512-token stability",
        "teacher_kl_primary": False,
        "promoted": promoted,
        "rejected": rejected,
    }


def evaluate_4k_gate(
    protocol: Mapping[str, Any], metrics: Mapping[str, Any]
) -> dict[str, Any]:
    gate = protocol["kill_gate_4k_ruler"]
    _require(metrics.get("context_tokens") == 4096, "kill gate metrics are not 4K")
    _require(metrics.get("paired") is True, "kill gate metrics are not paired")
    _require(
        set(gate["required_variants"]) <= set(metrics.get("variants", [])),
        "kill gate fixed/control variants missing",
    )
    required = gate["pass_all"]
    checks = {
        "candidate_answer_atom_f1_min": float(metrics["candidate_answer_atom_f1"])
        >= required["candidate_answer_atom_f1_min"],
        "candidate_minus_native8_f1_ci_lower_min": float(
            metrics["candidate_minus_native8_f1_ci95"][0]
        )
        >= required["candidate_minus_native8_f1_ci_lower_min"],
        "candidate_minus_current_residual_f1_ci_lower_min": float(
            metrics["candidate_minus_current_residual_f1_ci95"][0]
        )
        >= required["candidate_minus_current_residual_f1_ci_lower_min"],
        "candidate_missing_atom_rate_max": float(metrics["candidate_missing_atom_rate"])
        <= required["candidate_missing_atom_rate_max"],
        "shuffled_cache_f1_max": float(metrics["shuffled_cache_f1"])
        <= required["shuffled_cache_f1_max"],
        "no_context_f1_max": float(metrics["no_context_f1"])
        <= required["no_context_f1_max"],
        "finite_fraction": float(metrics["finite_fraction"])
        == required["finite_fraction"],
    }
    return {
        "schema_version": "source-adapter-v3-4k-kill-gate/v1",
        "campaign_id": protocol["campaign_id"],
        "passed": all(checks.values()),
        "checks": checks,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--windows", type=Path, default=DEFAULT_WINDOWS)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("static", help="validate the frozen protocol and windows")

    plan = sub.add_parser("plan", help="materialize one staged search round")
    plan.add_argument("--round", choices=ROUND_ORDER, required=True)
    plan.add_argument("--parents", type=Path)
    plan.add_argument("--output", type=Path)

    manifest = sub.add_parser(
        "verify-manifest", help="verify one emitted sample manifest"
    )
    manifest.add_argument("--window", required=True)
    manifest.add_argument("--generated", type=Path, required=True)
    manifest.add_argument("--prior", type=Path, action="append", default=[])
    manifest.add_argument("--frozen", type=Path)

    select = sub.add_parser(
        "select", help="apply frozen proxy/stability promotion rules"
    )
    select.add_argument("--metrics", type=Path, required=True)
    select.add_argument("--output", type=Path, required=True)

    kill = sub.add_parser("gate4k", help="apply the frozen 4K RULER kill gate")
    kill.add_argument("--metrics", type=Path, required=True)
    kill.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    protocol = load_json(args.protocol)
    windows = load_json(args.windows)
    validate_static(protocol, windows)

    if args.command == "static":
        result = validate_static(protocol, windows)
    elif args.command == "plan":
        parents = load_json(args.parents) if args.parents else None
        result = materialize_plan(protocol, args.round, parents)
        if args.output:
            write_json_atomic(args.output, result)
    elif args.command == "verify-manifest":
        result = verify_sample_manifest(
            windows=windows,
            window_id=args.window,
            generated_path=args.generated,
            prior_paths=args.prior,
            frozen_path=args.frozen,
        )
    elif args.command == "select":
        result = select_promotions(protocol, load_json(args.metrics))
        write_json_atomic(args.output, result)
    elif args.command == "gate4k":
        result = evaluate_4k_gate(protocol, load_json(args.metrics))
        write_json_atomic(args.output, result)
        if not result["passed"]:
            print(json.dumps(result, sort_keys=True))
            return 3
    else:  # pragma: no cover
        raise AssertionError(args.command)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ContractError, FileNotFoundError, KeyError, TypeError) as exc:
        print(f"v3 contract error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
