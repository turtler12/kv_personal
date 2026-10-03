"""Fail-closed comparison for the fixed broad pure-KL generalization study."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import fmean
import sys
from typing import Any, Mapping, Sequence

SCHEMA = "natural-pure-kl-duration-comparison/v1"
ARMS = ("pure_kl",)
CANDIDATES = ("starting_checkpoint", "duration_endpoint")
BUCKETS = ("approximately-256", "approximately-512")
CONTROLS = ("physical_source_zero", "shuffled_source", "frozen_untrained_mapper")
PARITY = {"exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5}
START = {
    "bytes": 392225017,
    "sha256": "0bbb5ecbc3182170fa43cff360ee07739add3fa8ea94c8396c0d7cf63193ad37",
}
VALIDATOR_SHA = "bb550fab1897a202dea593e8a6179830c37aa1d01b4a872761626fb38c0c2a88"
HERE = Path(__file__).resolve().parent


class ComparisonError(ValueError):
    """Execution evidence is missing or inconsistent."""


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha(path),
    }


def _json(path: Path) -> Any:
    if not path.is_file() or path.is_symlink():
        raise ComparisonError(f"missing regular JSON file: {path}")
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ComparisonError(f"invalid JSON: {path}") from error


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.is_symlink():
        raise ComparisonError(f"missing regular JSONL file: {path}")
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
    except (OSError, json.JSONDecodeError) as error:
        raise ComparisonError(f"invalid JSONL: {path}") from error
    if any(not isinstance(row, dict) for row in rows):
        raise ComparisonError("JSONL row changed")
    return rows


def _finite(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ComparisonError(f"{label} is nonfinite")
    return float(value)


def _local_binding(record: Any, path: Path, label: str) -> None:
    if (
        not isinstance(record, dict)
        or set(record) != {"path", "bytes", "sha256"}
        or record.get("bytes") != path.stat().st_size
        or record.get("sha256") != sha(path)
    ):
        raise ComparisonError(f"{label} binding changed")


def _bound(record: Any, label: str) -> dict[str, Any]:
    if (
        not isinstance(record, dict)
        or set(record) != {"path", "bytes", "sha256"}
        or not isinstance(record.get("path"), str)
        or not record["path"]
        or isinstance(record.get("bytes"), bool)
        or not isinstance(record.get("bytes"), int)
        or record["bytes"] <= 0
        or not isinstance(record.get("sha256"), str)
        or len(record["sha256"]) != 64
    ):
        raise ComparisonError(f"{label} binding changed")
    return record


def _manifest(path: Path, label: str) -> dict[str, Any]:
    value = _json(path)
    if not isinstance(value, dict) or value.get("finite") is not True:
        raise ComparisonError(f"{label} manifest nonfinite")
    body = dict(value)
    observed = body.pop("manifest_sha256", None)
    if observed != canonical(body):
        raise ComparisonError(f"{label} manifest digest changed")
    return value


def _manifest_value(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("finite") is not True:
        raise ComparisonError(f"{label} manifest nonfinite")
    body = dict(value)
    observed = body.pop("manifest_sha256", None)
    tensors = value.get("tensors")
    if (
        observed != canonical(body)
        or not isinstance(tensors, list)
        or not tensors
        or value.get("tensor_count") != len(tensors)
        or any(
            not isinstance(row, dict) or row.get("finite") is not True
            for row in tensors
        )
    ):
        raise ComparisonError(f"{label} manifest changed")
    return value


def _control(root: Path, expected_manifest_sha256: str) -> dict[str, Any]:
    before = _json(root / "adapter-before.json")
    after = _json(root / "adapter-after.json")
    if before != after or not isinstance(before, list) or len(before) != 2:
        raise ComparisonError(
            "candidate/default manifests changed during TRAIN evaluation"
        )
    for index, manifest in enumerate(before):
        _manifest_value(manifest, f"evaluation adapter {index}")
    if before[0]["manifest_sha256"] != expected_manifest_sha256:
        raise ComparisonError("evaluation candidate differs from frozen checkpoint")
    control = _json(root / "default-weight-control.json")
    if (
        control.get("control") != "frozen_untrained_mapper"
        or control.get("seed") != 2026093004
        or control.get("adapter_class") != "PositionAwareAdapter"
        or control.get("dimensions")
        != {
            "source_layers": 36,
            "source_width": 2048,
            "target_layers": 32,
            "target_width": 6144,
            "rank": 256,
            "residual_rank": 64,
        }
        or control.get("dtype") != "float32"
        or control.get("endpoint_parameters_copied") is not False
        or control.get("buffer_values_equal") is not True
        or control.get("buffer_storage_aliased") is not False
        or control.get("parameter_storage_aliased") is not False
        or control.get("training") is not False
        or control.get("all_parameters_frozen") is not True
        or control.get("position_feature_schema") != "mesh-alignment-geometry/v1"
        or control.get("position_feature_width") != 8
        or control.get("copied_buffers")
        != ["selected", "x_mean", "x_scale", "y_mean", "y_scale"]
        or control.get("normalization_buffers")
        != ["x_mean", "x_scale", "y_mean", "y_scale"]
        or control.get("parameter_initialization")
        != "adapter_class_default_initialization"
        or control.get("parameter_names")
        != [
            "bias",
            "decoder",
            "encoder",
            "film_scale_bias",
            "film_scale_weight",
            "film_shift_bias",
            "film_shift_weight",
            "residual_down",
            "residual_up",
        ]
        or not isinstance(control.get("normalization_sha256"), str)
        or len(control["normalization_sha256"]) != 64
    ):
        raise ComparisonError("default control construction changed")
    return {
        "measurements": binding(root / "measurements.jsonl"),
        "adapter_before": binding(root / "adapter-before.json"),
        "adapter_after": binding(root / "adapter-after.json"),
        "default_control": binding(root / "default-weight-control.json"),
        "candidate_manifest_sha256": before[0]["manifest_sha256"],
    }


def _load_validator() -> Any:
    path = HERE.parent / "native-relative-transfer-v1/compare_results.py"
    if sha(path) != VALIDATOR_SHA:
        raise ComparisonError("frozen measurement validator changed")
    spec = importlib.util.spec_from_file_location(
        "fit_frozen_measurement_validator", path
    )
    if spec is None or spec.loader is None:
        raise ComparisonError("cannot load measurement validator")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _parity(row: Mapping[str, Any]) -> dict[str, Any]:
    value = row.get("arms", {}).get("native_cached", {}).get("parity")
    required = {
        "maximum_abs_logit_delta",
        "exact_argmax",
        "maximum_abs_nll_delta",
        "kl",
        "passed",
        "original_strict_gate_passed",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise ComparisonError("native parity evidence changed")
    nll = abs(_finite(value["maximum_abs_nll_delta"], "parity NLL"))
    kl = abs(_finite(value["kl"], "parity KL"))
    logit = _finite(value["maximum_abs_logit_delta"], "parity logit")
    exact = value["exact_argmax"]
    if not isinstance(exact, bool) or logit < 0:
        raise ComparisonError("native parity fields changed")
    passed = exact and nll <= 1e-4 and kl <= 1e-5
    if (
        value["passed"] is not passed
        or value["original_strict_gate_passed"] is not passed
    ):
        raise ComparisonError("native parity arithmetic changed")
    return {
        "passed": passed,
        "exact_argmax": exact,
        "maximum_abs_nll_delta": nll,
        "kl": kl,
        "maximum_abs_logit_delta": logit,
    }


def _parsed_row(
    validator: Any,
    row: dict[str, Any],
    case: dict[str, Any],
    captures: dict[str, Any],
    wrong: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    parity = _parity(row)
    clone = dict(row)
    clone["arms"] = dict(row["arms"])
    cached = dict(clone["arms"]["native_cached"])
    cached["parity"] = {**cached["parity"], "passed": True, "exact_argmax": True}
    clone["arms"]["native_cached"] = cached
    parsed = validator._validate_row(clone, case, "phi3", "gh200", captures, wrong)
    parsed["parity"] = parity
    return parsed


GATES = {
    "minimum_mean_kl_gain": 0.10,
    "minimum_paired_kl_improvements": 20,
    "maximum_mean_nll_degradation": 0.05,
    "maximum_large_nll_degradations": 8,
    "large_nll_degradation_threshold": 0.10,
    "minimum_cases_beating_all_controls": 20,
    "required_native_parity_passes": 32,
}
DATA_SHA = "9dafce7884ab428b259b1869e7dee3ed9fd2821115735f3ce39fda242bfb45c0"


def _protocol(value: Any, path: Path, payload: Mapping[str, Any]) -> Mapping[str, Any]:
    import objective_switch

    expected = {
        "schema": "natural-pure-kl-duration-protocol/v1",
        "seed": 2026100112,
        "case_count": 2112,
        "train_cases": 2048,
        "dev_cases": 64,
        "updates_per_arm": 8192,
        "training_arms": ["pure_kl"],
        "evaluation_candidates": list(CANDIDATES),
        "checkpoint_steps": [0, 8192],
        "endpoint_step": 8192,
        "timeout_seconds": 10800,
        "operator_timeout_seconds": 10860,
        "stage_timeout_seconds": {"source": 900, "training": 7800, "evaluation": 1200},
        "objectives": {"pure_kl": objective_switch.specification("pure_kl")},
        "optimizer": {
            "name": "AdamW",
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "clip_norm": 1.0,
        },
        "generalization_gates": GATES,
        "absolute_references": {
            "maximum_mean_native_kl": 0.02,
            "maximum_mean_mapped_nll_delta": 0.02,
        },
        "parity": PARITY,
        "training_only": False,
        "generalization_only": True,
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "promotion_allowed": False,
        "evaluation_before_endpoints_frozen": False,
    }
    if not isinstance(value, dict) or any(
        value.get(k) != v for k, v in expected.items()
    ):
        raise ComparisonError("prospective generalization contract changed")
    if any(value.get("starting_checkpoint", {}).get(k) != v for k, v in START.items()):
        raise ComparisonError("starting checkpoint changed")
    if value.get("training_schedule_sha256") != canonical(
        _schedule(payload)
    ) or value.get("evaluation_case_ids_sha256") != canonical(
        payload["validation_ids"]
    ):
        raise ComparisonError("schedule/evaluation identity changed")
    _local_binding(value.get("data"), HERE / "cases-v1.json", "data")
    if sha(HERE / "cases-v1.json") != DATA_SHA:
        raise ComparisonError("audited prospective cohort changed")
    _local_binding(
        value.get("code", {}).get("comparator"),
        HERE / "upload-v1/compare_generalization.py",
        "comparator",
    )
    _local_binding(
        value.get("training_capture_index"),
        HERE / "upload-v1/training-captures.json",
        "training capture index",
    )
    _local_binding(
        value.get("scale_independent_acceptance"),
        HERE / "upload-v1/scale-independent-acceptance-v1.json",
        "scale acceptance",
    )
    acceptance = _json(HERE / "upload-v1/scale-independent-acceptance-v1.json")
    if acceptance.get("verdict") != "PASS_EXECUTION_VALID_NEGATIVE_SCIENTIFIC_RESULT":
        raise ComparisonError("scale prerequisite changed")
    for key, filename in (
        ("data_readiness", "data-readiness-v1.json"),
        ("prior_generalization_acceptance", "prior-generalization-acceptance-v1.json"),
    ):
        _local_binding(value.get(key), HERE / "upload-v1" / filename, key)
    prior = _json(HERE / "upload-v1/prior-generalization-acceptance-v1.json")
    if (
        prior.get("schema")
        != "natural-pure-kl-generalization-independent-acceptance/v1"
        or prior.get("verdict") != "PASS_EXECUTION_VALID_NEGATIVE_SCIENTIFIC_RESULT"
        or prior.get("quality_certified") is not False
        or prior.get("promotion_allowed") is not False
    ):
        raise ComparisonError("prior generalization prerequisite changed")
    data_ready = _json(HERE / "upload-v1/data-readiness-v1.json")
    if (
        data_ready.get("schema") != "natural-pure-kl-duration-data-readiness/v1"
        or data_ready.get("verdict") != "READY_FOR_INDEPENDENT_REVIEW"
        or data_ready.get("quality_certified") is not False
        or data_ready.get("promotion_allowed") is not False
    ):
        raise ComparisonError("data construction receipt changed")
    for name in ("PLAN.md", "cases-v1.json", "prepare_data.py"):
        record = data_ready.get("bindings", {}).get(name, {})
        if record.get("bytes") != (HERE / name).stat().st_size or record.get(
            "sha256"
        ) != sha(HERE / name):
            raise ComparisonError("data construction bindings changed")
    if payload.get("epochs") != 4 or payload.get("updates") != 8192:
        raise ComparisonError("fixed duration changed")
    train = payload["training_ids"]
    dev = payload["validation_ids"]
    if len(train) != 2048 or len(dev) != 64 or len(set(train + dev)) != 2112:
        raise ComparisonError("TRAIN/DEV inventory changed")
    return value


def _schedule(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "continuation_step": epoch * 2048 + int(row["step"]),
            "cumulative_step": epoch * 2048 + int(row["step"]),
            "epoch": epoch + 1,
            "case_id": str(row["case_id"]),
        }
        for epoch in range(4)
        for row in payload["training_order"]
    ]


def _epoch_summaries(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Recompute paired TRAIN trajectories; they never select the endpoint."""
    first = {row["case_id"]: row["kl_native_to_mapped"] for row in rows[:2048]}
    result = []
    for epoch in range(1, 5):
        values = rows[(epoch - 1) * 2048 : epoch * 2048]
        result.append(
            {
                "epoch": epoch,
                "cases": 2048,
                "case_ids_sha256": canonical([row["case_id"] for row in values]),
                "mean_kl_native_to_mapped": fmean(
                    row["kl_native_to_mapped"] for row in values
                ),
                "mean_same_case_kl_improvement_vs_epoch_1": fmean(
                    first[row["case_id"]] - row["kl_native_to_mapped"] for row in values
                ),
                "descriptive_only": True,
                "early_stopping_allowed": False,
            }
        )
    return result


def _training(
    run: Path, protocol: Mapping[str, Any], payload: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    root = run / "recipient/training/pure_kl"
    rows = _jsonl(root / "updates.jsonl")
    capture_index = _json(HERE / "upload-v1/training-captures.json")
    schedule = _schedule(payload)
    if len(rows) != 8192:
        raise ComparisonError("continuation update count changed")
    case_buckets = {case["id"]: case["prefix_bucket"] for case in payload["cases"]}
    if set(case_buckets.values()) != set(BUCKETS):
        raise ComparisonError("TRAIN bucket declarations changed")
    bucket_losses: dict[str, list[float]] = {bucket: [] for bucket in BUCKETS}
    for expected, row in zip(schedule, rows, strict=True):
        if (
            {k: row.get(k) for k in expected} != expected
            or row.get("objective") != protocol["objectives"]["pure_kl"]
            or row.get("optimizer_updates") != 1
            or row.get("source_frozen") is not True
            or row.get("recipient_frozen") is not True
            or row.get("source_file") != capture_index[expected["case_id"]]["file"]
        ):
            raise ComparisonError("continuation update identity changed")
        kl = _finite(row.get("kl_native_to_mapped"), "KL")
        loss = _finite(row.get("loss"), "loss")
        if (
            abs(loss - kl) > 1e-5
            or _finite(row.get("pre_clip_grad_norm"), "gradient") <= 0
        ):
            raise ComparisonError("pure-KL arithmetic changed")
        bucket_losses[case_buckets[expected["case_id"]]].append(kl)
    reset = _json(root / "arm-reset.json")
    if (
        reset.get("optimizer_fresh") is not True
        or reset.get("optimizer_state_resumed") is not False
        or reset.get("starting_checkpoint") != protocol["starting_checkpoint"]
        or reset.get("schedule_sha256") != canonical(schedule)
    ):
        raise ComparisonError("fresh optimizer reset changed")
    if _json(root / "step-00000.json") != protocol["starting_checkpoint"]:
        raise ComparisonError("start checkpoint changed")
    endpoint = _bound(_json(root / "endpoint-08192.json"), "endpoint")
    complete = _json(root / "ARM-COMPLETE.json")
    summary = _json(root / "training-summary.json")
    if (
        complete.get("updates") != 8192
        or complete.get("epochs") != 4
        or complete.get("early_stopping_used") is not False
        or complete.get("winner_selected") is not False
        or complete.get("checkpoint") != endpoint
        or complete.get("optimizer_deallocated") is not True
        or summary.get("updates") != 8192
        or summary.get("continuation_epochs") != 4
        or summary.get("cumulative_endpoint_step") != 8192
        or summary.get("checkpoint") != endpoint
        or summary.get("unique_cases") != 2048
        or summary.get("cases_per_epoch") != 2048
        or summary.get("early_stopping_used") is not False
        or summary.get("winner_selected") is not False
        or summary.get("epoch_kl_summaries") != _epoch_summaries(rows)
        or any(
            summary.get(key) != 8192
            for key in (
                "optimizer_updates",
                "teacher_forward_calls",
                "mapped_forward_calls",
                "source_mappings",
            )
        )
    ):
        raise ComparisonError("training completion changed")
    before = _manifest(root / "adapter-before.json", "before")
    after = _manifest(root / "adapter-after.json", "after")
    if before == after or _json(root / "model-before.json") != _json(
        root / "model-after.json"
    ):
        raise ComparisonError("frozen state changed")
    if _json(root / "cleanup.json") != {
        "allocated_bytes": 0,
        "reserved_bytes": 0,
        "strict_zero": True,
    }:
        raise ComparisonError("training cleanup changed")
    if any(len(values) != 4096 for values in bucket_losses.values()):
        raise ComparisonError("TRAIN bucket counts changed")
    return {
        "updates": binding(root / "updates.jsonl"),
        "summary": binding(root / "training-summary.json"),
        "mean_training_kl_by_bucket": {k: fmean(v) for k, v in bucket_losses.items()},
        "epoch_kl_summaries": _epoch_summaries(rows),
        "before_manifest_sha256": before["manifest_sha256"],
        "after_manifest_sha256": after["manifest_sha256"],
    }, endpoint


def _evaluation(
    run: Path,
    protocol: Mapping[str, Any],
    payload: Mapping[str, Any],
    captures: dict[str, Any],
    endpoint: dict[str, Any],
    training: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    validator = _load_validator()
    wrong = {r["case_id"]: r for r in payload["wrong_source_evidence"]}
    out = {}
    evidence = {}
    checks = {
        "starting_checkpoint": protocol["starting_checkpoint"],
        "duration_endpoint": endpoint,
    }
    for candidate in CANDIDATES:
        root = run / "recipient/evaluation" / candidate
        raw = _jsonl(root / "measurements.jsonl")
        if (
            len(raw) != 64
            or [r.get("case_id") for r in raw] != payload["validation_ids"]
        ):
            raise ComparisonError("evaluation inventory changed")
        if any(
            r.get("candidate") != candidate
            or r.get("checkpoint_sha256") != checks[candidate]["sha256"]
            or type(r.get("optimizer_updates")) is not int
            or r.get("optimizer_updates") != 0
            or r.get("promotion_allowed") is not False
            for r in raw
        ):
            raise ComparisonError("evaluation lineage changed")
        out[candidate] = [
            _parsed_row(validator, r, c, captures, wrong)
            for r, c in zip(
                raw,
                [c for c in payload["cases"] if c["study_split"] == "validation"],
                strict=True,
            )
        ]
        expected = (
            training["before_manifest_sha256"]
            if candidate == "starting_checkpoint"
            else training["after_manifest_sha256"]
        )
        evidence[candidate] = _control(root, expected)
    for a, b in zip(out["starting_checkpoint"], out["duration_endpoint"], strict=True):
        if (
            a["case_id"] != b["case_id"]
            or a["target_ids"] != b["target_ids"]
            or a["native_logits_sha256"] != b["native_logits_sha256"]
        ):
            raise ComparisonError("native reference changed")
    return out, evidence


def summarize(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    buckets = {}
    all_pass = True
    all_kl_pass = True
    all_nll_pass = True
    for bucket in BUCKETS:
        values = {
            name: [r for r in rows[name] if r["bucket"] == bucket]
            for name in CANDIDATES
        }
        start = values["starting_checkpoint"]
        end = values["duration_endpoint"]
        if (
            len(start) != 32
            or len(end) != 32
            or [r["case_id"] for r in start] != [r["case_id"] for r in end]
        ):
            raise ComparisonError("paired DEV bucket inventory changed")
        metrics = {}
        for name, items in values.items():
            metrics[name] = {
                "mean_mapped_native_kl": fmean(
                    _finite(r["arms"]["mapped_correct_source"]["kl"], "KL")
                    for r in items
                ),
                "mean_mapped_nll_delta": fmean(
                    _finite(r["arms"]["mapped_correct_source"]["nll_delta"], "NLL")
                    for r in items
                ),
                "native_parity_passes": sum(r["parity"]["passed"] for r in items),
            }
        kg = [
            a["arms"]["mapped_correct_source"]["kl"]
            - b["arms"]["mapped_correct_source"]["kl"]
            for a, b in zip(start, end, strict=True)
        ]
        nd = [
            b["arms"]["mapped_correct_source"]["nll_delta"]
            - a["arms"]["mapped_correct_source"]["nll_delta"]
            for a, b in zip(start, end, strict=True)
        ]
        controls = sum(
            all(
                _finite(r["arms"][c][m], "control")
                > r["arms"]["mapped_correct_source"][m]
                for c in CONTROLS
                for m in ("kl", "nll_delta")
            )
            for r in end
        )
        gates = {
            "mean_kl_gain": fmean(kg) >= 0.10,
            "paired_kl_improvements": sum(x > 0 for x in kg) >= 20,
            "mean_nll_preservation": fmean(nd) <= 0.05,
            "large_nll_degradations": sum(x > 0.10 for x in nd) <= 8,
            "beats_all_source_controls": controls >= 20,
            "native_parity": all(
                v["native_parity_passes"] == 32 for v in metrics.values()
            ),
        }
        passed = all(gates.values())
        all_pass &= passed
        all_kl_pass &= gates["mean_kl_gain"] and gates["paired_kl_improvements"]
        all_nll_pass &= (
            gates["mean_nll_preservation"] and gates["large_nll_degradations"]
        )
        buckets[bucket] = {
            "candidates": metrics,
            "mean_kl_gain": fmean(kg),
            "paired_kl_improvements": sum(x > 0 for x in kg),
            "mean_nll_degradation": fmean(nd),
            "large_nll_degradations": sum(x > 0.10 for x in nd),
            "cases_beating_all_controls": controls,
            "gates": gates,
            "all_gates_passed": passed,
            "absolute_endpoint_references": {
                "mean_kl_at_most_0_02": metrics["duration_endpoint"][
                    "mean_mapped_native_kl"
                ]
                <= 0.02,
                "mean_nll_delta_at_most_0_02": metrics["duration_endpoint"][
                    "mean_mapped_nll_delta"
                ]
                <= 0.02,
            },
        }
    label = (
        "DURATION_GENERALIZATION_SUPPORTED"
        if all_pass
        else "DURATION_HARMFUL_TRADEOFF"
        if all_kl_pass and not all_nll_pass
        else "DURATION_GENERALIZATION_NOT_SUPPORTED"
    )
    return {
        "classification": label,
        "buckets": buckets,
        "relative_gates": GATES,
        "absolute_references_descriptive_only": True,
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "promotion_allowed": False,
        "winner_selected": False,
    }


def compare(run: Path, protocol_path: Path, expected_sha: str) -> dict[str, Any]:
    if sha(protocol_path) != expected_sha:
        raise ComparisonError("protocol changed")
    payload = _json(HERE / "cases-v1.json")
    protocol = _protocol(_json(protocol_path), protocol_path, payload)
    if (
        not run.is_dir()
        or (run / "FAILED.json").exists()
        or (run / "recipient/stage-error.json").exists()
    ):
        raise ComparisonError("run absent or failed")
    result = _json(run / "result.json")
    work = _json(run / "WORK-COMPLETE.json")
    if (
        result.get("schema") != "natural-pure-kl-duration-result/v1"
        or result.get("training_captures_reused") != 2048
        or result.get("dev_captures") != 64
        or result.get("evaluation_rows") != 128
        or result.get("updates_per_arm") != 8192
        or result.get("training_epochs") != 4
        or result.get("training_arms") != 1
        or result.get("evaluation_candidates") != 2
        or result.get("protocol_sha256") != expected_sha
        or result.get("training_only") is not False
        or result.get("generalization_only") is not True
        or result.get("qualification_allowed") is not False
        or result.get("winner_selected") is not False
        or result.get("quality_certified") is not False
        or result.get("route_qualified") is not False
        or result.get("promotion_allowed") is not False
        or work.get("result_sha256") != sha(run / "result.json")
        or work.get("protocol_sha256") != expected_sha
        or work.get("training_only") is not False
        or work.get("generalization_only") is not True
        or work.get("qualification_allowed") is not False
        or work.get("winner_selected") is not False
        or work.get("quality_certified") is not False
        or work.get("route_qualified") is not False
        or work.get("promotion_allowed") is not False
    ):
        raise ComparisonError("result envelope changed")
    all_old = _json(HERE / "upload-v1/training-captures.json")
    train = {key: all_old[key] for key in payload["training_ids"]}
    dev = _json(run / "source/captures.json")
    if set(dev) != set(payload["validation_ids"]) or set(train) & set(dev):
        raise ComparisonError("new DEV capture inventory changed")
    captures = {**train, **dev}
    if _json(run / "source/cleanup.json") != {
        "allocated_bytes": 0,
        "reserved_bytes": 0,
        "strict_zero": True,
    }:
        raise ComparisonError("source cleanup changed")
    if _json(run / "source/parameter-before.json") != _json(
        run / "source/parameter-after.json"
    ):
        raise ComparisonError("source model changed")
    training, endpoint = _training(run, protocol, payload)
    rows, evaluation = _evaluation(run, protocol, payload, captures, endpoint, training)
    recipient = _json(run / "recipient/result.json")
    result_rows = recipient.get("results")
    if (
        recipient.get("updates_per_arm") != 8192
        or recipient.get("training_endpoints") != {"pure_kl": endpoint}
        or not isinstance(result_rows, dict)
        or set(result_rows) != set(CANDIDATES)
        or recipient.get("models_frozen") is not True
        or recipient.get("source_files_unchanged") is not True
        or recipient.get("training_only") is not False
        or recipient.get("generalization_only") is not True
        or recipient.get("qualification_allowed") is not False
        or recipient.get("winner_selected") is not False
        or recipient.get("route_qualified") is not False
        or recipient.get("quality_certified") is not False
        or recipient.get("promotion_allowed") is not False
    ):
        raise ComparisonError("recipient result changed")
    checkpoints = {
        "starting_checkpoint": protocol["starting_checkpoint"],
        "duration_endpoint": endpoint,
    }
    for candidate in CANDIDATES:
        record = result_rows[candidate]
        measurements = run / "recipient/evaluation" / candidate / "measurements.jsonl"
        if (
            not isinstance(record, dict)
            or record.get("rows") != 64
            or record.get("checkpoint") != checkpoints[candidate]
            or record.get("measurements", {}).get("bytes")
            != measurements.stat().st_size
            or record.get("measurements", {}).get("sha256") != sha(measurements)
            or record.get("candidate_manifest_sha256")
            != evaluation[candidate]["candidate_manifest_sha256"]
        ):
            raise ComparisonError("evaluation receipt changed")
    barrier = _json(run / "recipient/ENDPOINT-FROZEN.json")
    if (
        barrier.get("starting_checkpoint") != protocol["starting_checkpoint"]
        or barrier.get("endpoints") != {"pure_kl": endpoint}
        or barrier.get("dev_evaluation_observed") is not False
        or barrier.get("quality_certified") is not False
    ):
        raise ComparisonError("endpoint freeze barrier changed")
    if _json(run / "recipient/parameter-before.json") != _json(
        run / "recipient/parameter-after.json"
    ):
        raise ComparisonError("recipient model changed")
    if _json(run / "recipient/cleanup.json") != {
        "allocated_bytes": 0,
        "reserved_bytes": 0,
        "strict_zero": True,
    }:
        raise ComparisonError("recipient cleanup changed")
    for receipt, ids in (
        (run / "source-files-before.json", payload["training_ids"]),
        (
            run / "recipient/source-files-after.json",
            [c["id"] for c in payload["cases"]],
        ),
    ):
        if _json(receipt) != {
            "case_ids": ids,
            "files": {key: captures[key]["file"] for key in ids},
            "source_files_unchanged": True,
        }:
            raise ComparisonError("physical source binding receipt changed")
    progress = _jsonl(run / "resource-observations.jsonl")
    observed = [
        (
            row.get("progress", {}).get("stage"),
            row.get("progress", {}).get(
                "arm", row.get("progress", {}).get("candidate")
            ),
            row.get("progress", {}).get("completed"),
            row.get("progress", {}).get("total"),
        )
        for row in progress
    ]
    expected = (
        [("source_capture", None, step, 64) for step in range(1, 65)]
        + [("training", "pure_kl", step, 8192) for step in range(1, 8193)]
        + [
            ("evaluation", candidate, step, 64)
            for candidate in CANDIDATES
            for step in range(1, 65)
        ]
    )
    if any(
        row["unix"] < barrier["unix"]
        for row in progress
        if row["progress"]["stage"] == "evaluation"
    ):
        raise ComparisonError("DEV evaluation preceded endpoint freeze")
    if observed != expected:
        raise ComparisonError("progress inventory changed")
    return {
        "schema": SCHEMA,
        "protocol": binding(protocol_path),
        "comparator": binding(Path(__file__)),
        "run": str(run.resolve()),
        "training": training,
        "evaluation": evaluation,
        "decision": summarize(rows),
        "training_only": False,
        "generalization_only": True,
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "promotion_allowed": False,
        "winner_selected": False,
        "execution_independent_acceptance_pending": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if a.output.exists():
        raise ComparisonError("output exists")
    value = compare(a.run, a.protocol, a.protocol_sha256)
    a.output.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "classification": value["decision"]["classification"],
                "output": str(a.output),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
