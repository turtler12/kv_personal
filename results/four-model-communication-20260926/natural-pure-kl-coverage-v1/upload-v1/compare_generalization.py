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

SCHEMA = "natural-pure-kl-coverage-comparison/v1"
ARMS = ("pure_kl",)
CANDIDATES = ("starting_checkpoint", "duration_endpoint", "coverage_endpoint")
BUCKETS = ("approximately-256", "approximately-512")
CONTROLS = ("physical_source_zero", "shuffled_source", "frozen_untrained_mapper")
PARITY = {"exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5}
DURATION = {
    "bytes": 392225209,
    "sha256": "59f56641b851e654d4cbf627401fab6848f244fc8cc9eaa7fe176138c280ac3b",
}
START = {
    "bytes": 392225017,
    "sha256": "0bbb5ecbc3182170fa43cff360ee07739add3fa8ea94c8396c0d7cf63193ad37",
}
VALIDATOR_SHA = "bb550fab1897a202dea593e8a6179830c37aa1d01b4a872761626fb38c0c2a88"
HERE = Path(__file__).resolve().parent
NON_QUALIFYING = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "winner_selected": False,
    "promotion_allowed": False,
}


class ComparisonError(ValueError):
    """Execution evidence is missing or inconsistent."""


def _nonqualifying(record: Mapping[str, Any], label: str) -> None:
    if any(record.get(key) is not False for key in NON_QUALIFYING):
        raise ComparisonError(f"{label} publication flags changed")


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


def _valid_barrier(value: Any) -> bool:
    if (
        not isinstance(value, dict)
        or value.get("sequence")
        != ["gc.collect", "cuda.synchronize", "cuda.empty_cache", "cuda.synchronize"]
        or set(value)
        != {
            "sequence",
            "before",
            "after",
            "observed_peak_allocated",
            "observed_peak_reserved",
        }
    ):
        return False
    for phase in ("before", "after"):
        row = value.get(phase)
        if (
            not isinstance(row, dict)
            or set(row) != {"allocated", "reserved"}
            or any(
                isinstance(item, bool) or not isinstance(item, int) or item < 0
                for item in row.values()
            )
            or row["reserved"] < row["allocated"]
        ):
            return False
    return (
        value["after"]["allocated"] <= value["before"]["allocated"]
        and value["after"]["reserved"] <= value["before"]["reserved"]
    )


def _resources(value: Any, protocol: Mapping[str, Any], run_pid: int) -> None:
    if not isinstance(value, dict):
        raise ComparisonError("resource observation changed")
    cuda = protocol["cuda"]
    gpu, host, processes = (
        value.get("gpu"),
        value.get("host_memory"),
        value.get("processes"),
    )
    if (
        not isinstance(gpu, dict)
        or gpu.get("uuid") != cuda["gpu_uuid"]
        or not isinstance(host, dict)
        or not isinstance(processes, list)
        or _finite(value.get("unix"), "resource timestamp") <= 0
        or not isinstance(value.get("own_bytes"), int)
        or value["own_bytes"] < 0
        or value["own_bytes"] > cuda["process_ceiling_bytes"]
        or not isinstance(value.get("free_disk_bytes"), int)
        or value["free_disk_bytes"] < cuda["disk_reserve_bytes"]
        or host.get("process_rss_bytes", cuda["process_rss_ceiling_bytes"] + 1)
        > cuda["process_rss_ceiling_bytes"]
    ):
        raise ComparisonError("resource limits changed")
    allowed = {cuda["protected_pid"], run_pid}
    if any(
        not isinstance(row, dict)
        or row.get("pid") not in allowed
        or not isinstance(row.get("used_bytes"), int)
        or row["used_bytes"] < 0
        for row in processes
    ):
        raise ComparisonError("foreign GPU process observed")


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
DATA_SHA = "164b48098a2328c7501e7bb36d81e417f9a54e5cea64bd06e797a24398669b0a"


def _protocol(value: Any, path: Path, payload: Mapping[str, Any]) -> Mapping[str, Any]:
    import objective_switch

    expected = {
        "schema": "natural-pure-kl-coverage-protocol/v1",
        "seed": 2026100112,
        "case_count": 8256,
        "train_cases": 8192,
        "dev_cases": 64,
        "updates_per_arm": 8192,
        "training_arms": ["pure_kl"],
        "evaluation_candidates": list(CANDIDATES),
        "checkpoint_steps": [2048, 8192],
        "endpoint_step": 8192,
        "timeout_seconds": 15600,
        "operator_timeout_seconds": 15660,
        "stage_timeout_seconds": {"source": 4500, "training": 7800, "evaluation": 1800},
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
        "route_qualified": False,
        "qualification_allowed": False,
        "promotion_allowed": False,
        "evaluation_before_endpoints_frozen": False,
    }
    if not isinstance(value, dict) or any(
        value.get(k) != v for k, v in expected.items()
    ):
        raise ComparisonError("prospective generalization contract changed")
    if any(value.get("starting_checkpoint", {}).get(k) != v for k, v in START.items()):
        raise ComparisonError("starting checkpoint changed")
    if any(value.get("duration_checkpoint", {}).get(k) != v for k, v in DURATION.items()):
        raise ComparisonError("duration checkpoint changed")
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
    prerequisites = {
        "prior_duration_acceptance": (
            "prior-duration-acceptance-v1.json",
            "309585f5a3d1de4c2d768d81bd09a1438363198bbd3c6ddda674cda81d45238c",
        ),
        "prior_generalization_acceptance": (
            "prior-generalization-acceptance-v1.json",
            "e1352cf2c337aa6c3ba6124043df7c5abfeeeec06498f39a600ad3118a39c6eb",
        ),
        "duration_adapter_manifest": ("duration-adapter-manifest.json", None),
        "duration_prefix_reference": ("duration-prefix-reference-v1.json", None),
        "scale_independent_acceptance": (
            "scale-independent-acceptance-v1.json",
            "cb0381acedde36886199e8dd7278449cd1d0ae819330fa1efafe1e2e6febd9dc",
        ),
        "reuse_inventory": ("reuse-inventory-v1.json", None),
        "plan_data_readiness": ("plan-data-readiness-v1.json", None),
    }
    for key, (name, expected_sha) in prerequisites.items():
        local = HERE / "upload-v1" / name
        _local_binding(value.get(key), local, key)
        if expected_sha is not None and sha(local) != expected_sha:
            raise ComparisonError(f"{key} prerequisite changed")
    readiness = _json(HERE / "upload-v1/plan-data-readiness-v1.json")
    _nonqualifying(readiness, "plan/data readiness")
    if (
        readiness.get("schema") != "natural-pure-kl-coverage-plan-data-readiness/v1"
        or readiness.get("verdict") != "APPROVE_PROSPECTIVE_PLAN_AND_DATA"
        or readiness.get("launch_approved") is not False
    ):
        raise ComparisonError("plan/data readiness contract changed")
    for key, bound in (
        ("plan", value["plan"]),
        ("cases", value["data"]),
        ("prepare", value["code"]["prepare"]),
        ("reuse_inventory", value["reuse_inventory"]),
        ("starting_checkpoint", value["starting_checkpoint"]),
        ("supporting_scale_independent_acceptance", value["scale_independent_acceptance"]),
        ("prior_duration_acceptance", value["prior_duration_acceptance"]),
    ):
        if {
            k: readiness["bindings"].get(key, {}).get(k) for k in ("bytes", "sha256")
        } != {k: bound[k] for k in ("bytes", "sha256")}:
            raise ComparisonError("plan/data readiness binding changed")
    train = payload["training_ids"]
    dev = payload["validation_ids"]
    if len(train) != 8192 or len(dev) != 64 or len(set(train + dev)) != 8256:
        raise ComparisonError("TRAIN/DEV inventory changed")
    return value


def _schedule(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    original = payload["training_order"]
    if (
        len(original) != 8192
        or len({row["case_id"] for row in original}) != 8192
        or [row["step"] for row in original] != list(range(1, 8193))
        or canonical(original) != payload["training_order_sha256"]
    ):
        raise ComparisonError("unique one-pass TRAIN order changed")
    declared = [
        {"step": row["step"], "epoch": 1, "case_id": str(row["case_id"])}
        for row in original
    ]
    if (
        payload["training_schedule"] != declared
        or canonical(declared) != payload["training_schedule_sha256"]
    ):
        raise ComparisonError("declared fixed TRAIN schedule changed")
    return [
        {
            "continuation_step": row["step"],
            "cumulative_step": 2048 + row["step"],
            "epoch": 1,
            "case_id": str(row["case_id"]),
        }
        for row in original
    ]


def _training(
    run: Path, protocol: Mapping[str, Any], payload: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    root = run / "recipient/training/pure_kl"
    rows = _jsonl(root / "updates.jsonl")
    capture_index = {
        **_json(HERE / "upload-v1/training-captures.json"),
        **_json(run / "source/captures.json"),
    }
    schedule = _schedule(payload)
    if len(rows) != 8192:
        raise ComparisonError("continuation update count changed")
    case_buckets = {case["id"]: case["prefix_bucket"] for case in payload["cases"]}
    if set(case_buckets.values()) != set(BUCKETS):
        raise ComparisonError("TRAIN bucket declarations changed")
    bucket_losses: dict[str, list[float]] = {bucket: [] for bucket in BUCKETS}
    for expected, row in zip(schedule, rows, strict=True):
        _nonqualifying(row, "training row")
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
    if _json(root / "starting-checkpoint.json") != protocol["starting_checkpoint"]:
        raise ComparisonError("start checkpoint changed")
    endpoint = _bound(_json(root / "endpoint-08192.json"), "endpoint")
    complete = _json(root / "ARM-COMPLETE.json")
    summary = _json(root / "training-summary.json")
    _nonqualifying(complete, "training completion")
    _nonqualifying(summary, "training summary")
    if (
        complete.get("updates") != 8192
        or complete.get("inherited_updates") != 2048
        or complete.get("lineage_total_updates") != 10240
        or complete.get("checkpoint") != endpoint
        or complete.get("optimizer_deallocated") is not True
        or summary.get("updates") != 8192
        or summary.get("continuation_epochs") != 1
        or summary.get("cumulative_endpoint_step") != 10240
        or summary.get("starting_cumulative_step") != 2048
        or summary.get("unique_cases") != 8192
        or summary.get("cases_per_epoch") != 8192
        or summary.get("checkpoint") != endpoint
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
    reference = _json(HERE / "duration-prefix-reference-v1.json")
    if (
        reference.get("absolute_kl_tolerance") != 1e-5
        or reference.get("descriptive_only") is not True
        or reference.get("prior_acceptance_sha256")
        != "309585f5a3d1de4c2d768d81bd09a1438363198bbd3c6ddda674cda81d45238c"
        or len(reference.get("rows", [])) != 2048
    ):
        raise ComparisonError("prefix replay reference changed")
    deltas = []
    for current, old in zip(rows[:2048], reference["rows"], strict=True):
        if any(
            current[k] != old[k]
            for k in ("case_id", "epoch", "continuation_step")
        ) or current["cumulative_step"] != old["cumulative_step"] + 2048:
            raise ComparisonError("matched first2048 replay identity changed")
        deltas.append(
            abs(
                _finite(current["kl_native_to_mapped"], "current KL")
                - _finite(old["kl_native_to_mapped"], "prior KL")
            )
        )
    return {
        "first2048_replay": {
            "descriptive_only": True,
            "maximum_abs_kl_delta": max(deltas),
            "tolerance": 1e-5,
            "within_tolerance": max(deltas) <= 1e-5,
            "prior_cumulative_step_is_new_study_counter": True,
            "current_lineage_offset": 2048,
            "no_selection_or_qualification": True,
        },
        "updates": binding(root / "updates.jsonl"),
        "summary": binding(root / "training-summary.json"),
        "mean_training_kl_by_bucket": {k: fmean(v) for k, v in bucket_losses.items()},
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
        "duration_endpoint": protocol["duration_checkpoint"],
        "coverage_endpoint": endpoint,
    }
    for candidate in CANDIDATES:
        root = run / "recipient/evaluation" / candidate
        raw = _jsonl(root / "measurements.jsonl")
        for row in raw:
            _nonqualifying(row, "evaluation row")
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
            else _manifest(HERE / "upload-v1/duration-adapter-manifest.json", "duration")[
                "manifest_sha256"
            ]
            if candidate == "duration_endpoint"
            else training["after_manifest_sha256"]
        )
        evidence[candidate] = _control(root, expected)
        memory = _jsonl(root / "memory-observations.jsonl")
        if (
            len(memory) != 64
            or [row.get("case_id") for row in memory] != payload["validation_ids"]
            or [row.get("case_index") for row in memory] != list(range(1, 65))
            or any(
                row.get("candidate") != candidate
                or not _valid_barrier(row.get("barrier"))
                for row in memory
            )
        ):
            raise ComparisonError("evaluation memory barrier inventory changed")
        evidence[candidate]["memory_observations"] = binding(
            root / "memory-observations.jsonl"
        )
    for candidate in CANDIDATES[1:]:
        for a, b in zip(out["starting_checkpoint"], out[candidate], strict=True):
            if (
                a["case_id"] != b["case_id"]
                or a["target_ids"] != b["target_ids"]
                or a["native_logits_sha256"] != b["native_logits_sha256"]
            ):
                raise ComparisonError("native reference changed")

    return out, evidence


def summarize_pair(
    rows: Mapping[str, Sequence[Mapping[str, Any]]], baseline: str
) -> dict[str, Any]:
    buckets = {}
    all_pass = True
    all_kl_pass = True
    all_nll_pass = True
    for bucket in BUCKETS:
        values = {
            name: [r for r in rows[name] if r["bucket"] == bucket]
            for name in CANDIDATES
        }
        start = values[baseline]
        end = values["coverage_endpoint"]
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
                metrics[name]["native_parity_passes"] == 32
                for name in (baseline, "coverage_endpoint")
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
            "absolute_references_by_candidate": {
                name: {
                    "mean_kl_at_most_0_02": item["mean_mapped_native_kl"] <= 0.02,
                    "mean_nll_delta_at_most_0_02": item["mean_mapped_nll_delta"]
                    <= 0.02,
                }
                for name, item in metrics.items()
            },
            "absolute_endpoint_references": {
                "mean_kl_at_most_0_02": metrics["coverage_endpoint"][
                    "mean_mapped_native_kl"
                ]
                <= 0.02,
                "mean_nll_delta_at_most_0_02": metrics["coverage_endpoint"][
                    "mean_mapped_nll_delta"
                ]
                <= 0.02,
            },
        }
    label = (
        "COVERAGE_GENERALIZATION_SUPPORTED"
        if all_pass
        else "COVERAGE_HARMFUL_TRADEOFF"
        if all_kl_pass and not all_nll_pass
        else "COVERAGE_GENERALIZATION_NOT_SUPPORTED"
    )
    return {
        "classification": label,
        "buckets": buckets,
        "relative_gates": GATES,
        "absolute_references_descriptive_only": True,
        **NON_QUALIFYING,
    }


def summarize(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    primary = summarize_pair(rows, "duration_endpoint")
    secondary = summarize_pair(rows, "starting_checkpoint")
    return {
        "classification": primary["classification"],
        "primary_coverage_vs_duration": primary,
        "secondary_coverage_vs_start": secondary,
        "primary_and_secondary_combined": False,
        "contrast": "one-pass broad versus repeated duration schedule; diversity and exposure frequency co-vary",
        **NON_QUALIFYING,
    }


def _validate_recipient_scope(recipient: Mapping[str, Any]) -> None:
    expected = {
        "updates_per_arm": 8192,
        "inherited_updates": 2048,
        "lineage_total_updates": 10240,
        "evaluation_rows": 192,
        "training_only": False,
        "generalization_only": True,
        **NON_QUALIFYING,
    }
    if canonical({key: recipient.get(key) for key in expected}) != canonical(expected):
        raise ComparisonError("recipient lineage or scientific scope changed")


def _source_admission(
    run: Path, protocol: Mapping[str, Any], payload: Mapping[str, Any]
) -> dict[str, Any]:
    new_cases = [
        case
        for case in payload["cases"]
        if case["id"] not in payload["capture_reuse_ids"]
    ]
    sizes = [
        36 * case["render_checks"]["qwen3"]["prefix_tokens"] * 2048 * 4
        for case in new_cases
    ]
    expected = {
        "new_capture_cases": 6208,
        "projected_source_capture_bytes": sum(sizes),
        "maximum_single_capture_spool_bytes": max(sizes),
        "publication_overhead_bytes": 6208 * (2 << 20),
        "fixed_metadata_allowance_bytes": 64 << 20,
        "checkpoint_output_allowance_bytes": 4 << 30,
        "disk_reserve_bytes": 30 << 30,
        "minimum_free_bytes": 1 << 40,
        "timing_basis": protocol["source_capture_timing_basis"],
        "admission_passed": True,
    }
    expected["calculated_required_bytes"] = (
        sum(sizes) + max(sizes) + 6208 * (2 << 20) + (64 << 20) + (4 << 30) + (30 << 30)
    )
    expected["required_free_bytes"] = max(
        1 << 40, expected["calculated_required_bytes"]
    )
    receipt = _json(run / "source-capture-admission.json")
    free = receipt.get("observed_free_bytes")
    if (
        type(free) is not int
        or free < expected["required_free_bytes"]
        or receipt != {**expected, "observed_free_bytes": free}
    ):
        raise ComparisonError("prospective source storage admission changed")
    return binding(run / "source-capture-admission.json")


def _reject_failed_run(run: Path) -> None:
    failures = (
        "FAILED.json",
        "recipient/stage-error.json",
        "source/stage-error.json",
        "failure-final-cleanup.json",
    )
    if not run.is_dir() or any((run / marker).exists() for marker in failures):
        raise ComparisonError("run absent or failed")


def _validate_freeze(
    barrier: Mapping[str, Any], protocol: Mapping[str, Any],
    checkpoints: Mapping[str, Any], endpoint: Mapping[str, Any],
) -> None:
    _nonqualifying(barrier, "endpoint freeze")
    if (
        _finite(barrier.get("unix"), "endpoint freeze timestamp") <= 0
        or barrier.get("starting_checkpoint") != protocol["starting_checkpoint"]
        or barrier.get("endpoints") != {"pure_kl": endpoint}
        or barrier.get("duration_checkpoint") != protocol["duration_checkpoint"]
        or barrier.get("candidates") != checkpoints
        or barrier.get("duration_adapter_manifest") != protocol["duration_adapter_manifest"]
        or barrier.get("dev_evaluation_observed") is not False
        or barrier.get("quality_certified") is not False
    ):
        raise ComparisonError("endpoint freeze barrier changed")


def compare(run: Path, protocol_path: Path, expected_sha: str) -> dict[str, Any]:
    if sha(protocol_path) != expected_sha:
        raise ComparisonError("protocol changed")
    payload = _json(HERE / "cases-v1.json")
    protocol = _protocol(_json(protocol_path), protocol_path, payload)
    _reject_failed_run(run)
    result = _json(run / "result.json")
    work = _json(run / "WORK-COMPLETE.json")
    if (
        result.get("schema") != "natural-pure-kl-coverage-result/v1"
        or result.get("training_captures_reused") != 2048
        or result.get("dev_captures") != 64
        or result.get("training_captures_new") != 6144
        or result.get("source_captures_new") != 6208
        or result.get("source_captures_total") != 8256
        or result.get("evaluation_rows") != 192
        or result.get("updates_per_arm") != 8192
        or result.get("inherited_updates") != 2048
        or result.get("lineage_total_updates") != 10240
        or result.get("training_arms") != 1
        or result.get("evaluation_candidates") != 3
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
    admission = _source_admission(run, protocol, payload)
    all_old = _json(HERE / "upload-v1/training-captures.json")
    train = all_old
    reused_ids = payload["capture_reuse_ids"]
    if len(reused_ids) != 2048 or set(reused_ids) != set(train):
        raise ComparisonError("reused TRAIN source order changed")
    new_ids = [case["id"] for case in payload["cases"] if case["id"] not in train]
    dev = _json(run / "source/captures.json")
    if (
        len(train) != 2048
        or len(dev) != 6208
        or set(dev) != set(new_ids)
        or set(train) & set(dev)
    ):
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
    _validate_recipient_scope(recipient)
    result_rows = recipient.get("results")
    if (
        recipient.get("training_endpoints") != {"pure_kl": endpoint}
        or not isinstance(result_rows, dict)
        or set(result_rows) != set(CANDIDATES)
        or recipient.get("models_frozen") is not True
        or recipient.get("source_files_unchanged") is not True
    ):
        raise ComparisonError("recipient result changed")
    checkpoints = {
        "starting_checkpoint": protocol["starting_checkpoint"],
        "duration_endpoint": protocol["duration_checkpoint"],
        "coverage_endpoint": endpoint,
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
            or record.get("memory_observations", {}).get("bytes")
            != evaluation[candidate]["memory_observations"]["bytes"]
            or record.get("memory_observations", {}).get("sha256")
            != evaluation[candidate]["memory_observations"]["sha256"]
            or Path(str(record.get("memory_observations", {}).get("path")))
            != Path(str(protocol["output_root"]))
            / "run-v1/recipient/evaluation"
            / candidate
            / "memory-observations.jsonl"
            or record.get("candidate_manifest_sha256")
            != evaluation[candidate]["candidate_manifest_sha256"]
        ):
            raise ComparisonError("evaluation receipt changed")
    barrier = _json(run / "recipient/ENDPOINT-FROZEN.json")
    _validate_freeze(barrier, protocol, checkpoints, endpoint)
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
        (run / "source-files-before.json", reused_ids),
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
        [("source_capture", None, step, 6208) for step in range(1, 6209)]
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
    run_pid = _json(run / "RUN.json").get("pid")
    if isinstance(run_pid, bool) or not isinstance(run_pid, int) or run_pid <= 0:
        raise ComparisonError("run PID changed")
    for row in progress:
        _resources(row.get("resources"), protocol, run_pid)
        current = row.get("progress", {})
        if current.get("stage") == "training" and not _valid_barrier(
            current.get("post_update_memory_barrier")
        ):
            raise ComparisonError("post-update memory barrier changed")
        if current.get("stage") == "evaluation" and not _valid_barrier(
            current.get("post_case_memory_barrier")
        ):
            raise ComparisonError("post-case memory barrier changed")
    return {
        "schema": SCHEMA,
        "protocol": binding(protocol_path),
        "comparator": binding(Path(__file__)),
        "run": str(run.resolve()),
        "training": training,
        "source_capture_admission": admission,
        "evaluation": evaluation,
        "decision": summarize(rows),
        "training_only": False,
        "generalization_only": True,
        **NON_QUALIFYING,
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
