"""Fail-closed comparison for the fresh-TRAIN three-objective fitting diagnostic."""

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

SCHEMA = "phi-granite-training-fit-continuation-comparison/v1"
ARMS = ("pure_kl",)
CANDIDATES = ("starting_checkpoint", "continued_pure_kl")
BUCKETS = ("approximately-256", "approximately-512")
CONTROLS = ("physical_source_zero", "shuffled_source", "frozen_untrained_mapper")
PARITY = {"exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5}
START = {
    "bytes": 616454201,
    "sha256": "d3a9de9ea448a0fea4e43c36c589ddce1d5a07ef0bb5a92a8fef684376a6b17d",
}
SOURCE_FIT_PROTOCOL_SHA = "1668e46d06ba36c2222eace73719704526675ed5f149423d2e13b48bfd64e217"
SOURCE_FIT_COMPARISON_SHA = "85878d51053fa517722a1864a57d68e80f9ccc482fdb4e1b04c1a8273e83c147"
SOURCE_FIT_COMPLETION_SHA = "264a2988954c31de0eca1fdad2c990168b6858a3c798b66a12c0f67711b5aa15"
SOURCE_FIT_ACCEPTANCE_SHA = "1a89f3a170de32b9947b42baf7740f054d801d12a73be8bf381c15514246e509"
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


def _valid_barrier(value: Any) -> bool:
    if (not isinstance(value, dict)
            or value.get("sequence") != ["gc.collect", "cuda.synchronize",
                "cuda.empty_cache", "cuda.synchronize"]
            or set(value) != {"sequence", "before", "after", "observed_peak_allocated",
                              "observed_peak_reserved"}):
        return False
    for phase in ("before", "after"):
        row = value.get(phase)
        if (not isinstance(row, dict) or set(row) != {"allocated", "reserved"}
                or any(isinstance(item, bool) or not isinstance(item, int) or item < 0
                       for item in row.values()) or row["reserved"] < row["allocated"]):
            return False
    return (value["after"]["allocated"] <= value["before"]["allocated"]
            and value["after"]["reserved"] <= value["before"]["reserved"])


def _resources(value: Any, protocol: Mapping[str, Any], run_pid: int) -> None:
    if not isinstance(value, dict):
        raise ComparisonError("resource observation changed")
    cuda = protocol["cuda"]
    gpu, host, processes = value.get("gpu"), value.get("host_memory"), value.get("processes")
    if (not isinstance(gpu, dict) or gpu.get("uuid") != cuda["gpu_uuid"]
            or not isinstance(host, dict) or not isinstance(processes, list)
            or _finite(value.get("unix"), "resource timestamp") <= 0
            or not isinstance(value.get("own_bytes"), int)
            or value["own_bytes"] < 0 or value["own_bytes"] > cuda["process_ceiling_bytes"]
            or not isinstance(value.get("free_disk_bytes"), int)
            or value["free_disk_bytes"] < cuda["disk_reserve_bytes"]
            or host.get("process_rss_bytes", cuda["process_rss_ceiling_bytes"] + 1)
            > cuda["process_rss_ceiling_bytes"]):
        raise ComparisonError("resource limits changed")
    allowed = {cuda["protected_pid"], run_pid}
    if any(not isinstance(row, dict) or row.get("pid") not in allowed
           or not isinstance(row.get("used_bytes"), int) or row["used_bytes"] < 0
           for row in processes):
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
            "source_layers": 32,
            "source_width": 6144,
            "target_layers": 40,
            "target_width": 2048,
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
    # Frozen validator's legacy host argument selects five-arm validation, not hardware.
    parsed = validator._validate_row(clone, case, "granite", "gh200", captures, wrong)
    parsed["parity"] = parity
    return parsed


def _protocol(value: Any, path: Path, payload: Mapping[str, Any]) -> Mapping[str, Any]:
    import objective_switch

    expected = objective_switch.specification("pure_kl")
    if (
        not isinstance(value, dict)
        or value.get("schema") != "phi-granite-training-fit-continuation-protocol/v1"
        or value.get("seed") != 2026100108
        or value.get("case_count") != 16
        or value.get("updates_per_arm") != 1536
        or value.get("training_arms") != ["pure_kl"]
        or value.get("evaluation_candidates") != list(CANDIDATES)
        or value.get("objectives") != {"pure_kl": expected}
        or expected.get("weight_sweep") is not False
        or value.get("checkpoint_steps") != [512, 2048]
        or value.get("endpoint_step") != 2048
        or value.get("optimizer")
        != {
            "name": "AdamW",
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "clip_norm": 1.0,
        }
        or value.get("timeout_seconds") != 4200
        or value.get("operator_timeout_seconds") != 4260
        or value.get("stage_timeout_seconds") != {"training": 3000, "evaluation": 900}
        or value.get("starting_checkpoint", {}).get("sha256") != START["sha256"]
        or value.get("starting_checkpoint", {}).get("bytes") != START["bytes"]
        or value.get("fit_criterion_per_bucket") != {"maximum_mean_native_kl": 0.02}
        or value.get("quality_certified") is not False
        or value.get("promotion_allowed") is not False
    ):
        raise ComparisonError("prospective continuation contract changed")
    schedule = _schedule(payload)
    if value.get("training_schedule_sha256") != canonical(schedule):
        raise ComparisonError("continuation schedule changed")
    comparator = value.get("code", {}).get("comparator")
    _local_binding(
        comparator, HERE / "upload-v1/compare_continuation.py", "protocol comparator"
    )
    acceptance_path = HERE / "upload-v1/source-independent-acceptance-v1.json"
    _local_binding(
        value.get("source_independent_acceptance"),
        acceptance_path,
        "source independent acceptance",
    )
    acceptance = _json(acceptance_path)
    if (
        value.get("source_fit_protocol", {}).get("sha256") != SOURCE_FIT_PROTOCOL_SHA
        or value.get("source_comparison", {}).get("sha256") != SOURCE_FIT_COMPARISON_SHA
        or value.get("source_completion_observations", {}).get("sha256")
        != SOURCE_FIT_COMPLETION_SHA
        or value.get("source_independent_acceptance", {}).get("sha256")
        != SOURCE_FIT_ACCEPTANCE_SHA
        or acceptance.get("schema")
        != "phi-granite-training-fit-diagnostic-retry-v2-independent-acceptance/v1"
        or acceptance.get("verdict") != "PASS_EXECUTION_FIT_NOT_DEMONSTRATED"
        or acceptance.get("execution_validated") is not True
        or acceptance.get("quality_certified") is not False
        or acceptance.get("qualification_allowed") is not False
        or acceptance.get("promotion_allowed") is not False
    ):
        raise ComparisonError("source independent acceptance changed")
    return value


def _schedule(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    ids = list(payload["case_ids"])
    return [
        {
            "continuation_step": s,
            "cumulative_step": 512 + s,
            "epoch": 33 + (s - 1) // 16,
            "case_id": ids[(s - 1) % 16],
        }
        for s in range(1, 1537)
    ]


def _training(
    run: Path, protocol: Mapping[str, Any], payload: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    root = run / "recipient/training/pure_kl"
    rows = _jsonl(root / "updates.jsonl")
    schedule = _schedule(payload)
    if len(rows) != 1536:
        raise ComparisonError("continuation update count changed")
    case_buckets = {case["id"]: case["prefix_bucket"] for case in payload["cases"]}
    if set(case_buckets.values()) != set(BUCKETS):
        raise ComparisonError("TRAIN bucket declarations changed")
    epoch_values: dict[str, dict[int, list[float]]] = {
        bucket: {epoch: [] for epoch in range(33, 129)} for bucket in BUCKETS
    }
    for expected, row in zip(schedule, rows, strict=True):
        if (
            {k: row.get(k) for k in expected} != expected
            or row.get("objective") != protocol["objectives"]["pure_kl"]
            or row.get("optimizer_updates") != 1
            or row.get("source_frozen") is not True
            or row.get("recipient_frozen") is not True
        ):
            raise ComparisonError("continuation update identity changed")
        kl = _finite(row.get("kl_native_to_mapped"), "KL")
        loss = _finite(row.get("loss"), "loss")
        if (
            abs(loss - kl) > 1e-5
            or _finite(row.get("pre_clip_grad_norm"), "gradient") <= 0
        ):
            raise ComparisonError("pure-KL arithmetic changed")
        epoch_values[case_buckets[expected["case_id"]]][expected["epoch"]].append(kl)
    reset = _json(root / "arm-reset.json")
    if (
        reset.get("optimizer_fresh") is not True
        or reset.get("optimizer_state_resumed") is not False
        or reset.get("starting_checkpoint") != protocol["starting_checkpoint"]
        or reset.get("schedule_sha256") != canonical(schedule)
    ):
        raise ComparisonError("fresh optimizer reset changed")
    if _json(root / "step-00512.json") != protocol["starting_checkpoint"]:
        raise ComparisonError("start checkpoint changed")
    endpoint = _bound(_json(root / "step-02048.json"), "endpoint")
    complete = _json(root / "ARM-COMPLETE.json")
    summary = _json(root / "training-summary.json")
    if (
        complete.get("updates") != 1536
        or complete.get("checkpoint") != endpoint
        or complete.get("optimizer_deallocated") is not True
        or summary.get("updates") != 1536
        or summary.get("continuation_epochs") != 96
        or summary.get("cumulative_endpoint_step") != 2048
        or summary.get("checkpoint") != endpoint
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
    means = {
        bucket: {
            str(epoch): fmean(values)
            for epoch, values in epochs.items()
            if len(values) == 8
        }
        for bucket, epochs in epoch_values.items()
    }
    if any(len(values) != 96 for values in means.values()):
        raise ComparisonError("per-bucket epoch inventory changed")
    return {
        "updates": binding(root / "updates.jsonl"),
        "summary": binding(root / "training-summary.json"),
        "epoch_mean_kl_by_bucket": means,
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
        "continued_pure_kl": endpoint,
    }
    for candidate in CANDIDATES:
        root = run / "recipient/evaluation" / candidate
        raw = _jsonl(root / "measurements.jsonl")
        if len(raw) != 16 or [r.get("case_id") for r in raw] != payload["case_ids"]:
            raise ComparisonError("evaluation inventory changed")
        if any(
            r.get("candidate") != candidate
            or r.get("checkpoint_sha256") != checks[candidate]["sha256"]
            or r.get("optimizer_updates") != 0
            or r.get("quality_certified") is not False
            or r.get("promotion_allowed") is not False
            for r in raw
        ):
            raise ComparisonError("evaluation lineage changed")
        out[candidate] = [
            _parsed_row(validator, r, c, captures, wrong)
            for r, c in zip(raw, payload["cases"], strict=True)
        ]
        expected = (
            training["before_manifest_sha256"]
            if candidate == "starting_checkpoint"
            else training["after_manifest_sha256"]
        )
        evidence[candidate] = _control(root, expected)
        memory = _jsonl(root / "memory-observations.jsonl")
        if (len(memory) != 16
                or [row.get("case_id") for row in memory] != payload["case_ids"]
                or [row.get("case_index") for row in memory] != list(range(1, 17))
                or any(row.get("candidate") != candidate
                       or not _valid_barrier(row.get("barrier")) for row in memory)):
            raise ComparisonError("evaluation memory barrier inventory changed")
        evidence[candidate]["memory_observations"] = binding(
            root / "memory-observations.jsonl"
        )
    for a, b in zip(out["starting_checkpoint"], out["continued_pure_kl"], strict=True):
        if (
            a["case_id"] != b["case_id"]
            or a["target_ids"] != b["target_ids"]
            or a["native_argmax"] != b["native_argmax"]
            or a["native_logits_sha256"] != b["native_logits_sha256"]
            or abs(a["native_nll"] - b["native_nll"]) > 1e-4
        ):
            raise ComparisonError("native reference changed")
    return out, evidence


def _slope(values: Sequence[float]) -> float:
    xs = range(len(values))
    mx = fmean(xs)
    my = fmean(values)
    return sum((x - mx) * (y - my) for x, y in zip(xs, values, strict=True)) / sum(
        (x - mx) ** 2 for x in xs
    )


def summarize(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    epoch_means_by_bucket: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    result = {}
    fit = True
    for bucket in BUCKETS:
        selected = {
            c: [r for r in rows[c] if r["bucket"] == bucket] for c in CANDIDATES
        }
        if any(len(v) != 8 for v in selected.values()):
            raise ComparisonError("bucket inventory changed")
        metrics = {}
        for candidate, values in selected.items():
            mapped = [r["arms"]["mapped_correct_source"] for r in values]
            kl = fmean(r["kl"] for r in mapped)
            metrics[candidate] = {
                "mean_mapped_native_kl": kl,
                "mean_mapped_nll_delta": fmean(r["nll_delta"] for r in mapped),
                "fit_criterion_passed": kl <= 0.02,
                "control_advantages": {
                    ctl: {
                        "mean_kl_advantage_over_mapped": fmean(
                            r["arms"][ctl]["kl"] for r in values
                        )
                        - kl,
                        "mean_nll_advantage_over_mapped": fmean(
                            r["arms"][ctl]["nll_delta"] for r in values
                        )
                        - fmean(r["nll_delta"] for r in mapped),
                    }
                    for ctl in CONTROLS
                },
            }
        endpoint_pass = metrics["continued_pure_kl"]["fit_criterion_passed"]
        fit &= endpoint_pass
        bucket_epoch_means = epoch_means_by_bucket.get(bucket)
        if not isinstance(bucket_epoch_means, Mapping):
            raise ComparisonError("per-bucket epoch means changed")
        vals = [float(bucket_epoch_means[str(e)]) for e in range(113, 129)]
        last8 = vals[-8:]
        slope = _slope(vals)
        rel = (last8[0] - last8[-1]) / last8[0]
        result[bucket] = {
            "candidates": metrics,
            "final_16_epoch_slope": slope,
            "final_8_relative_improvement": rel,
            "plateau_consistent": (not endpoint_pass and slope >= -1e-4 and rel < 0.05),
        }
    if fit:
        classification = "TRAIN_FIT_REACHED_AT_CUMULATIVE_2048"
    elif all(
        v["plateau_consistent"]
        for v in result.values()
        if not v["candidates"]["continued_pure_kl"]["fit_criterion_passed"]
    ):
        classification = "TRAIN_FIT_NOT_REACHED_PLATEAU_CONSISTENT"
    else:
        classification = "TRAIN_FIT_NOT_REACHED_STILL_DECLINING"
    return {
        "classification": classification,
        "buckets": result,
        "fit_threshold": 0.02,
        "plateau_descriptive_only": True,
        "quality_certified": False,
        "promotion_allowed": False,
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
        result.get("schema") != "phi-granite-training-fit-continuation-result/v1"
        or result.get("source_captures_reused") != 16
        or result.get("updates_per_arm") != 1536
        or result.get("training_arms") != 1
        or result.get("evaluation_candidates") != 2
        or result.get("protocol_sha256") != expected_sha
        or result.get("training_only") is not True
        or result.get("fit_diagnostic_only") is not True
        or result.get("qualification_allowed") is not False
        or result.get("winner_selected") is not False
        or result.get("quality_certified") is not False
        or result.get("route_qualified") is not False
        or result.get("promotion_allowed") is not False
        or work.get("result_sha256") != sha(run / "result.json")
        or work.get("protocol_sha256") != expected_sha
        or work.get("training_only") is not True
        or work.get("fit_diagnostic_only") is not True
        or work.get("qualification_allowed") is not False
        or work.get("winner_selected") is not False
        or work.get("quality_certified") is not False
        or work.get("route_qualified") is not False
        or work.get("promotion_allowed") is not False
    ):
        raise ComparisonError("result envelope changed")
    capture_index = HERE / "upload-v1/source-captures.json"
    _local_binding(
        protocol["source_capture_index"], capture_index, "source capture index"
    )
    captures = _json(capture_index)
    if set(captures) != set(payload["case_ids"]):
        raise ComparisonError("source inventory changed")
    training, endpoint = _training(run, protocol, payload)
    rows, evaluation = _evaluation(run, protocol, payload, captures, endpoint, training)
    recipient = _json(run / "recipient/result.json")
    result_rows = recipient.get("results")
    if (
        recipient.get("updates_per_arm") != 1536
        or recipient.get("training_endpoints") != {"pure_kl": endpoint}
        or not isinstance(result_rows, dict)
        or set(result_rows) != set(CANDIDATES)
        or recipient.get("models_frozen") is not True
        or recipient.get("source_files_unchanged") is not True
        or recipient.get("training_only") is not True
        or recipient.get("fit_diagnostic_only") is not True
        or recipient.get("qualification_allowed") is not False
        or recipient.get("winner_selected") is not False
        or recipient.get("quality_certified") is not False
        or recipient.get("route_qualified") is not False
        or recipient.get("promotion_allowed") is not False
    ):
        raise ComparisonError("recipient result changed")
    checkpoints = {
        "starting_checkpoint": protocol["starting_checkpoint"],
        "continued_pure_kl": endpoint,
    }
    for candidate in CANDIDATES:
        record = result_rows[candidate]
        measurements = run / "recipient/evaluation" / candidate / "measurements.jsonl"
        if (
            not isinstance(record, dict)
            or record.get("rows") != 16
            or record.get("checkpoint") != checkpoints[candidate]
            or record.get("measurements", {}).get("bytes")
            != measurements.stat().st_size
            or record.get("measurements", {}).get("sha256") != sha(measurements)
            or record.get("memory_observations", {}).get("bytes")
            != evaluation[candidate]["memory_observations"]["bytes"]
            or record.get("memory_observations", {}).get("sha256")
            != evaluation[candidate]["memory_observations"]["sha256"]
            or Path(str(record.get("memory_observations", {}).get("path")))
            != Path(str(protocol["output_root"])) / "run-v1/recipient/evaluation" \
                / candidate / "memory-observations.jsonl"
            or record.get("candidate_manifest_sha256")
            != evaluation[candidate]["candidate_manifest_sha256"]
        ):
            raise ComparisonError("evaluation receipt changed")
    barrier = _json(run / "recipient/ENDPOINTS-FROZEN.json")
    if (
        _finite(barrier.get("unix"), "endpoint barrier time") <= 0
        or barrier.get("starting_checkpoint") != protocol["starting_checkpoint"]
        or barrier.get("endpoints") != {"pure_kl": endpoint}
        or barrier.get("train_evaluation_observed") is not False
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
    expected_files = {
        case_id: captures[case_id]["file"] for case_id in payload["case_ids"]
    }
    for receipt in (
        run / "source-files-before.json",
        run / "recipient/source-files-after.json",
    ):
        if _json(receipt) != {
            "case_ids": payload["case_ids"],
            "files": expected_files,
            "source_files_unchanged": True,
        }:
            raise ComparisonError("source physical binding receipt changed")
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
    expected = [("training", "pure_kl", step, 1536) for step in range(1, 1537)] + [
        ("evaluation", candidate, step, 16)
        for candidate in CANDIDATES
        for step in range(1, 17)
    ]
    if observed != expected:
        raise ComparisonError("progress inventory changed")
    run_record = _json(run / "RUN.json")
    run_pid = run_record.get("pid")
    if isinstance(run_pid, bool) or not isinstance(run_pid, int) or run_pid <= 0:
        raise ComparisonError("run PID changed")
    for row in progress:
        _resources(row.get("resources"), protocol, run_pid)
        p = row.get("progress", {})
        if (p.get("stage") == "training"
                and not _valid_barrier(p.get("post_update_memory_barrier"))):
            raise ComparisonError("post-update memory barrier changed")
        if (p.get("stage") == "evaluation"
                and not _valid_barrier(p.get("post_case_memory_barrier"))):
            raise ComparisonError("post-case memory barrier changed")
        if (p.get("stage") == "evaluation"
                and _finite(row.get("unix"), "evaluation timestamp") < barrier["unix"]):
            raise ComparisonError("evaluation preceded endpoint freeze")
    return {
        "schema": SCHEMA,
        "protocol": binding(protocol_path),
        "comparator": binding(Path(__file__)),
        "run": str(run.resolve()),
        "training": training,
        "evaluation": evaluation,
        "decision": summarize(rows, training["epoch_mean_kl_by_bucket"]),
        "training_only": True,
        "fit_diagnostic_only": True,
        "qualification_allowed": False,
        "winner_selected": False,
        "quality_certified": False,
        "route_qualified": False,
        "promotion_allowed": False,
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
