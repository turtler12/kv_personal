"""Fail-closed metadata replay and prospective decision for the natural pilot."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from statistics import fmean
import sys
from typing import Any, Mapping, Sequence


SCHEMA = "natural-scale-pilot-comparison/v1"
ARMS = ("native_cached", "mapped_correct_source", "physical_source_zero",
        "shuffled_source", "frozen_untrained_mapper")
BUCKETS = ("approximately-256", "approximately-512")
OLD_COMPARATOR_SHA256 = "bb550fab1897a202dea593e8a6179830c37aa1d01b4a872761626fb38c0c2a88"
PARENT_CHECKPOINT = {
    "bytes": 392225205,
    "sha256": "222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137",
}
REFERENCE_CHECKPOINT = {
    "bytes": 392225017,
    "sha256": "2f64d70bbe3990942c641c669ba2761b339ca80fef1f54709b5db4a070c91c1c",
}
FIRST_BLOCK_REFERENCE = {
    "bytes": 3440051,
    "sha256": "bd0154931434d19538904f3078262f1f828d25beac8a629d210a14fde8bcb6d3",
}
PROTOCOL = {
    "bytes": 6608,
    "sha256": "bf9fe275783574f349df6609efcb79e1298ea9981d6780b736ba4919c8d8e428",
}
REFERENCE_MANIFEST = {
    "bytes": 3976,
    "sha256": "96540470838ec9f97d5a6b1d4d17d17e0e9adfaa9fd09325ccfc3ca0d8d2c6cb",
}
PARITY = {"exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5}
HERE = Path(__file__).resolve().parent


class ComparisonError(ValueError):
    """Completed pilot evidence is missing, malformed, or inconsistent."""


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha(path)}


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
        raise ComparisonError(f"JSONL rows must be objects: {path}")
    return rows


def _finite(value: Any, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ComparisonError("numeric evidence is nonfinite")
    result = float(value)
    if positive and result <= 0:
        raise ComparisonError("numeric evidence must be positive")
    return result


def _bound_remote(record: Any, *, label: str) -> dict[str, Any]:
    if (not isinstance(record, dict) or set(record) != {"path", "bytes", "sha256"}
            or not isinstance(record["path"], str) or not record["path"]
            or isinstance(record["bytes"], bool) or not isinstance(record["bytes"], int)
            or record["bytes"] <= 0 or not isinstance(record["sha256"], str)
            or len(record["sha256"]) != 64):
        raise ComparisonError(f"{label} binding changed")
    return record


def _frozen_binding(record: Any, expected: Mapping[str, Any], *, label: str) -> dict[str, Any]:
    bound = _bound_remote(record, label=label)
    if bound["bytes"] != expected["bytes"] or bound["sha256"] != expected["sha256"]:
        raise ComparisonError(f"{label} frozen artifact changed")
    return bound


def _manifest(path: Path, *, label: str) -> dict[str, Any]:
    value = _json(path)
    if not isinstance(value, dict) or value.get("finite") is not True:
        raise ComparisonError(f"{label} manifest is nonfinite")
    body = dict(value)
    observed = body.pop("manifest_sha256", None)
    if observed != canonical(body) or value.get("tensor_count") != len(value.get("tensors", [])):
        raise ComparisonError(f"{label} manifest digest changed")
    return value


def _cleanup(path: Path, *, label: str) -> None:
    if _json(path) != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
        raise ComparisonError(f"{label} cleanup is not strict zero")


def _load_old_validator() -> Any:
    path = HERE.parent / "native-relative-transfer-v1" / "compare_results.py"
    if sha(path) != OLD_COMPARATOR_SHA256:
        raise ComparisonError("frozen row validator changed")
    name = "natural_pilot_frozen_row_validator"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ComparisonError("cannot load frozen row validator")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
    return module


def _inputs() -> tuple[dict[str, Any], dict[str, Any], Path]:
    protocol_path = HERE / "protocol-gh200-v1.json"
    data_path = HERE / "cases-v1.json"
    if (protocol_path.stat().st_size != PROTOCOL["bytes"]
            or sha(protocol_path) != PROTOCOL["sha256"]):
        raise ComparisonError("frozen protocol artifact changed")
    protocol, payload = _json(protocol_path), _json(data_path)
    if (protocol.get("schema") != "natural-scale-pilot-protocol/v1"
            or protocol.get("data", {}).get("sha256") != sha(data_path)
            or protocol.get("seed") != 2026100101
            or protocol.get("case_count") != 2112
            or protocol.get("train_cases") != 2048
            or protocol.get("validation_cases") != 64
            or protocol.get("updates") != 2048
            or protocol.get("checkpoint_steps") != [0, 1024, 2048]
            or protocol.get("sole_evaluation_step") != 2048
            or protocol.get("comparison_baselines") != ["parent", "reference"]
            or protocol.get("first_block_parity") != {"rows": 512, "atol": 1e-5}
            or protocol.get("parity") != PARITY
            or protocol.get("optimizer") != {"name": "AdamW", "lr": 1e-5, "eps": 1e-6,
                                               "weight_decay": 0.01, "foreach": False,
                                               "clip_norm": 1.0}
            or protocol.get("objective") != {"ce": 1.0, "kl_native_to_mapped": 1.0,
                                              "normalized_prefix_cache_mse": 0.02}
            or protocol.get("validation_gates_per_bucket") != {
                "minimum_mean_nll_gap_improvement": 0.1,
                "minimum_mean_teacher_kl_improvement": 0.1,
                "minimum_joint_improved_cases": 20,
                "source_control_mean_nll_and_kl_strict_advantage": True,
                "minimum_cases_beating_all_controls": 20,
            }
            or protocol.get("absolute_diagnostic_gates_per_bucket") != {
                "maximum_nll_gap": 0.02, "maximum_teacher_kl": 0.02,
            }):
        raise ComparisonError("frozen protocol decision contract changed")
    _frozen_binding(protocol.get("checkpoint"), PARENT_CHECKPOINT, label="parent checkpoint")
    _frozen_binding(
        protocol.get("reference_checkpoint"), REFERENCE_CHECKPOINT,
        label="reference checkpoint",
    )
    _frozen_binding(
        protocol.get("first_block_reference"), FIRST_BLOCK_REFERENCE,
        label="first block reference",
    )
    data_binding = _bound_remote(protocol.get("data"), label="scale data")
    if data_binding["bytes"] != data_path.stat().st_size or data_binding["sha256"] != sha(data_path):
        raise ComparisonError("scale data binding changed")
    prepare_path = HERE / "prepare_data.py"
    spec = importlib.util.spec_from_file_location("pilot_compare_prepare", prepare_path)
    if spec is None or spec.loader is None:
        raise ComparisonError("cannot load data validator")
    prepare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare)
    prepare.validate_payload(payload)
    old_rows = (HERE.parent / "natural-coverage-pilot-v1/retrieved-v1/gh200/run-v1/"
                "recipient/training/updates.jsonl")
    if (sha(old_rows) != FIRST_BLOCK_REFERENCE["sha256"]
            or old_rows.stat().st_size != FIRST_BLOCK_REFERENCE["bytes"]):
        raise ComparisonError("first block reference changed")
    return protocol, payload, protocol_path


def _validate_update_math(row: Mapping[str, Any]) -> None:
    ce = _finite(row.get("ce"))
    kl = _finite(row.get("kl_native_to_mapped"))
    mse = _finite(row.get("normalized_prefix_cache_mse"))
    loss = _finite(row.get("loss"))
    gradient = _finite(row.get("pre_clip_grad_norm"), positive=True)
    if (abs(loss - (ce + kl + 0.02 * mse)) > 1e-5
            or row.get("clip_norm") != 1.0
            or row.get("clip_applied") is not (gradient > 1.0)
            or abs(_finite(row.get("clip_scale")) - min(1.0, 1.0 / gradient)) > 1e-7
            or row.get("input_cache_gradient_tensors") != 64):
        raise ComparisonError("training objective or clipping evidence changed")


def _validate_training_summary(
    summary: Mapping[str, Any], totals: Mapping[str, int], after: Mapping[str, Any],
) -> None:
    if (any(summary.get(key) != 2048 for key in totals)
            or summary.get("updates") != 2048 or summary.get("epochs") != 1
            or summary.get("blocks") != 16 or summary.get("cases_per_block") != 128
            or summary.get("unique_cases") != 2048
            or summary.get("quality_certified") is not False
            or summary.get("promotion_allowed") is not False):
        raise ComparisonError("training summary call totals changed")
    if summary.get("endpoint_manifest_sha256") != after.get("manifest_sha256"):
        raise ComparisonError("training endpoint manifest binding changed")


def _manifest_value(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("finite") is not True:
        raise ComparisonError(f"{label} adapter manifest is nonfinite")
    body = dict(value)
    observed = body.pop("manifest_sha256", None)
    tensors = value.get("tensors")
    if (observed != canonical(body) or not isinstance(tensors, list) or not tensors
            or value.get("tensor_count") != len(tensors)
            or any(not isinstance(row, dict) or row.get("finite") is not True for row in tensors)):
        raise ComparisonError(f"{label} adapter manifest changed")
    return value


def _validate_control_evidence(
    root: Path, *, expected_candidate_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    before = _json(root / "adapter-before.json")
    after = _json(root / "adapter-after.json")
    if before != after or not isinstance(before, list) or len(before) != 2:
        raise ComparisonError("trained/default adapter manifests changed during validation")
    for index, manifest in enumerate(before):
        _manifest_value(manifest, label=f"validation adapter {index}")
    if expected_candidate_manifest is not None and before[0] != expected_candidate_manifest:
        raise ComparisonError("validation candidate manifest differs from frozen checkpoint")
    control = _json(root / "default-weight-control.json")
    if (control.get("control") != "frozen_untrained_mapper"
            or control.get("adapter_class") != "PositionAwareAdapter"
            or control.get("dimensions") != {"source_layers": 36, "source_width": 2048,
                                               "target_layers": 32, "target_width": 6144,
                                               "rank": 256, "residual_rank": 64}
            or control.get("seed") != 2026093004
            or control.get("dtype") != "float32"
            or control.get("copied_buffers") != ["selected", "x_mean", "x_scale", "y_mean", "y_scale"]
            or control.get("normalization_buffers") != ["x_mean", "x_scale", "y_mean", "y_scale"]
            or not isinstance(control.get("normalization_sha256"), str)
            or len(control["normalization_sha256"]) != 64
            or control.get("parameter_initialization") != "adapter_class_default_initialization"
            or control.get("parameter_names") != ["bias", "decoder", "encoder", "film_scale_bias",
                                                   "film_scale_weight", "film_shift_bias",
                                                   "film_shift_weight", "residual_down", "residual_up"]
            or control.get("position_feature_schema") != "mesh-alignment-geometry/v1"
            or control.get("position_feature_width") != 8
            or control.get("endpoint_parameters_copied") is not False
            or control.get("buffer_values_equal") is not True
            or control.get("buffer_storage_aliased") is not False
            or control.get("parameter_storage_aliased") is not False
            or control.get("training") is not False
            or control.get("all_parameters_frozen") is not True):
        raise ComparisonError("default-weight control construction changed")
    return {"adapter_before": binding(root / "adapter-before.json"),
            "adapter_after": binding(root / "adapter-after.json"),
            "default_weight_control": binding(root / "default-weight-control.json"),
            "candidate_manifest_sha256": before[0]["manifest_sha256"]}


def _lifecycle(run: Path, protocol_path: Path) -> dict[str, Any]:
    if not run.is_dir() or (run / "FAILED.json").exists():
        raise ComparisonError("run is absent or failed")
    protocol_sha = sha(protocol_path)
    result_path = run / "result.json"
    result, work, done = _json(result_path), _json(run / "WORK-COMPLETE.json"), _json(run / "DONE.json")
    exit_record = _json(run.with_suffix(".exit.json"))
    result_sha = sha(result_path)
    if (result != {"schema": "natural-scale-pilot-result/v1", "updates": 2048,
                   "source_captures": 2112, "validation_cases_per_endpoint": 64,
                   "protocol_sha256": protocol_sha, "quality_certified": False,
                   "promotion_allowed": False}
            or set(work) != {"unix", "pid", "result_sha256", "protocol_sha256",
                             "quality_certified", "promotion_allowed"}
            or work.get("protocol_sha256") != protocol_sha or work.get("result_sha256") != result_sha
            or work.get("quality_certified") is not False or work.get("promotion_allowed") is not False
            or done != {"result_sha256": result_sha, "protocol_sha256": protocol_sha,
                        "driver_pid": done.get("driver_pid"), "exit_code": 0,
                        "lock_released": True, "quality_certified": False}
            or not isinstance(done.get("driver_pid"), int)
            or work.get("pid") != done["driver_pid"] or _finite(work.get("unix"), positive=True) <= 0
            or exit_record.get("pid") != done["driver_pid"] or exit_record.get("returncode") != 0
            or exit_record.get("error") is not None or exit_record.get("driver_running") is not False
            or exit_record.get("protocol_sha256") != protocol_sha
            or exit_record.get("quality_certified") is not False):
        raise ComparisonError("terminal lifecycle evidence changed")
    _cleanup(run / "source/cleanup.json", label="source")
    _cleanup(run / "recipient/cleanup.json", label="recipient")
    return {"result": binding(result_path), "work_complete": binding(run / "WORK-COMPLETE.json"),
            "done": binding(run / "DONE.json"), "outer_exit": binding(run.with_suffix(".exit.json"))}


def _captures(run: Path, payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    source = run / "source"
    before = _manifest(source / "parameter-before.json", label="source before")
    after = _manifest(source / "parameter-after.json", label="source after")
    if before != after:
        raise ComparisonError("frozen source model changed")
    captures = _json(source / "captures.json")
    cases = payload["cases"]
    if not isinstance(captures, dict) or set(captures) != {case["id"] for case in cases}:
        raise ComparisonError("source capture inventory changed")
    for case in cases:
        capture = captures[case["id"]]
        prefix = case["render_checks"]["qwen3"]["prefix_ids"]
        proof = capture.get("prefill_proof", {})
        _bound_remote(capture.get("file"), label="source capture")
        if (capture.get("article_sha256") != case["article_sha256"]
                or capture.get("shape") != [36, prefix["count"], 2048]
                or proof.get("resulting_cache_tokens") != prefix["count"]
                or canonical(proof.get("consumed_input_ids")) != prefix["sha256"]
                or proof.get("input_ids_sha256") != canonical([proof.get("consumed_input_ids")])):
            raise ComparisonError("source capture identity or prefix proof changed")
    return captures, {"captures": binding(source / "captures.json"),
                      "parameter_manifest_sha256": before["manifest_sha256"]}


def _training(run: Path, payload: Mapping[str, Any], captures: Mapping[str, Any]) -> dict[str, Any]:
    root = run / "recipient/training"
    rows = _jsonl(root / "updates.jsonl")
    schedule = payload["training_order"]
    if len(rows) != 2048 or len(schedule) != 2048:
        raise ComparisonError("training update count changed")
    totals = Counter()
    for row, expected in zip(rows, schedule, strict=True):
        case = next(case for case in payload["cases"] if case["id"] == expected["case_id"])
        if any(row.get(key) != expected[key] for key in ("step", "block", "case_id")):
            raise ComparisonError("training order changed")
        for key in ("ce", "kl_native_to_mapped", "normalized_prefix_cache_mse", "loss",
                    "pre_clip_grad_norm", "input_cache_gradient_norm"):
            _finite(row.get(key), positive=key in {"pre_clip_grad_norm", "input_cache_gradient_norm"})
        _validate_update_math(row)
        if (row.get("scored_tokens") != 64
                or row.get("target_ids_sha256") != case["render_checks"]["phi3"]["target_ids"]["sha256"]
                or row.get("source_file") != captures[row["case_id"]]["file"]
                or row.get("source_frozen") is not True or row.get("recipient_frozen") is not True
                or row.get("clip_norm") != 1.0):
            raise ComparisonError("training token or frozen-domain evidence changed")
        for key in ("teacher_forward_calls", "mapped_forward_calls", "source_mappings",
                    "optimizer_updates"):
            if row.get(key) != 1:
                raise ComparisonError("training call count changed")
            totals[key] += 1
        teacher, mapped = row.get("teacher_full_prefix_proof"), row.get("mapped_suffix_only_proof")
        if (not isinstance(teacher, dict) or teacher.get("execution_kind") != "native_full"
                or teacher.get("input_tokens") != case["render_checks"]["phi3"]["prefix_tokens"] + 64
                or not isinstance(mapped, dict) or mapped.get("execution_kind") != "cached_suffix"
                or mapped.get("input_tokens") != 64
                or mapped.get("cache_tokens_consumed") != case["render_checks"]["phi3"]["prefix_tokens"]
                or teacher.get("target_ids") != mapped.get("target_ids")
                or canonical(teacher.get("target_ids"))
                != case["render_checks"]["phi3"]["target_ids"]["sha256"]):
            raise ComparisonError("training forward proof changed")
    if set(totals.values()) != {2048}:
        raise ComparisonError("training aggregate calls changed")
    summary = _json(root / "training-summary.json")
    reference_path = (HERE.parent / "natural-coverage-pilot-v1/retrieved-v1/gh200/run-v1/"
                      "recipient/training/updates.jsonl")
    reference = _jsonl(reference_path)
    maximum_delta = 0.0
    for current, previous in zip(rows[:512], reference, strict=True):
        if (current["step"], current["case_id"]) != (previous["step"], previous["case_id"]):
            raise ComparisonError("first block reference order changed")
        maximum_delta = max(maximum_delta, *(abs(current[key] - previous[key]) for key in
            ("ce", "kl_native_to_mapped", "normalized_prefix_cache_mse", "loss")))
    parity = summary.get("first_block_parity", {})
    _frozen_binding(
        parity.get("reference"), FIRST_BLOCK_REFERENCE,
        label="summary first block reference",
    )
    if (maximum_delta > 1e-5 or parity.get("passed") is not True or parity.get("rows") != 512
            or parity.get("atol") != 1e-5
            or parity.get("maximum_absolute_delta") != maximum_delta):
        raise ComparisonError("first block numerical parity changed")
    for key in ("first_loss", "last_loss", "minimum_pre_clip_grad_norm",
                "maximum_pre_clip_grad_norm"):
        _finite(summary.get(key), positive="grad_norm" in key)
    checkpoints = summary.get("checkpoints")
    if not isinstance(checkpoints, dict) or set(checkpoints) != {"0", "1024", "2048"}:
        raise ComparisonError("checkpoint inventory changed")
    for step, record in checkpoints.items():
        _bound_remote(record, label=f"step {step} checkpoint")
        metadata = _json(root / f"step-{int(step):05d}.json")
        if metadata != record:
            raise ComparisonError("checkpoint metadata differs from training summary")
    barrier = _json(root / "ENDPOINT-FROZEN.json")
    barrier_time = _finite(barrier.get("unix"), positive=True)
    if (barrier.get("checkpoint") != checkpoints["2048"]
            or barrier.get("quality_certified") is not False
            or barrier.get("validation_outcomes_observed") is not False
            or summary.get("sole_evaluation_step") != 2048):
        raise ComparisonError("sole endpoint freeze barrier changed")
    before = _manifest(root / "adapter-before.json", label="adapter before")
    after = _manifest(root / "adapter-after.json", label="adapter after")
    _validate_training_summary(summary, totals, after)
    if before["manifest_sha256"] == after["manifest_sha256"]:
        raise ComparisonError("trained adapter did not change")
    return {"updates": binding(root / "updates.jsonl"), "summary": binding(root / "training-summary.json"),
            "barrier": binding(root / "ENDPOINT-FROZEN.json"), "barrier_unix": barrier_time,
            "checkpoints": checkpoints, "before_manifest": before, "after_manifest": after}


def _recipient_result(run: Path, training: Mapping[str, Any], protocol: Mapping[str, Any]) -> dict[str, Any]:
    path = run / "recipient/result.json"
    value = _json(path)
    results = value.get("results")
    if (value.get("models_frozen") is not True or value.get("source_files_unchanged") is not True
            or value.get("quality_certified") is not False
            or value.get("promotion_allowed") is not False
            or not isinstance(results, dict) or set(results) != {"parent", "reference", "endpoint"}):
        raise ComparisonError("recipient result envelope changed")
    for label, checkpoint in (("parent", training["checkpoints"]["0"]),
                              ("reference", protocol["reference_checkpoint"]),
                              ("endpoint", training["checkpoints"]["2048"])):
        result = results[label]
        local = run / f"recipient/{label}/measurements.jsonl"
        if (result.get("rows") != 64 or result.get("checkpoint") != checkpoint
                or result.get("measurements", {}).get("bytes") != local.stat().st_size
                or result.get("measurements", {}).get("sha256") != sha(local)):
            raise ComparisonError(f"{label} recipient result binding changed")
    return binding(path)


def _validate_progress(rows: Sequence[Mapping[str, Any]], barrier_unix: float) -> None:
    validation = [row for row in rows
                  if row.get("progress", {}).get("stage") in {"parent", "reference", "endpoint"}]
    expected = [(stage, completed, 64) for stage in ("parent", "reference", "endpoint")
                for completed in range(1, 65)]
    observed = [(row.get("progress", {}).get("stage"),
                 row.get("progress", {}).get("completed"),
                 row.get("progress", {}).get("total")) for row in validation]
    if (observed != expected
            or any(_finite(row.get("unix")) < barrier_unix for row in validation)):
        raise ComparisonError("validation did not occur after endpoint freeze")


def _validate_measurement_identity(
    rows: Sequence[Mapping[str, Any]], cases: Sequence[Mapping[str, Any]],
    label: str, checkpoint_sha256: str,
) -> None:
    if (len(rows) != 64
            or [row.get("case_id") for row in rows] != [case["id"] for case in cases]
            or any(row.get("endpoint") != label for row in rows)
            or any(row.get("checkpoint_sha256") != checkpoint_sha256 for row in rows)):
        raise ComparisonError(f"{label} validation inventory changed")


def _validate_native_replay(
    parent: Mapping[str, Any], endpoint: Mapping[str, Any],
) -> None:
    if (parent["case_id"] != endpoint["case_id"]
            or parent["target_ids"] != endpoint["target_ids"]
            or parent["native_argmax"] != endpoint["native_argmax"]
            or not isinstance(parent["native_logits_sha256"], str)
            or len(parent["native_logits_sha256"]) != 64
            or parent["native_logits_sha256"] != endpoint["native_logits_sha256"]
            or abs(parent["native_nll"] - endpoint["native_nll"]) > PARITY["nll_tolerance"]
            or abs(parent["arms"]["native_cached"]["kl"]
                   - endpoint["arms"]["native_cached"]["kl"]) > PARITY["kl_tolerance"]):
        raise ComparisonError("parent/endpoint native Phi reference changed")


def _validation(
    run: Path, payload: Mapping[str, Any], captures: dict[str, Any],
    training: Mapping[str, Any], protocol: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    validator = _load_old_validator()
    cases = [case for case in payload["cases"] if case["id"] in payload["validation_ids"]]
    wrong = {row["case_id"]: row for row in payload["wrong_source_evidence"]}
    progress = _jsonl(run / "resource-observations.jsonl")
    _validate_progress(progress, float(training["barrier_unix"]))
    parsed: dict[str, list[dict[str, Any]]] = {}
    evidence: dict[str, Any] = {}
    recipient = run / "recipient"
    reference_manifest_path = (HERE.parent / "natural-coverage-pilot-v1/retrieved-v1/gh200/"
                           "run-v1/recipient/training/adapter-after.json")
    if (reference_manifest_path.stat().st_size != REFERENCE_MANIFEST["bytes"]
            or sha(reference_manifest_path) != REFERENCE_MANIFEST["sha256"]):
        raise ComparisonError("reference manifest artifact changed")
    reference_manifest = _manifest(reference_manifest_path, label="reference endpoint")
    expected_manifests = {"parent": training["before_manifest"],
                          "reference": reference_manifest,
                          "endpoint": training["after_manifest"]}
    expected_checkpoints = {"parent": training["checkpoints"]["0"]["sha256"],
                            "reference": protocol["reference_checkpoint"]["sha256"],
                            "endpoint": training["checkpoints"]["2048"]["sha256"]}
    for label in ("parent", "reference", "endpoint"):
        root = recipient / label
        rows = _jsonl(root / "measurements.jsonl")
        _validate_measurement_identity(rows, cases, label, expected_checkpoints[label])
        control_evidence = _validate_control_evidence(
            root, expected_candidate_manifest=expected_manifests[label]
        )
        parsed[label] = [
            validator._validate_row(row, case, "phi3", "gh200", captures, wrong)
            for row, case in zip(rows, cases, strict=True)
        ]
        evidence[label] = {"measurements": binding(root / "measurements.jsonl"),
                           **control_evidence}
    evidence["reference_manifest"] = binding(reference_manifest_path)
    for label in ("reference", "endpoint"):
        for parent, endpoint in zip(parsed["parent"], parsed[label], strict=True):
            _validate_native_replay(parent, endpoint)
    return parsed, evidence


def score_rows(parent: Sequence[Mapping[str, Any]], endpoint: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(parent) != 64 or len(endpoint) != 64:
        raise ComparisonError("decision requires exactly 64 paired rows")
    buckets: dict[str, Any] = {}
    all_pass = True
    for bucket in BUCKETS:
        pairs = [(a, b) for a, b in zip(parent, endpoint, strict=True)
                 if a.get("bucket") == bucket and b.get("bucket") == bucket]
        if len(pairs) != 32:
            raise ComparisonError("decision bucket inventory changed")
        p_map = [a["arms"]["mapped_correct_source"] for a, _ in pairs]
        e_map = [b["arms"]["mapped_correct_source"] for _, b in pairs]
        gap_gain = fmean(row["nll_delta"] for row in p_map) - fmean(row["nll_delta"] for row in e_map)
        kl_gain = fmean(row["kl"] for row in p_map) - fmean(row["kl"] for row in e_map)
        joint = sum(e["nll_delta"] < p["nll_delta"] and e["kl"] < p["kl"]
                    for p, e in zip(p_map, e_map, strict=True))
        control_means: dict[str, Any] = {}
        for control in ("physical_source_zero", "shuffled_source", "frozen_untrained_mapper"):
            control_rows = [row["arms"][control] for _, row in pairs]
            control_means[control] = {
                "nll_advantage": fmean(row["arm_nll"] for row in control_rows)
                - fmean(row["arm_nll"] for row in e_map),
                "kl_advantage": fmean(row["kl"] for row in control_rows)
                - fmean(row["kl"] for row in e_map),
            }
        beat_all = sum(all(
            e["arms"]["mapped_correct_source"]["arm_nll"] < e["arms"][control]["arm_nll"]
            and e["arms"]["mapped_correct_source"]["kl"] < e["arms"][control]["kl"]
            for control in ("physical_source_zero", "shuffled_source", "frozen_untrained_mapper")
        ) for _, e in pairs)
        criteria = {
            "mean_nll_gap_improvement_at_least_0_10": gap_gain >= 0.1,
            "mean_teacher_kl_improvement_at_least_0_10": kl_gain >= 0.1,
            "joint_improved_cases_at_least_20": joint >= 20,
            "mapped_mean_beats_each_control": all(
                values["nll_advantage"] > 0 and values["kl_advantage"] > 0
                for values in control_means.values()
            ),
            "cases_beating_all_controls_at_least_20": beat_all >= 20,
        }
        absolute = {"mean_nll_gap_at_most_0_02": fmean(row["nll_delta"] for row in e_map) <= 0.02,
                    "mean_teacher_kl_at_most_0_02": fmean(row["kl"] for row in e_map) <= 0.02}
        all_pass = all_pass and all(criteria.values())
        buckets[bucket] = {"mean_nll_gap_improvement": gap_gain,
                           "mean_teacher_kl_improvement": kl_gain,
                           "joint_improved_cases": joint, "control_mean_advantages": control_means,
                           "cases_beating_all_controls": beat_all,
                           "relative_criteria": criteria, "absolute_diagnostics": absolute}
    return {"buckets": buckets, "relative_pilot_criteria_passed": all_pass,
            "quality_certified": False, "route_qualified": False, "promotion_allowed": False}


def score_three(rows: Mapping[str, Any]) -> dict[str, Any]:
    versus_parent = score_rows(rows["parent"], rows["endpoint"])
    versus_reference = score_rows(rows["reference"], rows["endpoint"])
    four_way: dict[str, Any] = {}
    for bucket in BUCKETS:
        selected = [(parent, reference, endpoint) for parent, reference, endpoint in zip(
            rows["parent"], rows["reference"], rows["endpoint"], strict=True
        ) if parent.get("bucket") == reference.get("bucket") == endpoint.get("bucket") == bucket]
        if (len(selected) != 32 or any(
                parent.get("case_id") != reference.get("case_id")
                or parent.get("case_id") != endpoint.get("case_id")
                for parent, reference, endpoint in selected)):
            raise ComparisonError("three-way decision bucket inventory changed")
        count = sum(
            endpoint["arms"]["mapped_correct_source"]["nll_delta"]
            < parent["arms"]["mapped_correct_source"]["nll_delta"]
            and endpoint["arms"]["mapped_correct_source"]["kl"]
            < parent["arms"]["mapped_correct_source"]["kl"]
            and endpoint["arms"]["mapped_correct_source"]["nll_delta"]
            < reference["arms"]["mapped_correct_source"]["nll_delta"]
            and endpoint["arms"]["mapped_correct_source"]["kl"]
            < reference["arms"]["mapped_correct_source"]["kl"]
            for parent, reference, endpoint in selected
        )
        four_way[bucket] = {"joint_improved_cases": count,
                            "joint_improved_cases_at_least_20": count >= 20}
    supported = (versus_parent["relative_pilot_criteria_passed"]
                 and versus_reference["relative_pilot_criteria_passed"]
                 and all(value["joint_improved_cases_at_least_20"]
                         for value in four_way.values()))
    improves_over_reference_only = (versus_reference["relative_pilot_criteria_passed"]
                                    and not versus_parent["relative_pilot_criteria_passed"])
    return {"versus_parent": versus_parent, "versus_reference": versus_reference,
                "four_way_joint_improvement": four_way,
                "scale_schedule_supported": supported,
                "classification": "2048_UNIQUE_SCHEDULE_SUPPORTED" if supported else (
                    "IMPROVES_OVER_512_ONLY" if improves_over_reference_only
                    else "2048_UNIQUE_SCHEDULE_NOT_SUPPORTED"),
                "quality_certified": False, "route_qualified": False, "promotion_allowed": False}


def compare(run: Path) -> dict[str, Any]:
    protocol, payload, protocol_path = _inputs()
    lifecycle = _lifecycle(run, protocol_path)
    captures, source = _captures(run, payload)
    training = _training(run, payload, captures)
    rows, validation = _validation(run, payload, captures, training, protocol)
    validation["recipient_result"] = _recipient_result(run, training, protocol)
    decision = score_three(rows)
    recipient = run / "recipient"
    recipient_before = _manifest(recipient / "parameter-before.json", label="recipient before")
    recipient_after = _manifest(recipient / "parameter-after.json", label="recipient after")
    if recipient_before != recipient_after:
        raise ComparisonError("frozen Phi recipient changed")
    result = {"schema": SCHEMA, "protocol": binding(protocol_path),
              "data": binding(HERE / "cases-v1.json"), "run": str(run.resolve()),
              "lifecycle": lifecycle, "source": source, "training": training,
              "validation": validation, "decision": decision,
              "recipient_manifest_sha256": recipient_before["manifest_sha256"],
              "quality_certified": False, "route_qualified": False, "promotion_allowed": False}
    del protocol
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise ComparisonError("comparison output must be exclusive")
    result = compare(args.run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
