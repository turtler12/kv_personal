"""Fail-closed replay and prospective decision for the objective ablation pilot."""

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


SCHEMA = "natural-objective-ablation-comparison/v1"
ARMS = ("native_cached", "mapped_correct_source", "physical_source_zero",
        "shuffled_source", "frozen_untrained_mapper")
TRAINING_ARMS = ("unchanged_objective", "kl_cache_ablation")
CANDIDATES = ("starting_checkpoint", *TRAINING_ARMS)
BUCKETS = ("approximately-256", "approximately-512")
CONTROLS = ("physical_source_zero", "shuffled_source", "frozen_untrained_mapper")
OLD_COMPARATOR_SHA256 = "bb550fab1897a202dea593e8a6179830c37aa1d01b4a872761626fb38c0c2a88"
PROTOCOL = {"bytes": 8585, "sha256": "42825802ad9bf54b7319ec4c20f4f7f478a624997f15ecabbf2201e669760a48"}
START = {"bytes": 392225017, "sha256": "0bbb5ecbc3182170fa43cff360ee07739add3fa8ea94c8396c0d7cf63193ad37"}
PARITY = {"exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5}
HERE = Path(__file__).resolve().parent


class ComparisonError(ValueError):
    """Completed evidence is missing, malformed, or inconsistent."""


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()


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


def _bound(record: Any, *, label: str) -> dict[str, Any]:
    if (not isinstance(record, dict) or set(record) != {"path", "bytes", "sha256"}
            or not isinstance(record["path"], str) or not record["path"]
            or isinstance(record["bytes"], bool) or not isinstance(record["bytes"], int)
            or record["bytes"] <= 0 or not isinstance(record["sha256"], str)
            or len(record["sha256"]) != 64):
        raise ComparisonError(f"{label} binding changed")
    return record


def _manifest_value(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("finite") is not True:
        raise ComparisonError(f"{label} manifest is nonfinite")
    body = dict(value)
    observed = body.pop("manifest_sha256", None)
    tensors = value.get("tensors")
    if (observed != canonical(body) or not isinstance(tensors, list) or not tensors
            or value.get("tensor_count") != len(tensors)
            or any(not isinstance(row, dict) or row.get("finite") is not True for row in tensors)):
        raise ComparisonError(f"{label} manifest changed")
    return value


def _manifest(path: Path, *, label: str) -> dict[str, Any]:
    return _manifest_value(_json(path), label=label)


def _cleanup(path: Path, *, label: str) -> None:
    if _json(path) != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
        raise ComparisonError(f"{label} cleanup is not strict zero")


def _load_old_validator() -> Any:
    path = HERE.parent / "native-relative-transfer-v1" / "compare_results.py"
    if sha(path) != OLD_COMPARATOR_SHA256:
        raise ComparisonError("frozen row validator changed")
    name = "objective_ablation_frozen_row_validator"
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
    protocol_path, data_path = HERE / "protocol-gh200-v1.json", HERE / "cases-v1.json"
    if protocol_path.stat().st_size != PROTOCOL["bytes"] or sha(protocol_path) != PROTOCOL["sha256"]:
        raise ComparisonError("frozen protocol artifact changed")
    protocol, payload = _json(protocol_path), _json(data_path)
    expected_gates = {
        "minimum_cases_beating_all_controls": 20,
        "minimum_joint_improved_cases_over_unchanged": 20,
        "minimum_mean_nll_gap_improvement_over_unchanged": 0.1,
        "minimum_mean_teacher_kl_improvement_over_unchanged": 0.1,
        "no_worse_mean_nll_and_kl_than_starting_checkpoint": True,
        "source_control_mean_nll_and_kl_strict_advantage": True,
    }
    if (protocol.get("schema") != "natural-objective-ablation-pilot-protocol/v1"
            or protocol.get("seed") != 2026100105 or protocol.get("case_count") != 576
            or protocol.get("train_cases") != 512 or protocol.get("dev_cases") != 64
            or protocol.get("updates_per_arm") != 512
            or protocol.get("training_arms") != list(TRAINING_ARMS)
            or protocol.get("evaluation_candidates") != list(CANDIDATES)
            or protocol.get("measurement_arms") != list(ARMS)
            or protocol.get("comparison_baselines") != ["unchanged_objective", "starting_checkpoint"]
            or protocol.get("checkpoint_steps") != [512]
            or protocol.get("endpoint_step") != 512
            or protocol.get("starting_checkpoint", {}).get("bytes") != START["bytes"]
            or protocol.get("starting_checkpoint", {}).get("sha256") != START["sha256"]
            or protocol.get("relative_gates_per_bucket") != expected_gates
            or protocol.get("absolute_diagnostic_gates_per_bucket")
            != {"maximum_nll_gap": 0.02, "maximum_teacher_kl": 0.02}
            or protocol.get("classification_pass") != "KL_CACHE_OBJECTIVE_ABLATION_SUPPORTED"
            or protocol.get("classification_fail") != "KL_CACHE_OBJECTIVE_ABLATION_NOT_SUPPORTED"
            or protocol.get("parity") != PARITY
            or protocol.get("optimizer") != {"name": "AdamW", "lr": 1e-5,
                "eps": 1e-6, "weight_decay": 0.01, "foreach": False,
                "clip_norm": 1.0}
            or protocol.get("objectives") != {label: _objective(label)
                                               for label in TRAINING_ARMS}
            or protocol.get("training_authorized") is not True
            or protocol.get("dev_before_endpoints_frozen") is not False
            or protocol.get("quality_certified") is not False
            or protocol.get("promotion_allowed") is not False):
        raise ComparisonError("frozen protocol decision contract changed")
    data = _bound(protocol.get("data"), label="ablation data")
    if data["bytes"] != data_path.stat().st_size or data["sha256"] != sha(data_path):
        raise ComparisonError("ablation data binding changed")
    prepare_path = HERE / "prepare_data.py"
    spec = importlib.util.spec_from_file_location("ablation_compare_prepare", prepare_path)
    if spec is None or spec.loader is None:
        raise ComparisonError("cannot load data validator")
    prepare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare)
    prepare.validate_payload(payload)
    schedule = _training_schedule(payload)
    validation_ids = [case["id"] for case in payload["cases"]
                      if case["study_split"] == "validation"]
    if (protocol.get("training_schedule_sha256") != canonical(schedule)
            or protocol.get("dev_case_ids_sha256") != canonical(validation_ids)):
        raise ComparisonError("frozen TRAIN schedule or DEV inventory changed")
    return protocol, payload, protocol_path


def _lifecycle(run: Path, protocol_path: Path) -> dict[str, Any]:
    if not run.is_dir() or (run / "FAILED.json").exists():
        raise ComparisonError("run is absent or failed")
    protocol_sha = sha(protocol_path)
    result_path = run / "result.json"
    result, work, done = _json(result_path), _json(run / "WORK-COMPLETE.json"), _json(run / "DONE.json")
    exit_record = _json(run.with_suffix(".exit.json"))
    result_sha = sha(result_path)
    expected = {"schema": "natural-objective-ablation-pilot-result/v1",
        "source_captures": 576, "updates_per_arm": 512, "training_arms": 2,
        "dev_cases_per_candidate": 64, "evaluation_candidates": 3,
        "protocol_sha256": protocol_sha, "quality_certified": False,
        "promotion_allowed": False}
    if (result != expected
            or set(work) != {"unix", "pid", "result_sha256", "protocol_sha256",
                             "quality_certified", "promotion_allowed"}
            or work.get("protocol_sha256") != protocol_sha
            or work.get("result_sha256") != result_sha or work.get("quality_certified") is not False
            or work.get("promotion_allowed") is not False or not isinstance(work.get("pid"), int)
            or _finite(work.get("unix"), positive=True) <= 0
            or done != {"result_sha256": result_sha, "protocol_sha256": protocol_sha,
                        "driver_pid": done.get("driver_pid"), "exit_code": 0,
                        "lock_released": True, "quality_certified": False}
            or done.get("driver_pid") != work.get("pid")
            or exit_record.get("pid") != done.get("driver_pid")
            or exit_record.get("returncode") != 0 or exit_record.get("error") is not None
            or exit_record.get("driver_running") is not False
            or exit_record.get("protocol_sha256") != protocol_sha
            or exit_record.get("quality_certified") is not False):
        raise ComparisonError("terminal lifecycle evidence changed")
    _cleanup(run / "source/cleanup.json", label="source")
    _cleanup(run / "recipient/cleanup.json", label="recipient")
    return {"result": binding(result_path), "work_complete": binding(run / "WORK-COMPLETE.json"),
            "done": binding(run / "DONE.json"), "outer_exit": binding(run.with_suffix(".exit.json"))}


def _captures(run: Path, payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    source = run / "source"
    before, after = _manifest(source / "parameter-before.json", label="source before"), _manifest(source / "parameter-after.json", label="source after")
    if before != after:
        raise ComparisonError("frozen source model changed")
    captures = _json(source / "captures.json")
    cases = payload["cases"]
    if not isinstance(captures, dict) or set(captures) != {case["id"] for case in cases}:
        raise ComparisonError("source capture inventory changed")
    for case in cases:
        capture, prefix = captures[case["id"]], case["render_checks"]["qwen3"]["prefix_ids"]
        proof = capture.get("prefill_proof", {})
        _bound(capture.get("file"), label="source capture")
        if (capture.get("article_sha256") != case["article_sha256"]
                or capture.get("shape") != [36, prefix["count"], 2048]
                or proof.get("resulting_cache_tokens") != prefix["count"]
                or canonical(proof.get("consumed_input_ids")) != prefix["sha256"]
                or proof.get("input_ids_sha256") != canonical([proof.get("consumed_input_ids")])):
            raise ComparisonError("source capture identity or prefix proof changed")
    return captures, {"captures": binding(source / "captures.json"),
                      "parameter_manifest_sha256": before["manifest_sha256"]}


def _objective(label: str) -> dict[str, Any]:
    return {"label": label, "ce_coefficient": 1.0 if label == "unchanged_objective" else 0.0,
            "kl_native_to_mapped_coefficient": 1.0,
            "normalized_prefix_cache_mse_coefficient": 0.02, "weight_sweep": False}


def _validate_update(row: Mapping[str, Any], case: Mapping[str, Any], capture: Mapping[str, Any], label: str) -> None:
    ce, kl, mse, loss = (_finite(row.get(key)) for key in
                         ("ce", "kl_native_to_mapped", "normalized_prefix_cache_mse", "loss"))
    gradient = _finite(row.get("pre_clip_grad_norm"), positive=True)
    expected_loss = (ce if label == "unchanged_objective" else 0.0) + kl + 0.02 * mse
    teacher, mapped = row.get("teacher_full_prefix_proof"), row.get("mapped_suffix_only_proof")
    target = case["render_checks"]["phi3"]["target_ids"]
    prefix = case["render_checks"]["phi3"]["prefix_tokens"]
    teacher_trace, mapped_trace = row.get("teacher_forward_trace"), row.get("mapped_forward_trace")
    traces_valid = (isinstance(teacher, dict) and isinstance(mapped, dict)
        and isinstance(teacher_trace, list) and len(teacher_trace) == 1
        and isinstance(mapped_trace, list) and len(mapped_trace) == 1
        and teacher_trace[0].get("model_id") == "phi3"
        and teacher_trace[0].get("purpose") == f"objective_ablation_{label}_teacher"
        and teacher_trace[0].get("input_tokens") == prefix + 64
        and teacher_trace[0].get("input_ids_sha256") == teacher.get("input_ids_sha256")
        and teacher_trace[0].get("cache_present") is False
        and mapped_trace[0].get("model_id") == "phi3"
        and mapped_trace[0].get("purpose") == f"objective_ablation_{label}_mapped"
        and mapped_trace[0].get("input_tokens") == 64
        and mapped_trace[0].get("input_ids_sha256") == mapped.get("input_ids_sha256")
        and mapped_trace[0].get("cache_present") is True
        and mapped_trace[0].get("cache_seq_length") == prefix)
    if (row.get("objective") != _objective(label) or abs(loss - expected_loss) > 1e-5
            or row.get("clip_norm") != 1.0 or row.get("clip_applied") is not (gradient > 1.0)
            or abs(_finite(row.get("clip_scale")) - min(1.0, 1.0 / gradient)) > 1e-7
            or _finite(row.get("input_cache_gradient_norm"), positive=True) <= 0
            or row.get("input_cache_gradient_tensors") != 64 or row.get("scored_tokens") != 64
            or row.get("target_ids_sha256") != target["sha256"]
            or row.get("source_file") != capture["file"]
            or row.get("source_frozen") is not True or row.get("recipient_frozen") is not True
            or any(row.get(key) != 1 for key in ("teacher_forward_calls", "mapped_forward_calls",
                                                  "source_mappings", "optimizer_updates"))
            or not isinstance(teacher, dict) or teacher.get("execution_kind") != "native_full"
            or teacher.get("input_tokens") != prefix + 64
            or not isinstance(mapped, dict) or mapped.get("execution_kind") != "cached_suffix"
            or mapped.get("input_tokens") != 64 or mapped.get("cache_tokens_consumed") != prefix
            or teacher.get("target_ids") != mapped.get("target_ids")
            or canonical(teacher.get("target_ids")) != target["sha256"]
            or teacher.get("target_ids_sha256") != target["sha256"]
            or mapped.get("target_ids_sha256") != target["sha256"]
            or not traces_valid):
        raise ComparisonError("training objective, lineage, or forward proof changed")


def _training_schedule(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    training = [case for case in payload["cases"] if case["study_split"] == "training"]
    if len(training) != 512 or payload["cases"][:512] != training:
        raise ComparisonError("frozen training inventory changed")
    return [{"step": index + 1, "block": index // 128 + 1, "case_id": case["id"]}
            for index, case in enumerate(training)]


def _training_arm(run: Path, payload: Mapping[str, Any], captures: Mapping[str, Any],
                  label: str, starting_checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    root = run / "recipient/training" / label
    rows, schedule = _jsonl(root / "updates.jsonl"), _training_schedule(payload)
    if len(rows) != 512 or len(schedule) != 512:
        raise ComparisonError("training update count changed")
    indexed = {case["id"]: case for case in payload["cases"]}
    totals = Counter()
    for row, expected in zip(rows, schedule, strict=True):
        if any(row.get(key) != expected[key] for key in ("step", "block", "case_id")):
            raise ComparisonError("training order changed")
        _validate_update(row, indexed[row["case_id"]], captures[row["case_id"]], label)
        for key in ("teacher_forward_calls", "mapped_forward_calls", "source_mappings", "optimizer_updates"):
            totals[key] += int(row[key])
    summary = _json(root / "training-summary.json")
    before, after = _manifest(root / "adapter-before.json", label=f"{label} before"), _manifest(root / "adapter-after.json", label=f"{label} after")
    model_before, model_after = _manifest(root / "model-before.json", label=f"{label} model before"), _manifest(root / "model-after.json", label=f"{label} model after")
    checkpoint = _bound(summary.get("checkpoint"), label=f"{label} checkpoint")
    reset, complete = _json(root / "arm-reset.json"), _json(root / "ARM-COMPLETE.json")
    if (before["manifest_sha256"] == after["manifest_sha256"] or model_before != model_after
            or summary.get("objective") != _objective(label) or summary.get("updates") != 512
            or summary.get("epochs") != 1 or summary.get("blocks") != 4
            or summary.get("cases_per_block") != 128 or summary.get("unique_cases") != 512
            or any(summary.get(key) != 512 for key in totals)
            or summary.get("starting_manifest_sha256") != before["manifest_sha256"]
            or summary.get("endpoint_manifest_sha256") != after["manifest_sha256"]
            or summary.get("schedule_sha256") != canonical(schedule)
            or summary.get("quality_certified") is not False or summary.get("promotion_allowed") is not False
            or reset != {"seed": 2026100105, "starting_checkpoint": starting_checkpoint,
                         "starting_manifest_sha256": before["manifest_sha256"],
                         "schedule_sha256": canonical(schedule), "optimizer_fresh": True,
                         "rng_initial_seed": 2026100105,
                         "objective": _objective(label)}
            or complete != {"arm": label, "updates": 512, "optimizer_deallocated": True,
                            "checkpoint": checkpoint, "quality_certified": False,
                            "promotion_allowed": False}
            or _json(root / "step-00512.json") != checkpoint):
        raise ComparisonError(f"{label} training lineage or summary changed")
    for key in ("first_loss", "last_loss", "minimum_pre_clip_grad_norm", "maximum_pre_clip_grad_norm"):
        _finite(summary.get(key), positive="grad_norm" in key)
    _cleanup(root / "cleanup.json", label=f"{label} training")
    return {"updates": binding(root / "updates.jsonl"), "summary": binding(root / "training-summary.json"),
            "arm_complete": binding(root / "ARM-COMPLETE.json"), "checkpoint": checkpoint,
            "before_manifest": before, "after_manifest": after,
            "model_manifest_sha256": model_before["manifest_sha256"]}


def _training(run: Path, payload: Mapping[str, Any], captures: Mapping[str, Any],
              protocol: Mapping[str, Any]) -> dict[str, Any]:
    starting = _bound(protocol.get("starting_checkpoint"), label="starting checkpoint")
    arms = {label: _training_arm(run, payload, captures, label, starting)
            for label in TRAINING_ARMS}
    if arms[TRAINING_ARMS[0]]["before_manifest"] != arms[TRAINING_ARMS[1]]["before_manifest"]:
        raise ComparisonError("training arms did not start identically")
    barrier_path = run / "recipient/ENDPOINTS-FROZEN.json"
    barrier = _json(barrier_path)
    unix = _finite(barrier.get("unix"), positive=True)
    expected_endpoints = {label: arms[label]["checkpoint"] for label in TRAINING_ARMS}
    if (barrier != {"unix": barrier.get("unix"), "starting_checkpoint": starting,
                    "endpoints": expected_endpoints,
                    "starting_manifest_sha256": arms[TRAINING_ARMS[0]]["before_manifest"]["manifest_sha256"],
                    "dev_outcomes_observed": False, "quality_certified": False}):
        raise ComparisonError("combined endpoint freeze barrier changed")
    return {"arms": arms, "barrier": binding(barrier_path), "barrier_unix": unix}


def _validate_progress(rows: Sequence[Mapping[str, Any]], barrier_unix: float) -> None:
    source_expected = [("source_capture", None, completed, 576)
                       for completed in range(1, 577)]
    training_expected = [("training", arm, completed, 512)
                         for arm in TRAINING_ARMS for completed in range(1, 513)]
    evaluation_expected = [("evaluation", candidate, completed, 64)
                           for candidate in CANDIDATES for completed in range(1, 65)]
    observed_all = [(row.get("progress", {}).get("stage"),
                     row.get("progress", {}).get("arm", row.get("progress", {}).get("candidate")),
                     row.get("progress", {}).get("completed"),
                     row.get("progress", {}).get("total")) for row in rows]
    if observed_all != source_expected + training_expected + evaluation_expected:
        raise ComparisonError("source, training, or DEV progress inventory changed")
    evaluation = [row for row in rows if row.get("progress", {}).get("stage") == "evaluation"]
    expected = [(candidate, completed, 64) for candidate in CANDIDATES for completed in range(1, 65)]
    observed = [(row.get("progress", {}).get("candidate"), row.get("progress", {}).get("completed"),
                 row.get("progress", {}).get("total")) for row in evaluation]
    if observed != expected or any(_finite(row.get("unix")) < barrier_unix for row in evaluation):
        raise ComparisonError("DEV evaluation did not follow the combined endpoint freeze")


def _control_evidence(root: Path, expected: Mapping[str, Any]) -> dict[str, Any]:
    before, after = _json(root / "adapter-before.json"), _json(root / "adapter-after.json")
    if before != after or not isinstance(before, list) or len(before) != 2:
        raise ComparisonError("candidate/default manifests changed during DEV")
    for index, manifest in enumerate(before):
        _manifest_value(manifest, label=f"validation adapter {index}")
    if before[0] != expected:
        raise ComparisonError("validation candidate differs from frozen endpoint")
    control = _json(root / "default-weight-control.json")
    if (control.get("control") != "frozen_untrained_mapper" or control.get("seed") != 2026093004
            or control.get("adapter_class") != "PositionAwareAdapter"
            or control.get("dimensions") != {"source_layers": 36, "source_width": 2048,
                "target_layers": 32, "target_width": 6144, "rank": 256,
                "residual_rank": 64}
            or control.get("dtype") != "float32"
            or control.get("endpoint_parameters_copied") is not False
            or control.get("buffer_values_equal") is not True
            or control.get("buffer_storage_aliased") is not False
            or control.get("parameter_storage_aliased") is not False
            or control.get("training") is not False or control.get("all_parameters_frozen") is not True
            or control.get("position_feature_schema") != "mesh-alignment-geometry/v1"
            or control.get("position_feature_width") != 8
            or control.get("copied_buffers") != ["selected", "x_mean", "x_scale", "y_mean", "y_scale"]
            or control.get("normalization_buffers") != ["x_mean", "x_scale", "y_mean", "y_scale"]
            or control.get("parameter_initialization") != "adapter_class_default_initialization"
            or control.get("parameter_names") != ["bias", "decoder", "encoder",
                "film_scale_bias", "film_scale_weight", "film_shift_bias",
                "film_shift_weight", "residual_down", "residual_up"]
            or not isinstance(control.get("normalization_sha256"), str)
            or len(control["normalization_sha256"]) != 64):
        raise ComparisonError("default control construction changed")
    return {"measurements": binding(root / "measurements.jsonl"),
            "adapter_before": binding(root / "adapter-before.json"),
            "adapter_after": binding(root / "adapter-after.json"),
            "default_weight_control": binding(root / "default-weight-control.json")}


def _measurement_identity(rows: Sequence[Mapping[str, Any]], cases: Sequence[Mapping[str, Any]],
                          candidate: str, checkpoint_sha: str) -> None:
    if (len(rows) != 64 or [row.get("case_id") for row in rows] != [case["id"] for case in cases]
            or any(row.get("candidate") != candidate for row in rows)
            or any(row.get("checkpoint_sha256") != checkpoint_sha for row in rows)
            or any(row.get("optimizer_updates") != 0 for row in rows)
            or any(row.get("quality_certified") is not False or row.get("promotion_allowed") is not False
                   for row in rows)):
        raise ComparisonError(f"{candidate} DEV inventory or schema alias changed")


def _native_replay(left: Mapping[str, Any], right: Mapping[str, Any]) -> None:
    if (left["case_id"] != right["case_id"] or left["target_ids"] != right["target_ids"]
            or left["native_argmax"] != right["native_argmax"]
            or left["native_logits_sha256"] != right["native_logits_sha256"]
            or abs(left["native_nll"] - right["native_nll"]) > PARITY["nll_tolerance"]
            or abs(left["arms"]["native_cached"]["kl"] - right["arms"]["native_cached"]["kl"])
            > PARITY["kl_tolerance"]):
        raise ComparisonError("native DEV reference changed between candidates")


def _validation(run: Path, payload: Mapping[str, Any], captures: Mapping[str, Any],
                training: Mapping[str, Any], protocol: Mapping[str, Any]
                ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    validator = _load_old_validator()
    cases = [case for case in payload["cases"] if case["study_split"] == "validation"]
    wrong = {row["case_id"]: row for row in payload["wrong_source_evidence"]}
    _validate_progress(_jsonl(run / "resource-observations.jsonl"), float(training["barrier_unix"]))
    manifests = {"starting_checkpoint": training["arms"][TRAINING_ARMS[0]]["before_manifest"],
                 **{label: training["arms"][label]["after_manifest"] for label in TRAINING_ARMS}}
    checkpoints = {"starting_checkpoint": _bound(
                       protocol.get("starting_checkpoint"), label="starting checkpoint"),
                   **{label: training["arms"][label]["checkpoint"] for label in TRAINING_ARMS}}
    parsed, evidence = {}, {}
    for candidate in CANDIDATES:
        root = run / "recipient/evaluation" / candidate
        raw = _jsonl(root / "measurements.jsonl")
        _measurement_identity(raw, cases, candidate, checkpoints[candidate]["sha256"])
        parsed[candidate] = [validator._validate_row(row, case, "phi3", "gh200", captures, wrong)
                             for row, case in zip(raw, cases, strict=True)]
        evidence[candidate] = _control_evidence(root, manifests[candidate])
    for candidate in TRAINING_ARMS:
        for start, row in zip(parsed["starting_checkpoint"], parsed[candidate], strict=True):
            _native_replay(start, row)
    return parsed, evidence


def _recipient_result(run: Path, training: Mapping[str, Any],
                      protocol: Mapping[str, Any], captures: Mapping[str, Any]) -> dict[str, Any]:
    path, root = run / "recipient/result.json", run / "recipient/evaluation"
    value = _json(path)
    results = value.get("results")
    endpoints = {label: training["arms"][label]["checkpoint"] for label in TRAINING_ARMS}
    checkpoints = {"starting_checkpoint": _bound(
                       protocol.get("starting_checkpoint"), label="starting checkpoint"),
                   **{label: training["arms"][label]["checkpoint"] for label in TRAINING_ARMS}}
    if (value.get("models_frozen") is not True or value.get("source_files_unchanged") is not True
            or value.get("updates_per_arm") != 512 or value.get("quality_certified") is not False
            or value.get("promotion_allowed") is not False or not isinstance(results, dict)
            or set(results) != set(CANDIDATES) or value.get("training_endpoints") != endpoints):
        raise ComparisonError("recipient result envelope changed")
    source_path = run / "recipient/source-files-after.json"
    source_after = value.get("source_files_after")
    if source_after != {"rows": 576, "sha256": sha(source_path),
                        "bytes": source_path.stat().st_size}:
        raise ComparisonError("source post-training verification binding changed")
    source_rows = _json(source_path)
    if (source_rows.get("source_files_unchanged") is not True
            or source_rows.get("case_ids") != list(_json(HERE / "cases-v1.json")["case_ids"])
            or not isinstance(source_rows.get("files"), dict)
            or set(source_rows["files"]) != set(source_rows["case_ids"])):
        raise ComparisonError("source post-training inventory changed")
    for case_id in source_rows["case_ids"]:
        if (_bound(source_rows["files"][case_id], label=f"post-training source {case_id}")
                != captures[case_id]["file"]):
            raise ComparisonError("source capture changed after both training arms")
    for candidate in CANDIDATES:
        local = root / candidate / "measurements.jsonl"
        record = results[candidate]
        expected_manifest = (training["arms"][TRAINING_ARMS[0]]["before_manifest"]
                             if candidate == "starting_checkpoint"
                             else training["arms"][candidate]["after_manifest"])
        if (record.get("rows") != 64 or record.get("checkpoint") != checkpoints[candidate]
                or record.get("measurements", {}).get("bytes") != local.stat().st_size
                or record.get("measurements", {}).get("sha256") != sha(local)
                or record.get("candidate_manifest_sha256")
                != expected_manifest["manifest_sha256"]):
            raise ComparisonError(f"{candidate} recipient result binding changed")
    return binding(path)


def score(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    if set(rows) != set(CANDIDATES) or any(len(rows[name]) != 64 for name in CANDIDATES):
        raise ComparisonError("decision requires three exact 64-row candidates")
    buckets, supported = {}, True
    for bucket in BUCKETS:
        selected = [(start, unchanged, ablated) for start, unchanged, ablated in zip(
            rows["starting_checkpoint"], rows["unchanged_objective"], rows["kl_cache_ablation"], strict=True
        ) if start.get("bucket") == unchanged.get("bucket") == ablated.get("bucket") == bucket]
        if len(selected) != 32 or any(len({a["case_id"], b["case_id"], c["case_id"]}) != 1
                                      for a, b, c in selected):
            raise ComparisonError("paired decision bucket inventory changed")
        start_map = [row[0]["arms"]["mapped_correct_source"] for row in selected]
        unchanged_map = [row[1]["arms"]["mapped_correct_source"] for row in selected]
        ablated_map = [row[2]["arms"]["mapped_correct_source"] for row in selected]
        unchanged_gain_nll = fmean(row["nll_delta"] for row in unchanged_map) - fmean(row["nll_delta"] for row in ablated_map)
        unchanged_gain_kl = fmean(row["kl"] for row in unchanged_map) - fmean(row["kl"] for row in ablated_map)
        start_change_nll = fmean(row["nll_delta"] for row in start_map) - fmean(row["nll_delta"] for row in ablated_map)
        start_change_kl = fmean(row["kl"] for row in start_map) - fmean(row["kl"] for row in ablated_map)
        joint = sum(a["nll_delta"] < u["nll_delta"] and a["kl"] < u["kl"]
                    for u, a in zip(unchanged_map, ablated_map, strict=True))
        controls = {}
        for control in CONTROLS:
            values = [triple[2]["arms"][control] for triple in selected]
            controls[control] = {"mean_nll_advantage": fmean(row["nll_delta"] for row in values)
                                - fmean(row["nll_delta"] for row in ablated_map),
                                "mean_kl_advantage": fmean(row["kl"] for row in values)
                                - fmean(row["kl"] for row in ablated_map)}
        beat_all = sum(all(a["nll_delta"] < row["arms"][control]["nll_delta"]
                           and a["kl"] < row["arms"][control]["kl"] for control in CONTROLS)
                       for a, (_, _, row) in zip(ablated_map, selected, strict=True))
        criteria = {
            "mean_nll_improvement_over_unchanged_at_least_0_10": unchanged_gain_nll >= 0.1,
            "mean_kl_improvement_over_unchanged_at_least_0_10": unchanged_gain_kl >= 0.1,
            "paired_joint_improvements_over_unchanged_at_least_20": joint >= 20,
            "mapped_mean_beats_each_control": all(value["mean_nll_advantage"] > 0
                and value["mean_kl_advantage"] > 0 for value in controls.values()),
            "cases_beating_all_controls_at_least_20": beat_all >= 20,
            "no_worse_mean_than_starting_checkpoint": start_change_nll >= 0 and start_change_kl >= 0,
        }
        absolute = {"mean_nll_delta_at_most_0_02": fmean(row["nll_delta"] for row in ablated_map) <= 0.02,
                    "mean_native_kl_at_most_0_02": fmean(row["kl"] for row in ablated_map) <= 0.02}
        supported = supported and all(criteria.values())
        buckets[bucket] = {"mean_nll_improvement_over_unchanged": unchanged_gain_nll,
            "mean_kl_improvement_over_unchanged": unchanged_gain_kl,
            "paired_joint_improvements_over_unchanged": joint,
            "mean_nll_change_from_starting_checkpoint": start_change_nll,
            "mean_kl_change_from_starting_checkpoint": start_change_kl,
            "control_mean_advantages": controls, "cases_beating_all_controls": beat_all,
            "relative_criteria": criteria, "absolute_diagnostics": absolute}
    return {"buckets": buckets, "relative_criteria_passed": supported,
            "classification": "KL_CACHE_OBJECTIVE_ABLATION_SUPPORTED" if supported
            else "KL_CACHE_OBJECTIVE_ABLATION_NOT_SUPPORTED",
            "quality_certified": False, "route_qualified": False,
            "promotion_allowed": False}


def compare(run: Path) -> dict[str, Any]:
    protocol, payload, protocol_path = _inputs()
    lifecycle = _lifecycle(run, protocol_path)
    captures, source = _captures(run, payload)
    training = _training(run, payload, captures, protocol)
    rows, validation = _validation(run, payload, captures, training, protocol)
    validation["recipient_result"] = _recipient_result(run, training, protocol, captures)
    recipient = run / "recipient"
    before, after = _manifest(recipient / "parameter-before.json", label="recipient before"), _manifest(recipient / "parameter-after.json", label="recipient after")
    if before != after:
        raise ComparisonError("frozen Phi recipient changed")
    return {"schema": SCHEMA, "protocol": binding(protocol_path), "data": binding(HERE / "cases-v1.json"),
            "run": str(run.resolve()), "lifecycle": lifecycle, "source": source,
            "training": training, "validation": validation, "decision": score(rows),
            "recipient_manifest_sha256": before["manifest_sha256"],
            "quality_certified": False, "route_qualified": False,
            "promotion_allowed": False}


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
