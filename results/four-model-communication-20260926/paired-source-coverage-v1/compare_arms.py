"""Replay and compare the frozen paired-source development evaluations on CPU."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any, Mapping


ARMS = ("broad", "repetition")
VARIANTS = ("original", "counterfactual")
EXPECTED_GATES = {
    "all_frozen_integrity_and_parity_gates_required": True,
    "both_variants_exact_eos_pairs_min": 16,
    "exact_eos_gain_over_control_min": 8,
    "median_delta_R_min": 0.05,
    "median_sensitivity_R_min": 0.05,
    "original_correct_to_wrong_max": 2,
    "pair_gain_over_control_min": 8,
    "positive_delta_R_count_min": 24,
    "sensitivity_positive_R_count_min": 24,
    "source_zero_exact_eos_per_variant_max": 2,
}


class ComparisonError(ValueError):
    """A bound development input or prospective decision rule changed."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _bound(record: Any, label: str) -> Path:
    if not isinstance(record, Mapping) or set(record) != {"path", "sha256", "bytes"}:
        raise ComparisonError(f"invalid {label} binding")
    path = Path(str(record["path"])).resolve()
    if (
        not path.is_file()
        or path.stat().st_size != record["bytes"]
        or _sha256(path) != record["sha256"]
    ):
        raise ComparisonError(f"{label} differs from its frozen binding")
    return path


def _json(record: Any, label: str) -> dict[str, Any]:
    path = _bound(record, label)
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ComparisonError(f"cannot read {label}: {error}") from error
    if not isinstance(value, dict):
        raise ComparisonError(f"{label} must be a JSON object")
    return value


def _jsonl(record: Any, label: str) -> list[dict[str, Any]]:
    path = _bound(record, label)
    rows = []
    try:
        for line_number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ComparisonError(f"{label} row {line_number} is not an object")
            rows.append(value)
    except (OSError, json.JSONDecodeError) as error:
        raise ComparisonError(f"cannot read {label}: {error}") from error
    return rows


def _module_binding(module: Any, record: Any, label: str) -> None:
    if not isinstance(record, Mapping) or set(record) != {"path", "sha256", "bytes"}:
        raise ComparisonError(f"invalid {label} binding")
    source = Path(str(getattr(module, "__file__", ""))).resolve()
    if (
        not source.is_file()
        or source.stat().st_size != record["bytes"]
        or _sha256(source) != record["sha256"]
    ):
        raise ComparisonError(f"loaded {label} differs from its frozen binding")


LEGACY_BINDINGS = {
    "e7331ef6bf4b103943a2f48100b2ec4a9b2b2aea38f74526e3f9d3339a83d4be": (
        "/home/ubuntu/model-mesh-20260926/counterfactual-cuda-fp32-v1/inputs/"
        "counterfactual-logit-diagnostic/runtime_validate.py"
    ),
    "2ac24109b3ded04e7f31d5da57fe17e978e965191b4261170f84cf0e9596fff8": (
        "/home/ubuntu/model-mesh-20260926/counterfactual-cuda-fp32-v1/inputs/"
        "counterfactual-logit-diagnostic/scorer.py"
    ),
}


def _same_payload(left: Any, right: Any) -> bool:
    if not isinstance(left, Mapping) or not isinstance(right, Mapping):
        return False
    digest = left.get("sha256")
    if digest != right.get("sha256"):
        return False
    if "bytes" in left:
        return left.get("bytes") == right.get("bytes")
    return (
        set(left) == {"path", "sha256"}
        and digest in LEGACY_BINDINGS
        and left.get("path") == LEGACY_BINDINGS[digest]
    )


def _contract(value: Mapping[str, Any]) -> tuple[list[str], Mapping[str, Any]]:
    ids = value.get("frozen_native_valid_case_ids")
    gates = value.get("gates")
    if (
        value.get("schema") != "paired-source-coverage-development-decision/v1"
        or value.get("defined_before_new_capture_or_training") is not True
        or value.get("quality_certified") is not False
        or value.get("promotion_allowed") is not False
        or not isinstance(ids, list)
        or len(ids) != 30
        or any(not isinstance(case_id, str) or not case_id for case_id in ids)
        or len(set(ids)) != 30
        or not isinstance(gates, Mapping)
        or dict(gates) != EXPECTED_GATES
    ):
        raise ComparisonError("development decision contract changed")
    return [str(case_id) for case_id in ids], gates


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ComparisonError(f"{label} is not numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ComparisonError(f"{label} is nonfinite")
    return result


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _success(by_key: Mapping[Any, Any], case_id: str, arm: str, variant: str) -> bool:
    try:
        derived = by_key[("primary", case_id, arm, variant)]["_derived_generation"]
    except (KeyError, TypeError) as error:
        raise ComparisonError(
            f"missing validated {arm}/{variant} row for {case_id}"
        ) from error
    if not isinstance(derived, Mapping) or not isinstance(
        derived.get("exact_eos"), bool
    ):
        raise ComparisonError("frozen scorer did not derive exact+EOS evidence")
    return bool(derived["exact_eos"])


def _evaluation_evidence(
    runtime_validate: Any,
    arm: str,
    records: Mapping[str, Any],
    rows: list[dict[str, Any]],
    tokenization: Mapping[str, Any],
    frozen: Mapping[str, Any],
    model_artifacts_sha256: str,
) -> dict[str, Any]:
    required = {
        "protocol",
        "evaluation_plan",
        "result",
        "done",
        "exit",
        "release",
        "raw_rows",
        "score",
    }
    if set(records) != required:
        raise ComparisonError(f"{arm} evaluation evidence set changed")
    protocol = _json(records["protocol"], f"{arm} evaluation protocol")
    plan = _json(records["evaluation_plan"], f"{arm} evaluation plan")
    result = _json(records["result"], f"{arm} evaluation result")
    done = _json(records["done"], f"{arm} evaluation DONE")
    exited = _json(records["exit"], f"{arm} evaluation exit")
    release = _json(records["release"], f"{arm} evaluation release")
    checkpoint = protocol.get("inputs", {}).get("checkpoint")
    plan_bindings = plan.get("bindings")
    paired = plan.get("paired_source_evaluation")
    evaluated = result.get("evaluated_checkpoint")
    evidence = result.get("checkpoint_evidence")
    adapter = result.get("adapter_frozen")
    cleanup = result.get("final_cleanup")
    expectation = protocol.get("checkpoint_expectation")
    runtime = tokenization.get("runtime")
    expected_step = 116
    if (
        protocol.get("schema") != "paired-source-coverage-evaluation-protocol/v1"
        or protocol.get("arm") != arm
        or protocol.get("expected_rows") != 384
        or protocol.get("quality_certified") is not False
        or protocol.get("promotion_allowed") is not False
        or protocol.get("training_allowed") is not False
        or not isinstance(checkpoint, Mapping)
        or not isinstance(expectation, Mapping)
        or expectation.get("arm") != arm
        or expectation.get("step") != expected_step
        or not isinstance(runtime, Mapping)
        or expectation.get("source_identity") != runtime.get("source_identity")
        or expectation.get("target_identity") != runtime.get("target_identity")
        or not isinstance(plan_bindings, Mapping)
        or not _same_payload(
            plan_bindings.get("runtime_validate.py"), frozen["runtime_validate"]
        )
        or not _same_payload(plan_bindings.get("scorer.py"), frozen["scorer"])
        or not _same_payload(
            plan.get("runtime_views", {}).get("config"), frozen["runtime_config"]
        )
        or plan_bindings.get("checkpoint") != checkpoint
        or not _same_payload(plan_bindings.get("protocol"), records["protocol"])
        or not isinstance(paired, Mapping)
        or paired.get("arm") != arm
        or paired.get("protocol_sha256") != records["protocol"]["sha256"]
        or paired.get("expected_rows") != 384
        or result.get("schema") != "paired-source-endpoint-evaluation-result/v1"
        or result.get("physical_rows") != 384
        or result.get("runtime_validations") != 384
        or result.get("score_sha256") != records["score"]["sha256"]
        or result.get("raw_rows_sha256") != records["raw_rows"]["sha256"]
        or not isinstance(evaluated, Mapping)
        or evaluated.get("arm") != arm
        or evaluated.get("step") != expected_step
        or evaluated.get("sha256") != checkpoint.get("sha256")
        or result.get("checkpoint_arm") != arm
        or result.get("checkpoint_step") != expected_step
        or result.get("checkpoint_sha256") != checkpoint.get("sha256")
        or not isinstance(evidence, Mapping)
        or evidence.get("arm") != arm
        or evidence.get("step") != expected_step
        or evidence.get("sha256") != checkpoint.get("sha256")
        or evidence.get("bytes") != checkpoint.get("bytes")
        or evidence.get("endpoint_stage_result_sha256")
        != protocol.get("inputs", {}).get("endpoint_result", {}).get("sha256")
        or not isinstance(adapter, Mapping)
        or adapter.get("identical") is not True
        or adapter.get("before_state_manifest") != adapter.get("after_state_manifest")
        or adapter.get("after_state_manifest") != evidence.get("state_manifest")
        or not isinstance(cleanup, Mapping)
        or cleanup.get("allocated_after_cublas_clear") != 0
        or result.get("quality_certified") is not False
        or result.get("promotion_allowed") is not False
        or done.get("arm") != arm
        or done.get("protocol_sha256") != records["protocol"]["sha256"]
        or done.get("result_sha256") != records["result"]["sha256"]
        or done.get("quality_certified") is not False
        or done.get("promotion_allowed") is not False
        or exited.get("pid") != done.get("pid")
        or exited.get("returncode") != 0
        or exited.get("error") is not None
        or exited.get("driver_running") is not False
        or exited.get("protocol_sha256") != records["protocol"]["sha256"]
        or exited.get("quality_certified") is not False
        or release.get("pid") != done.get("pid")
        or release.get("protocol_sha256") != records["protocol"]["sha256"]
        or release.get("result_sha256") != records["result"]["sha256"]
        or release.get("checkpoint_sha256") != checkpoint.get("sha256")
        or release.get("gpu_lane_released") is not True
    ):
        raise ComparisonError(f"{arm} evaluation provenance or lifecycle changed")
    token_cases = tokenization.get("cases")
    if not isinstance(token_cases, list):
        raise ComparisonError("tokenization runtime evidence changed")
    indexed = {
        row.get("case_id"): row
        for row in token_cases
        if isinstance(row, dict) and isinstance(row.get("case_id"), str)
    }
    expected_runtime = {
        "model_identity": str(runtime.get("target_identity")),
        "source_identity": str(runtime.get("source_identity")),
        "process_artifact_id": f"cuda-counterfactual-recipient-{done['pid']}",
        "process_artifact_sha256": str(plan.get("plan_sha256")),
        "checkpoint_sha256": str(checkpoint.get("sha256")),
        "runtime_measure_sha256": str(
            plan_bindings.get("runtime_measure.py", {}).get("sha256")
        ),
        "model_artifacts_sha256": model_artifacts_sha256,
    }
    source_manifest = (
        protocol.get("inputs", {}).get("source_manifest", {}).get("sha256")
    )
    capture_plan = paired.get("capture_plan_sha256")
    for row in rows:
        case_id = row.get("case_id")
        if (
            case_id not in indexed
            or row.get("source_capture_manifest_sha256") != source_manifest
            or row.get("capture_plan_sha256") != capture_plan
            or row.get("plan_sha256") != plan.get("plan_sha256")
        ):
            raise ComparisonError(f"{arm} row provenance crosslink changed")
        runtime_validate.validate_runtime_row(
            row, indexed[case_id], expected_runtime=expected_runtime
        )
    return {
        "checkpoint": dict(checkpoint),
        "protocol_sha256": records["protocol"]["sha256"],
        "evaluation_plan_sha256": records["evaluation_plan"]["sha256"],
        "result_sha256": records["result"]["sha256"],
        "runtime_validations": len(rows),
    }


def _decision(
    contract: Mapping[str, Any],
    case_ids: list[str],
    validated: Mapping[str, Mapping[Any, Any]],
    reports: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    fixed_ids = list(contract["frozen_native_valid_case_ids"])
    gates = contract["gates"]
    if not set(fixed_ids).issubset(case_ids):
        raise ComparisonError("fixed native-valid IDs are absent from DEV inventory")
    report_cases: dict[str, dict[str, Any]] = {}
    integrity = True
    for arm in ARMS:
        rows = reports[arm].get("cases")
        if not isinstance(rows, list) or len(rows) != len(case_ids):
            raise ComparisonError(f"{arm} scorer case inventory changed")
        indexed: dict[str, dict[str, Any]] = {}
        for row in rows:
            case_id = row.get("case_id") if isinstance(row, dict) else None
            if not isinstance(case_id, str):
                raise ComparisonError(f"{arm} scorer case identity changed")
            indexed[case_id] = row
        if set(indexed) != set(case_ids) or len(indexed) != len(case_ids):
            raise ComparisonError(f"{arm} scorer case IDs changed")
        report_cases[arm] = indexed
        integrity = integrity and all(
            row.get("native_full_parity", {}).get("valid") is True for row in rows
        )
        integrity = integrity and all(
            indexed[case_id].get("native_valid") is True
            and indexed[case_id].get("R") is not None
            for case_id in fixed_ids
        )
    pair_counts = {
        arm: sum(
            all(
                _success(validated[arm], case_id, "mapped", variant)
                for variant in VARIANTS
            )
            for case_id in case_ids
        )
        for arm in ARMS
    }
    answer_counts = {
        arm: sum(
            _success(validated[arm], case_id, "mapped", variant)
            for case_id in case_ids
            for variant in VARIANTS
        )
        for arm in ARMS
    }
    original_regressions = sum(
        _success(validated["repetition"], case_id, "mapped", "original")
        and not _success(validated["broad"], case_id, "mapped", "original")
        for case_id in case_ids
    )
    source_zero = {
        variant: sum(
            _success(validated["broad"], case_id, "source_zero", variant)
            for case_id in case_ids
        )
        for variant in VARIANTS
    }
    broad_r = [
        _finite(report_cases["broad"][case_id]["R"], f"broad R/{case_id}")
        for case_id in fixed_ids
    ]
    repetition_r = [
        _finite(report_cases["repetition"][case_id]["R"], f"repetition R/{case_id}")
        for case_id in fixed_ids
    ]
    delta_r = [right - left for left, right in zip(repetition_r, broad_r, strict=True)]
    criteria = {
        "all_frozen_integrity_and_parity_gates": integrity,
        "broad_both_variants_exact_eos_pairs": (
            pair_counts["broad"] >= gates["both_variants_exact_eos_pairs_min"]
        ),
        "pair_gain_over_repetition": (
            pair_counts["broad"] - pair_counts["repetition"]
            >= gates["pair_gain_over_control_min"]
        ),
        "exact_eos_gain_over_repetition": (
            answer_counts["broad"] - answer_counts["repetition"]
            >= gates["exact_eos_gain_over_control_min"]
        ),
        "original_correct_to_wrong": (
            original_regressions <= gates["original_correct_to_wrong_max"]
        ),
        "source_zero_exact_eos_per_variant": all(
            value <= gates["source_zero_exact_eos_per_variant_max"]
            for value in source_zero.values()
        ),
        "broad_positive_R_count": (
            sum(value > 0 for value in broad_r)
            >= gates["sensitivity_positive_R_count_min"]
        ),
        "median_broad_R": statistics.median(broad_r)
        >= gates["median_sensitivity_R_min"],
        "positive_delta_R_count": (
            sum(value > 0 for value in delta_r) >= gates["positive_delta_R_count_min"]
        ),
        "median_delta_R": statistics.median(delta_r) >= gates["median_delta_R_min"],
    }
    return {
        "criteria": criteria,
        "pair_exact_eos": {
            **pair_counts,
            "gain": pair_counts["broad"] - pair_counts["repetition"],
        },
        "answer_exact_eos": {
            **answer_counts,
            "gain": answer_counts["broad"] - answer_counts["repetition"],
        },
        "original_correct_to_wrong": original_regressions,
        "broad_source_zero_exact_eos": source_zero,
        "fixed_native_valid_case_ids": fixed_ids,
        "broad_R": {
            "positive_count": sum(value > 0 for value in broad_r),
            "median": statistics.median(broad_r),
        },
        "delta_R": {
            "positive_count": sum(value > 0 for value in delta_r),
            "median": statistics.median(delta_r),
        },
    }


def _train_fit(
    records: Any,
    expected_arm: str,
    evaluation_protocol: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(records, Mapping) or set(records) != {
        "stage_result",
        "stage_done",
        "stage_exit",
        "stage_release",
        "training_protocol",
        "capture_manifest",
        "training_rows",
        "margin_rows",
        "prepared",
    }:
        raise ComparisonError(f"{expected_arm} TRAIN evidence set changed")
    endpoint_inputs = evaluation_protocol.get("inputs")
    expectation = evaluation_protocol.get("checkpoint_expectation")
    if not isinstance(endpoint_inputs, Mapping) or not isinstance(expectation, Mapping):
        raise ComparisonError(f"{expected_arm} evaluation endpoint lineage changed")
    stage_binding = records["stage_result"]
    endpoint_result = endpoint_inputs.get("endpoint_result")
    if (
        not isinstance(stage_binding, Mapping)
        or not isinstance(endpoint_result, Mapping)
        or stage_binding.get("sha256") != endpoint_result.get("sha256")
        or stage_binding.get("bytes") != endpoint_result.get("bytes")
    ):
        raise ComparisonError(
            f"{expected_arm} TRAIN result is not the evaluated endpoint result"
        )
    value = _json(stage_binding, f"{expected_arm} TRAIN stage result")
    done = _json(records["stage_done"], f"{expected_arm} TRAIN DONE")
    exited = _json(records["stage_exit"], f"{expected_arm} TRAIN exit")
    release = _json(records["stage_release"], f"{expected_arm} TRAIN release")
    training_protocol = _json(
        records["training_protocol"], f"{expected_arm} training protocol"
    )
    capture_manifest = _json(
        records["capture_manifest"], f"{expected_arm} capture manifest"
    )
    training = _jsonl(records["training_rows"], f"{expected_arm} TRAIN updates")
    margin_rows = _jsonl(records["margin_rows"], f"{expected_arm} TRAIN margins")
    prepared = _json(records["prepared"], f"{expected_arm} prepared pairs")
    root = Path(str(stage_binding["path"])).resolve().parent
    if (
        Path(str(records["training_rows"]["path"])).resolve() != root / "training.jsonl"
        or Path(str(records["margin_rows"]["path"])).resolve()
        != root / "train-margins.jsonl"
        or Path(str(records["stage_done"]["path"])).resolve() != root / "DONE.json"
        or Path(str(records["stage_exit"]["path"])).resolve()
        != root.with_suffix(".exit.json")
        or Path(str(records["stage_release"]["path"])).resolve()
        != root.with_name(root.name + "-release.json")
        or Path(str(stage_binding["path"])).name != "result.json"
    ):
        raise ComparisonError(f"{expected_arm} TRAIN evidence paths changed")
    lifecycle_names = {
        "stage_result": "endpoint_result",
        "stage_done": "endpoint_done",
        "stage_exit": "endpoint_exit",
        "stage_release": "endpoint_release",
        "training_protocol": "training_protocol",
    }
    if any(
        not _same_payload(records[local], endpoint_inputs.get(remote))
        for local, remote in lifecycle_names.items()
    ):
        raise ComparisonError(f"{expected_arm} TRAIN lifecycle is not evaluation-bound")
    checkpoint = value.get("checkpoint")
    adapter = value.get("adapter")
    evaluated_checkpoint = endpoint_inputs.get("checkpoint")
    training_inputs = training_protocol.get("inputs")
    training_parent = (
        training_inputs.get("parent_checkpoint")
        if isinstance(training_inputs, Mapping)
        else None
    )
    training_capture = (
        training_inputs.get("capture_manifest")
        if isinstance(training_inputs, Mapping)
        else None
    )
    cleanup = value.get("final_cleanup")
    if (
        training_protocol.get("schema") != "paired-source-coverage-training-protocol/v1"
        or training_protocol.get("arm") != expected_arm
        or training_protocol.get("updates") != 116
        or training_protocol.get("quality_certified") is not False
        or training_protocol.get("promotion_allowed") is not False
        or not isinstance(training_inputs, Mapping)
        or not isinstance(training_parent, Mapping)
        or training_parent.get("sha256") != expectation.get("parent_checkpoint_sha256")
        or not isinstance(training_capture, Mapping)
        or not _same_payload(records["capture_manifest"], training_capture)
        or done.get("pid") != exited.get("pid")
        or done.get("pid") != release.get("pid")
        or done.get("protocol_sha256") != records["training_protocol"]["sha256"]
        or done.get("result_sha256") != records["stage_result"]["sha256"]
        or done.get("quality_certified") is not False
        or done.get("promotion_allowed") is not False
        or exited.get("protocol_sha256") != done.get("protocol_sha256")
        or exited.get("returncode") != 0
        or exited.get("driver_running") is not False
        or exited.get("error") is not None
        or release.get("gpu_lane_released") is not True
        or release.get("pid") != done.get("pid")
        or release.get("protocol_sha256") != done.get("protocol_sha256")
        or release.get("result_sha256") != done.get("result_sha256")
        or not isinstance(checkpoint, Mapping)
        or checkpoint.get("step") != 116
        or not isinstance(evaluated_checkpoint, Mapping)
        or any(
            checkpoint.get(key) != evaluated_checkpoint.get(key)
            for key in ("path", "sha256", "bytes")
        )
        or value.get("source_identity") != expectation.get("source_identity")
        or value.get("target_identity") != expectation.get("target_identity")
        or checkpoint.get("source_identity") != expectation.get("source_identity")
        or checkpoint.get("target_identity") != expectation.get("target_identity")
        or value.get("parent_checkpoint_sha256")
        != expectation.get("parent_checkpoint_sha256")
        or value.get("parent_checkpoint") != training_parent
        or value.get("training_protocol_sha256")
        != expectation.get("training_protocol_sha256")
        or value.get("plan_sha256") != expectation.get("training_plan_sha256")
        or value.get("prepared_sha256") != expectation.get("prepared_sha256")
        or value.get("capture_manifest_sha256")
        != expectation.get("capture_manifest_sha256")
        or value.get("training_protocol_sha256")
        != records["training_protocol"]["sha256"]
        or not isinstance(adapter, Mapping)
        or adapter.get("state_manifest") != checkpoint.get("state_manifest")
        or release.get("checkpoint_sha256") != checkpoint.get("sha256")
        or release.get("quality_certified") is not False
        or not isinstance(cleanup, Mapping)
        or cleanup.get("allocated_after_cublas_clear") != 0
        or value.get("quality_certified") is not False
        or value.get("promotion_allowed") is not False
    ):
        raise ComparisonError(f"{expected_arm} TRAIN lifecycle or cleanup changed")
    body = {key: item for key, item in prepared.items() if key != "prepared_sha256"}
    capture_body = {
        key: item for key, item in capture_manifest.items() if key != "manifest_sha256"
    }
    pairs = prepared.get("pairs")
    selection = prepared.get("selection")
    schedules = prepared.get("schedules")
    fit_contract = contract.get("train_fit_diagnostic")
    if (
        prepared.get("schema") != "paired-source-coverage-prepared/v1"
        or prepared.get("prepared_sha256") != _canonical_sha256(body)
        or not isinstance(pairs, list)
        or len(pairs) != 29
        or not isinstance(selection, Mapping)
        or not isinstance(schedules, Mapping)
        or not isinstance(fit_contract, Mapping)
        or value.get("prepared_sha256") != prepared.get("prepared_sha256")
        or capture_manifest.get("schema")
        != "paired-source-coverage-capture-manifest/v1"
        or capture_manifest.get("manifest_sha256") != _canonical_sha256(capture_body)
        or capture_manifest.get("prepared_sha256") != prepared.get("prepared_sha256")
        or capture_manifest.get("case_count") != 29
        or capture_manifest.get("capture_count") != 58
        or capture_manifest.get("quality_certified") is not False
        or capture_manifest.get("promotion_allowed") is not False
        or value.get("capture_manifest_sha256")
        != capture_manifest.get("manifest_sha256")
        or expectation.get("capture_manifest_sha256")
        != capture_manifest.get("manifest_sha256")
    ):
        raise ComparisonError(f"{expected_arm} prepared TRAIN inventory changed")
    pair_ids = [pair.get("case_id") for pair in pairs if isinstance(pair, Mapping)]
    old_ids = selection.get("repetition_case_ids")
    schedule = schedules.get(expected_arm)
    if (
        len(pair_ids) != 29
        or len(set(pair_ids)) != 29
        or not isinstance(old_ids, list)
        or len(old_ids) != 16
        or old_ids != fit_contract.get("original_subset_case_ids")
        or not isinstance(schedule, list)
        or len(schedule) != 116
        or any(case_id not in pair_ids for case_id in schedule)
    ):
        raise ComparisonError(f"{expected_arm} prepared identities or schedule changed")
    expected_margins = [
        (case_id, variant) for case_id in pair_ids for variant in VARIANTS
    ]
    margins = value.get("train_margins")
    if (
        value.get("schema") != "paired-source-coverage-training-stage-result/v1"
        or value.get("arm") != expected_arm
        or value.get("updates") != 116
        or value.get("training_rows") != 116
        or value.get("case_count") != 29
        or not isinstance(margins, Mapping)
        or margins.get("directions") != 58
        or len(training) != 116
        or [row.get("step") for row in training] != list(range(1, 117))
        or [row.get("case_id") for row in training] != schedule
        or any(
            row.get("arm") != expected_arm
            or row.get("optimizer_updates") != 1
            or _finite(row.get("grad_norm"), "TRAIN grad norm") <= 0
            for row in training
        )
        or len(margin_rows) != 58
        or [(row.get("case_id"), row.get("variant")) for row in margin_rows]
        != expected_margins
    ):
        raise ComparisonError("TRAIN margin result changed")
    old = set(old_ids)
    trained = set(schedule)
    for row in margin_rows:
        margin = _finite(row.get("margin"), "TRAIN margin")
        case_id = row.get("case_id")
        if (
            row.get("positive") is not (margin > 0)
            or row.get("fully_satisfied") is not (margin >= 1)
            or row.get("original_subset") is not (case_id in old)
            or row.get("trained_in_arm") is not (case_id in trained)
        ):
            raise ComparisonError("TRAIN margin row annotations changed")
    partitions = {
        "all": margin_rows,
        "original": [row for row in margin_rows if row["original_subset"]],
        "new": [row for row in margin_rows if not row["original_subset"]],
    }
    stats = {}
    for name, rows in partitions.items():
        stats[name] = {
            "directions": len(rows),
            "positive_gt_zero": sum(row["positive"] for row in rows),
            "satisfied_gte_one": sum(row["fully_satisfied"] for row in rows),
        }
    expected_summary = {
        "directions": stats["all"]["directions"],
        "positive_margins": stats["all"]["positive_gt_zero"],
        "fully_satisfied_margins": stats["all"]["satisfied_gte_one"],
        "original_subset_directions": stats["original"]["directions"],
        "original_subset_positive_margins": stats["original"]["positive_gt_zero"],
        "original_subset_fully_satisfied_margins": stats["original"][
            "satisfied_gte_one"
        ],
        "new_subset_directions": stats["new"]["directions"],
        "new_subset_positive_margins": stats["new"]["positive_gt_zero"],
        "new_subset_fully_satisfied_margins": stats["new"]["satisfied_gte_one"],
        "untrained_case_count": 0 if expected_arm == "broad" else 13,
    }
    if dict(margins) != expected_summary:
        raise ComparisonError("TRAIN margin sufficient statistics changed")
    return {
        "arm": expected_arm,
        **stats,
        "inputs": {name: dict(record) for name, record in records.items()},
    }


def compare_arms(
    scorer: Any,
    runtime_validate: Any,
    *,
    frozen: Mapping[str, Any],
    evaluations: Mapping[str, Mapping[str, Any]],
    train_fit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    expected_frozen = {
        "decision_contract",
        "plan",
        "protocol",
        "selection",
        "tokenization",
        "scorer",
        "runtime_validate",
        "runtime_config",
        "reference_score",
    }
    if set(frozen) != expected_frozen or set(evaluations) != set(ARMS):
        raise ComparisonError("comparison input set changed")
    contract = _json(frozen["decision_contract"], "decision contract")
    fixed_ids, _ = _contract(contract)
    if contract.get("formal_arms") != {
        "control": "repetition",
        "treatment": "broad",
    } or contract.get("study_plan", {}).get("sha256") != frozen["plan"].get("sha256"):
        raise ComparisonError("coverage decision contract lineage changed")
    reference = _json(frozen["reference_score"], "pre-study reference score")
    reference_cases = reference.get("cases")
    if (
        not isinstance(reference_cases, list)
        or [
            row.get("case_id")
            for row in reference_cases
            if isinstance(row, Mapping) and row.get("native_valid") is True
        ]
        != fixed_ids
        or reference.get("quality_certified") is not False
        or reference.get("promotion_allowed") is not False
    ):
        raise ComparisonError(
            "pre-study reference score or fixed native-valid IDs changed"
        )
    _bound(frozen["plan"], "coverage PLAN")
    _module_binding(scorer, frozen["scorer"], "frozen scorer")
    _module_binding(runtime_validate, frozen["runtime_validate"], "runtime validator")
    runtime_config = _json(frozen["runtime_config"], "frozen runtime config")
    model_sha = (
        runtime_config.get("models", {})
        .get("phi3", {})
        .get("artifact_manifest", {})
        .get("manifest_sha256")
    )
    if not isinstance(model_sha, str) or len(model_sha) != 64:
        raise ComparisonError("frozen recipient model artifact identity changed")
    protocol = _json(frozen["protocol"], "scoring protocol")
    selection = _json(frozen["selection"], "DEV selection")
    tokenization = _json(frozen["tokenization"], "DEV tokenization")
    cases = selection.get("cases")
    if not isinstance(cases, list) or len(cases) != 32:
        raise ComparisonError("DEV selection must contain the frozen 32 cases")
    case_ids: list[str] = []
    for case in cases:
        case_id = case.get("id") if isinstance(case, Mapping) else None
        if not isinstance(case_id, str):
            raise ComparisonError("DEV case identity changed")
        case_ids.append(case_id)
    if (
        len(case_ids) != 32
        or len(set(case_ids)) != 32
        or not set(fixed_ids).issubset(case_ids)
    ):
        raise ComparisonError("DEV or fixed native-valid case inventory changed")
    validated, reports, execution = {}, {}, {}
    input_bindings = {name: dict(record) for name, record in frozen.items()}
    for arm in ARMS:
        records = evaluations[arm]
        rows = _jsonl(records["raw_rows"], f"{arm} raw rows")
        if len(rows) != 384:
            raise ComparisonError(f"{arm} must contain exactly 384 raw rows")
        execution[arm] = _evaluation_evidence(
            runtime_validate, arm, records, rows, tokenization, frozen, model_sha
        )
        validated[arm] = scorer.validate_rows(protocol, selection, tokenization, rows)
        replay = scorer.score_rows(protocol, selection, tokenization, rows)
        report = _json(records["score"], f"{arm} score")
        if (
            report != replay
            or report.get("quality_certified") is not False
            or report.get("promotion_allowed") is not False
        ):
            raise ComparisonError(f"{arm} score differs from frozen scorer replay")
        reports[arm] = report
        input_bindings[arm] = {name: dict(record) for name, record in records.items()}
    decision = _decision(contract, case_ids, validated, reports)
    if train_fit is None or set(train_fit) != set(ARMS):
        raise ComparisonError("both TRAIN fit evidence sets are required")
    fit = {}
    for arm in ARMS:
        evaluation_protocol = _json(evaluations[arm]["protocol"], f"{arm} protocol")
        fit[arm] = _train_fit(train_fit[arm], arm, evaluation_protocol, contract)
    diagnostic = contract["train_fit_diagnostic"]
    decision["criteria"].update(
        {
            "repetition_original_positive_28_of_32": (
                fit["repetition"]["original"]["positive_gt_zero"]
                >= diagnostic["repetition_trained_subset_positive_margin_count_min"]
            ),
            "broad_original_positive_28_of_32": (
                fit["broad"]["original"]["positive_gt_zero"]
                >= diagnostic["broad_original_subset_positive_margin_count_min"]
            ),
            "broad_new_positive_23_of_26": (
                fit["broad"]["new"]["positive_gt_zero"]
                >= diagnostic["broad_new_subset_positive_margin_count_min"]
            ),
            "broad_all_positive_51_of_58": (
                fit["broad"]["all"]["positive_gt_zero"]
                >= diagnostic["broad_full_positive_margin_count_min"]
            ),
        }
    )
    decision["failed_criteria"] = [
        name for name, passed in decision["criteria"].items() if not passed
    ]
    decision["advance_larger_development"] = all(decision["criteria"].values())
    return {
        "schema": "paired-source-coverage-development-comparison/v1",
        **decision,
        "train_fit_diagnostic": fit,
        "evaluation_execution_evidence": execution,
        "historical_reference_score_sha256": frozen["reference_score"]["sha256"],
        "input_bindings": input_bindings,
        "repeated_development_data": True,
        "exploratory_only": True,
        "quality_certified": False,
        "promotion_allowed": False,
    }


__all__ = ["ComparisonError", "compare_arms"]
