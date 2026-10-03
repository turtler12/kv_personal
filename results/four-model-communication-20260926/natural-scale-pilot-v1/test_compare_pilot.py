from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("pilot_compare", HERE / "compare_pilot.py")
assert spec is not None and spec.loader is not None
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def _arm(nll: float, kl: float, native: float = 1.0) -> dict[str, float]:
    return {"native_nll": native, "arm_nll": nll, "nll_delta": nll - native, "kl": kl}


def _decision_rows(*, endpoint_gap: float = 0.05, endpoint_kl: float = 0.05,
                   control_nll: float = 1.4, control_kl: float = 0.4) -> tuple[list[dict], list[dict]]:
    parent, endpoint = [], []
    for bucket in compare.BUCKETS:
        for index in range(32):
            identity = {"case_id": f"{bucket}-{index}", "bucket": bucket}
            parent.append({**identity, "arms": {
                "mapped_correct_source": _arm(1.25, 0.25),
            }})
            endpoint.append({**identity, "arms": {
                "mapped_correct_source": _arm(1.0 + endpoint_gap, endpoint_kl),
                "physical_source_zero": _arm(control_nll, control_kl),
                "shuffled_source": _arm(control_nll + 0.1, control_kl + 0.1),
                "frozen_untrained_mapper": _arm(control_nll + 0.2, control_kl + 0.2),
            }})
    return parent, endpoint


def test_score_rows_passes_only_prospective_relative_criteria() -> None:
    parent, endpoint = _decision_rows()
    result = compare.score_rows(parent, endpoint)
    assert result["relative_pilot_criteria_passed"] is True
    assert result["quality_certified"] is False
    assert result["route_qualified"] is False
    assert all(record["joint_improved_cases"] == 32 for record in result["buckets"].values())


@pytest.mark.parametrize("failure", ["nll", "kl", "joint", "control_mean", "beat_all"])
def test_score_rows_rejects_each_scientific_failure(failure: str) -> None:
    parent, endpoint = _decision_rows()
    if failure == "nll":
        for row in endpoint:
            row["arms"]["mapped_correct_source"] = _arm(1.2, 0.05)
    elif failure == "kl":
        for row in endpoint:
            row["arms"]["mapped_correct_source"]["kl"] = 0.2
    elif failure == "joint":
        for row in endpoint[:13] + endpoint[32:45]:
            row["arms"]["mapped_correct_source"] = _arm(1.3, 0.3)
    elif failure == "control_mean":
        for row in endpoint:
            row["arms"]["physical_source_zero"] = _arm(1.0, 0.01)
    else:
        for row in endpoint[:13] + endpoint[32:45]:
            row["arms"]["shuffled_source"] = _arm(1.0, 0.01)
    result = compare.score_rows(parent, endpoint)
    assert result["relative_pilot_criteria_passed"] is False


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def test_terminal_lifecycle_requires_work_done_exit_and_strict_cleanup(tmp_path: Path) -> None:
    protocol = tmp_path / "protocol.json"
    protocol.write_text("{}\n")
    protocol_sha = compare.sha(protocol)
    run = tmp_path / "run-v1"
    run.mkdir()
    result = {"schema": "natural-scale-pilot-result/v1", "updates": 2048,
              "source_captures": 2112, "validation_cases_per_endpoint": 64,
              "protocol_sha256": protocol_sha, "quality_certified": False,
              "promotion_allowed": False}
    _write(run / "result.json", result)
    result_sha = compare.sha(run / "result.json")
    _write(run / "WORK-COMPLETE.json", {"unix": 1.0, "pid": 42,
           "protocol_sha256": protocol_sha, "result_sha256": result_sha,
           "quality_certified": False, "promotion_allowed": False})
    _write(run / "DONE.json", {"result_sha256": result_sha, "protocol_sha256": protocol_sha,
           "driver_pid": 42, "exit_code": 0, "lock_released": True,
           "quality_certified": False})
    _write(run.with_suffix(".exit.json"), {"pid": 42, "returncode": 0, "error": None,
           "driver_running": False, "protocol_sha256": protocol_sha, "quality_certified": False})
    cleanup = {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
    _write(run / "source/cleanup.json", cleanup)
    _write(run / "recipient/cleanup.json", cleanup)
    compare._lifecycle(run, protocol)
    cleanup["allocated_bytes"] = 1
    _write(run / "source/cleanup.json", cleanup)
    with pytest.raises(compare.ComparisonError, match="strict zero"):
        compare._lifecycle(run, protocol)


def test_absolute_diagnostic_is_separate_from_relative_decision() -> None:
    parent, endpoint = _decision_rows(endpoint_gap=0.015, endpoint_kl=0.015)
    result = compare.score_rows(parent, endpoint)
    assert result["relative_pilot_criteria_passed"] is True
    assert all(all(record["absolute_diagnostics"].values())
               for record in result["buckets"].values())
    parent, endpoint = _decision_rows(endpoint_gap=0.05, endpoint_kl=0.05)
    result = compare.score_rows(parent, endpoint)
    assert result["relative_pilot_criteria_passed"] is True
    assert all(not any(record["absolute_diagnostics"].values())
               for record in result["buckets"].values())


def test_endpoint_freeze_barrier_rejects_early_validation(tmp_path: Path) -> None:
    rows = [
        {"unix": 99.0, "progress": {"stage": stage, "completed": index + 1, "total": 64}}
        for stage in ("parent", "reference", "endpoint") for index in range(64)
    ]
    path = tmp_path / "resource-observations.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    loaded = compare._jsonl(path)
    with pytest.raises(compare.ComparisonError, match="after endpoint freeze"):
        compare._validate_progress(loaded, 100.0)


def test_progress_requires_exact_ordered_64_rows_per_candidate() -> None:
    rows = [
        {"unix": 101.0, "progress": {"stage": stage, "completed": index, "total": 64}}
        for stage in ("parent", "reference", "endpoint") for index in range(1, 65)
    ]
    compare._validate_progress(rows, 100.0)
    rows[64]["progress"] = {"stage": "parent", "completed": 1, "total": 64}
    with pytest.raises(compare.ComparisonError, match="after endpoint freeze"):
        compare._validate_progress(rows, 100.0)


def _manifest() -> dict[str, Any]:
    value = {"tensor_count": 1, "finite": True,
             "tensors": [{"name": "weight", "finite": True}]}
    value["manifest_sha256"] = compare.canonical(value)
    return value


def _control_root(tmp_path: Path) -> Path:
    root = tmp_path / "endpoint"
    manifests = [_manifest(), _manifest()]
    _write(root / "adapter-before.json", manifests)
    _write(root / "adapter-after.json", manifests)
    _write(root / "default-weight-control.json", {
        "control": "frozen_untrained_mapper",
        "adapter_class": "PositionAwareAdapter",
        "dimensions": {"source_layers": 36, "source_width": 2048, "target_layers": 32,
                       "target_width": 6144, "rank": 256, "residual_rank": 64},
        "seed": 2026093004,
        "dtype": "float32",
        "copied_buffers": ["selected", "x_mean", "x_scale", "y_mean", "y_scale"],
        "normalization_buffers": ["x_mean", "x_scale", "y_mean", "y_scale"],
        "normalization_sha256": "a" * 64,
        "buffer_values_equal": True,
        "buffer_storage_aliased": False,
        "parameter_storage_aliased": False,
        "endpoint_parameters_copied": False,
        "parameter_initialization": "adapter_class_default_initialization",
        "parameter_names": ["bias", "decoder", "encoder", "film_scale_bias",
                            "film_scale_weight", "film_shift_bias", "film_shift_weight",
                            "residual_down", "residual_up"],
        "position_feature_schema": "mesh-alignment-geometry/v1",
        "position_feature_width": 8,
        "training": False,
        "all_parameters_frozen": True,
    })
    return root


@pytest.mark.parametrize(
    ("field", "bad"),
    [("seed", 1), ("parameter_initialization", "copied"),
     ("endpoint_parameters_copied", True), ("buffer_storage_aliased", True),
     ("parameter_storage_aliased", True), ("all_parameters_frozen", False),
     ("copied_buffers", []), ("position_feature_schema", "wrong")],
)
def test_default_weight_control_is_fully_bound(tmp_path: Path, field: str, bad: Any) -> None:
    root = _control_root(tmp_path)
    compare._validate_control_evidence(root)
    value = json.loads((root / "default-weight-control.json").read_text())
    value[field] = bad
    _write(root / "default-weight-control.json", value)
    with pytest.raises(compare.ComparisonError, match="control construction"):
        compare._validate_control_evidence(root)


def test_default_weight_control_requires_two_finite_canonical_manifests(tmp_path: Path) -> None:
    root = _control_root(tmp_path)
    manifests = json.loads((root / "adapter-before.json").read_text())
    manifests[1]["finite"] = False
    _write(root / "adapter-before.json", manifests)
    _write(root / "adapter-after.json", manifests)
    with pytest.raises(compare.ComparisonError, match="manifest"):
        compare._validate_control_evidence(root)


def test_validation_candidate_manifest_must_match_frozen_checkpoint(tmp_path: Path) -> None:
    root = _control_root(tmp_path)
    candidate = json.loads((root / "adapter-before.json").read_text())[0]
    compare._validate_control_evidence(root, expected_candidate_manifest=candidate)
    changed = dict(candidate)
    changed["manifest_sha256"] = "b" * 64
    with pytest.raises(compare.ComparisonError, match="frozen checkpoint"):
        compare._validate_control_evidence(root, expected_candidate_manifest=changed)


@pytest.mark.parametrize("mutation", ["loss", "clip_applied", "clip_scale", "cache_count"])
def test_training_objective_and_clipping_replay(mutation: str) -> None:
    row = {"ce": 1.0, "kl_native_to_mapped": 0.2, "normalized_prefix_cache_mse": 0.5,
           "loss": 1.21, "pre_clip_grad_norm": 2.0, "clip_norm": 1.0,
           "clip_applied": True, "clip_scale": 0.5, "input_cache_gradient_tensors": 64}
    compare._validate_update_math(row)
    if mutation == "loss":
        row["loss"] = 1.3
    elif mutation == "clip_applied":
        row["clip_applied"] = False
    elif mutation == "clip_scale":
        row["clip_scale"] = 1.0
    else:
        row["input_cache_gradient_tensors"] = 63
    with pytest.raises(compare.ComparisonError, match="objective or clipping"):
        compare._validate_update_math(row)


@pytest.mark.parametrize(
    ("field", "bad"),
    [("unique_cases", 2047), ("quality_certified", True),
     ("promotion_allowed", True), ("endpoint_manifest_sha256", "b" * 64)],
)
def test_training_summary_binds_unique_inventory_lifecycle_and_endpoint(
    field: str, bad: Any,
) -> None:
    totals = {name: 2048 for name in (
        "teacher_forward_calls", "mapped_forward_calls", "source_mappings", "optimizer_updates"
    )}
    summary = {**totals, "updates": 2048, "epochs": 1, "blocks": 16,
               "cases_per_block": 128, "unique_cases": 2048,
               "quality_certified": False, "promotion_allowed": False,
               "endpoint_manifest_sha256": "a" * 64}
    after = {"manifest_sha256": "a" * 64}
    compare._validate_training_summary(summary, totals, after)
    summary[field] = bad
    with pytest.raises(compare.ComparisonError, match="summary|manifest"):
        compare._validate_training_summary(summary, totals, after)


@pytest.mark.parametrize("label", ["parent checkpoint", "reference checkpoint", "first block reference"])
def test_frozen_protocol_artifact_bindings_reject_hash_or_size_drift(label: str) -> None:
    expected = {"bytes": 10, "sha256": "a" * 64}
    record = {"path": f"/remote/{label}", **expected}
    compare._frozen_binding(record, expected, label=label)
    record["bytes"] = 11
    with pytest.raises(compare.ComparisonError, match="frozen artifact"):
        compare._frozen_binding(record, expected, label=label)


def test_measurement_identity_binds_candidate_checkpoint() -> None:
    cases = [{"id": f"case-{index}"} for index in range(64)]
    rows = [{"case_id": case["id"], "endpoint": "parent", "checkpoint_sha256": "a" * 64}
            for case in cases]
    compare._validate_measurement_identity(rows, cases, "parent", "a" * 64)
    rows[-1]["checkpoint_sha256"] = "b" * 64
    with pytest.raises(compare.ComparisonError, match="inventory"):
        compare._validate_measurement_identity(rows, cases, "parent", "a" * 64)


def test_native_replay_requires_exact_logits_hash_and_declared_tolerances() -> None:
    parent = {"case_id": "case", "target_ids": [1], "native_argmax": [[1]],
              "native_logits_sha256": "a" * 64, "native_nll": 1.0,
              "arms": {"native_cached": {"kl": 0.0}}}
    endpoint = {"case_id": "case", "target_ids": [1], "native_argmax": [[1]],
                "native_logits_sha256": "a" * 64, "native_nll": 1.0001,
                "arms": {"native_cached": {"kl": 0.00001}}}
    compare._validate_native_replay(parent, endpoint)
    endpoint["native_logits_sha256"] = "b" * 64
    with pytest.raises(compare.ComparisonError, match="native Phi"):
        compare._validate_native_replay(parent, endpoint)


def test_three_way_decision_requires_both_baselines() -> None:
    parent, endpoint = _decision_rows()
    reference, _ = _decision_rows()
    passed = compare.score_three({"parent": parent, "reference": reference, "endpoint": endpoint})
    assert passed["classification"] == "2048_UNIQUE_SCHEDULE_SUPPORTED"
    assert passed["quality_certified"] is False
    for row in parent:
        row["arms"]["mapped_correct_source"] = _arm(1.06, 0.06)
    failed = compare.score_three({"parent": parent, "reference": reference, "endpoint": endpoint})
    assert failed["scale_schedule_supported"] is False
    assert failed["classification"] == "IMPROVES_OVER_512_ONLY"


def test_improves_over_512_only_requires_full_reference_criteria() -> None:
    parent, endpoint = _decision_rows()
    reference, _ = _decision_rows()
    for row in parent:
        row["arms"]["mapped_correct_source"] = _arm(1.06, 0.06)
    for row in reference:
        row["arms"]["mapped_correct_source"] = _arm(1.14, 0.14)
    result = compare.score_three(
        {"parent": parent, "reference": reference, "endpoint": endpoint}
    )
    assert result["versus_reference"]["relative_pilot_criteria_passed"] is False
    assert result["classification"] == "2048_UNIQUE_SCHEDULE_NOT_SUPPORTED"


def test_frozen_scale_protocol_and_data_validate() -> None:
    protocol, payload, protocol_path = compare._inputs()
    assert protocol["schema"] == "natural-scale-pilot-protocol/v1"
    assert len(payload["training_ids"]) == 2048
    assert len(payload["validation_ids"]) == 64
    assert compare.binding(protocol_path)["sha256"] == compare.PROTOCOL["sha256"]


def test_three_way_joint_gate_requires_same_twenty_cases_for_both_baselines() -> None:
    parent, endpoint = _decision_rows()
    reference, _ = _decision_rows()
    for offset in (0, 32):
        for index in range(32):
            parent[offset + index]["arms"]["mapped_correct_source"] = _arm(
                1.35 if index < 20 else 1.04, 0.35 if index < 20 else 0.04
            )
            reference[offset + index]["arms"]["mapped_correct_source"] = _arm(
                1.35 if index >= 12 else 1.04, 0.35 if index >= 12 else 0.04
            )
    result = compare.score_three(
        {"parent": parent, "reference": reference, "endpoint": endpoint}
    )
    assert all(value["joint_improved_cases"] == 8
               for value in result["four_way_joint_improvement"].values())
    assert result["scale_schedule_supported"] is False
    assert result["classification"] == "2048_UNIQUE_SCHEDULE_NOT_SUPPORTED"
