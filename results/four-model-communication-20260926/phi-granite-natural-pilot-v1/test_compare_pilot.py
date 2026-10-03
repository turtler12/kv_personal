from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import torch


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
        for index in range(16):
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
    assert all(record["joint_improved_cases"] == 16 for record in result["buckets"].values())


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
        for row in endpoint[:7] + endpoint[16:23]:
            row["arms"]["mapped_correct_source"] = _arm(1.3, 0.3)
    elif failure == "control_mean":
        for row in endpoint:
            row["arms"]["physical_source_zero"] = _arm(1.0, 0.01)
    else:
        for row in endpoint[:7] + endpoint[16:23]:
            row["arms"]["shuffled_source"] = _arm(1.0, 0.01)
    result = compare.score_rows(parent, endpoint)
    assert result["relative_pilot_criteria_passed"] is False


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def test_generated_protocol_and_data_satisfy_comparator_inputs() -> None:
    protocol, payload, protocol_path = compare._inputs()
    assert protocol["initialization"]["cases"] == 16
    assert "initialization_cases" not in protocol
    assert len(payload["cases"]) == 160
    assert protocol_path == HERE / "protocol-h100-v1.json"


def test_checkpoint_replay_binds_fresh_lineage_and_candidate_manifest(tmp_path: Path) -> None:
    path = tmp_path / "step-00000.pt"
    initialization_sha256 = "d" * 64
    protocol = {"data": {"sha256": "e" * 64}}
    state = {"weight": torch.tensor([[1.0, 2.0]], dtype=torch.float32)}
    saved = {"schema": "phi-granite-natural-adapter/v1", "step": 0,
        "pilot_update": 0, "dimensions": compare.DIMENSIONS, "state_dict": state,
        "position_feature_schema": "mesh-alignment-geometry/v1",
        "position_feature_width": 8,
        "lineage": {"source_identity": compare.MODEL_IDENTITIES["phi3"],
            "target_identity": compare.MODEL_IDENTITIES["granite"],
            "training_data_sha256": protocol["data"]["sha256"],
            "initialization_proof_sha256": initialization_sha256,
            "seed": 2026100103, "ridge": 0.01, "maximum_tokens": 16_384},
        "target_supervision": "online", "quality_certified": False,
        "promotion_allowed": False}
    torch.save(saved, path)
    record = compare.binding(path)
    manifest = compare._state_manifest(state, torch)
    compare._validate_checkpoint(path, record, 0, protocol, initialization_sha256, manifest)
    saved["lineage"]["target_identity"] = compare.MODEL_IDENTITIES["phi3"]
    torch.save(saved, path)
    record = compare.binding(path)
    with pytest.raises(compare.ComparisonError, match="lineage or manifest"):
        compare._validate_checkpoint(path, record, 0, protocol, initialization_sha256, manifest)


def test_terminal_lifecycle_requires_work_done_exit_and_strict_cleanup(tmp_path: Path) -> None:
    protocol = tmp_path / "protocol.json"
    protocol.write_text("{}\n")
    protocol_sha = compare.sha(protocol)
    run = tmp_path / "run-v1"
    run.mkdir()
    result = {"schema": "phi-granite-natural-pilot-result/v1", "updates": 128,
              "source_captures": 160, "initialization_cases": 16,
              "scratch_updates": 1, "validation_cases_per_endpoint": 32,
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
    _write(run / "initialization_scratch/cleanup.json", cleanup)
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


def _progress_rows(*, validation_unix: float = 6.0) -> list[dict[str, Any]]:
    return [
        *({"unix": 1.0, "progress": {"stage": "source_capture", "completed": i, "total": 160}}
          for i in range(1, 161)),
        *({"unix": 2.0, "progress": {"stage": "initialization_teacher", "completed": i,
                                     "total": 16}} for i in range(1, 17)),
        {"unix": 3.0, "progress": {"stage": "scratch_update", "completed": 1, "total": 1}},
        *({"unix": 4.0, "progress": {"stage": "training", "completed": i, "total": 128}}
          for i in range(1, 129)),
        *({"unix": validation_unix, "progress": {"stage": stage, "completed": i, "total": 32}}
          for stage in ("parent", "endpoint") for i in range(1, 33)),
    ]


def test_endpoint_freeze_barrier_rejects_early_validation(tmp_path: Path) -> None:
    rows = _progress_rows(validation_unix=4.0)
    path = tmp_path / "resource-observations.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    loaded = compare._jsonl(path)
    with pytest.raises(compare.ComparisonError, match="freeze barrier"):
        compare._validate_progress(loaded, 100.0)


def test_progress_requires_full_ordered_execution_and_postfreeze_dev() -> None:
    rows = _progress_rows()
    compare._validate_progress(rows, 5.0)
    rows[-1]["progress"]["completed"] = 31
    with pytest.raises(compare.ComparisonError, match="ordered execution"):
        compare._validate_progress(rows, 5.0)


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
        "dimensions": compare.DIMENSIONS,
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


def test_validation_candidate_manifest_must_match_checkpoint_manifest(tmp_path: Path) -> None:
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
           "clip_applied": True, "clip_scale": 0.5, "input_cache_gradient_tensors": 80}
    compare._validate_update_math(row)
    if mutation == "loss":
        row["loss"] = 1.3
    elif mutation == "clip_applied":
        row["clip_applied"] = False
    elif mutation == "clip_scale":
        row["clip_scale"] = 1.0
    else:
        row["input_cache_gradient_tensors"] = 79
    with pytest.raises(compare.ComparisonError, match="objective or clipping"):
        compare._validate_update_math(row)


def _training_row(case: dict[str, Any], capture: dict[str, Any]) -> dict[str, Any]:
    targets = [index % 7 for index in range(64)]
    granite = case["render_checks"]["granite"]
    granite["target_ids"]["sha256"] = compare.canonical(targets)
    mapped_inputs = [99, *targets[:-1]]
    teacher_inputs = [17] * granite["prefix_tokens"] + mapped_inputs
    teacher_proof = {"execution_kind": "native_full",
        "prefix_tokens": granite["prefix_tokens"], "cache_tokens_consumed": 0,
        "input_tokens": len(teacher_inputs), "consumed_input_ids": teacher_inputs,
        "input_ids_sha256": compare.canonical([teacher_inputs]), "target_ids": targets,
        "target_ids_sha256": compare.canonical([targets]), "scored_tokens": 64}
    mapped_proof = {"execution_kind": "cached_suffix",
        "prefix_tokens": granite["prefix_tokens"],
        "cache_tokens_consumed": granite["prefix_tokens"], "input_tokens": 64,
        "consumed_input_ids": mapped_inputs,
        "input_ids_sha256": compare.canonical([mapped_inputs]), "target_ids": targets,
        "target_ids_sha256": compare.canonical([targets]), "scored_tokens": 64}
    def trace(proof: dict[str, Any], purpose: str, cached: bool) -> list[dict[str, Any]]:
        prefix_tokens = 0 if cached else granite["prefix_tokens"]
        return [{"model_id": "granite", "process_id": 42,
            "model_artifacts_sha256": compare.MODEL_ARTIFACTS["granite"],
            "input_tokens": proof["input_tokens"],
            "input_ids_sha256": proof["input_ids_sha256"], "cache_present": cached,
            "cache_seq_length": granite["prefix_tokens"] if cached else 0,
            "prefix_tokens_forwarded": prefix_tokens,
            "used_native_prefix": bool(prefix_tokens),
            "generated_native_prefix": bool(prefix_tokens), "purpose": purpose}]
    return {
        "ce": 1.0, "kl_native_to_mapped": 0.2, "normalized_prefix_cache_mse": 0.5,
        "loss": 1.21, "pre_clip_grad_norm": 2.0, "clip_norm": 1.0,
        "clip_applied": True, "clip_scale": 0.5, "input_cache_gradient_norm": 1.0,
        "input_cache_gradient_tensors": 80, "scored_tokens": 64,
        "target_ids_sha256": granite["target_ids"]["sha256"], "source_file": capture["file"],
        "source_frozen": True, "recipient_frozen": True,
        "teacher_forward_trace": trace(
            teacher_proof, "natural_distillation_teacher", False),
        "teacher_full_prefix_proof": teacher_proof,
        "mapped_forward_trace": trace(mapped_proof, "natural_distillation_mapped", True),
        "mapped_suffix_only_proof": mapped_proof,
        "teacher_forward_calls": 1, "mapped_forward_calls": 1,
        "source_mappings": 1, "optimizer_updates": 1,
    }


def test_training_proofs_bind_granite_not_phi_geometry() -> None:
    case = {"render_checks": {
        "phi3": {"prefix_tokens": 11, "target_ids": {"sha256": "a" * 64}},
        "granite": {"prefix_tokens": 19, "target_ids": {"sha256": "b" * 64}},
    }}
    capture = {"file": {"path": "/capture", "bytes": 1, "sha256": "c" * 64}}
    row = _training_row(case, capture)
    compare._validate_training_row(row, case, capture)
    row["teacher_full_prefix_proof"]["input_tokens"] = 11 + 64
    row["mapped_suffix_only_proof"]["cache_tokens_consumed"] = 11
    row["target_ids_sha256"] = "a" * 64
    with pytest.raises(compare.ComparisonError, match="Granite training"):
        compare._validate_training_row(row, case, capture)


@pytest.mark.parametrize(
    ("trace_name", "mutation"),
    [("teacher_forward_trace", "foreign"), ("mapped_forward_trace", "extra"),
     ("mapped_forward_trace", "misrouted")],
)
def test_training_rejects_foreign_extra_or_misrouted_raw_forward(
    trace_name: str, mutation: str,
) -> None:
    case = {"render_checks": {
        "phi3": {"prefix_tokens": 11, "target_ids": {"sha256": "a" * 64}},
        "granite": {"prefix_tokens": 19, "target_ids": {"sha256": "b" * 64}},
    }}
    capture = {"file": {"path": "/capture", "bytes": 1, "sha256": "c" * 64}}
    row = _training_row(case, capture)
    trace = row[trace_name]
    if mutation == "foreign":
        trace[0]["model_id"] = "phi3"
    elif mutation == "extra":
        trace.append(dict(trace[0]))
    else:
        trace[0]["purpose"] = "native_full"
    with pytest.raises(compare.ComparisonError, match="forward trace"):
        compare._validate_training_row(row, case, capture)


def _source_trace(prefix_ids: list[int], *, process_id: int = 42) -> list[dict[str, Any]]:
    return [{"model_id": "phi3", "process_id": process_id,
        "model_artifacts_sha256": compare.MODEL_ARTIFACTS["phi3"],
        "input_tokens": len(prefix_ids), "input_ids_sha256": compare.canonical([prefix_ids]),
        "cache_present": False, "cache_seq_length": 0,
        "prefix_tokens_forwarded": len(prefix_ids), "used_native_prefix": True,
        "generated_native_prefix": True, "purpose": "source-prefix-capture"}]


@pytest.mark.parametrize("mutation", ["foreign", "extra", "misrouted"])
def test_source_capture_rejects_foreign_extra_or_misrouted_raw_forward(
    tmp_path: Path, mutation: str,
) -> None:
    prefix_ids = [10, 11]
    case = {"id": "case", "article_sha256": "a" * 64,
            "render_checks": {"phi3": {"prefix_ids": {
                "count": 2, "sha256": compare.canonical(prefix_ids)}}}}
    source = tmp_path / "source"
    manifest = _manifest()
    _write(source / "parameter-before.json", manifest)
    _write(source / "parameter-after.json", manifest)
    trace = _source_trace(prefix_ids)
    if mutation == "foreign":
        trace[0]["model_artifacts_sha256"] = compare.MODEL_ARTIFACTS["granite"]
    elif mutation == "extra":
        trace.append(dict(trace[0]))
    else:
        trace[0]["purpose"] = "natural_distillation_teacher"
    _write(source / "captures.json", {"case": {
        "file": {"path": "/capture", "bytes": 1, "sha256": "b" * 64},
        "shape": [32, 2, 6144], "source_only_trace": trace,
        "source_prefill_seconds": 0.5,
        "prefill_proof": {"input_tokens": 2, "consumed_input_ids": prefix_ids,
            "input_ids_sha256": compare.canonical([prefix_ids]),
            "resulting_cache_tokens": 2}, "article_sha256": "a" * 64}})
    with pytest.raises(compare.ComparisonError, match="forward trace"):
        compare._captures(tmp_path, {"cases": [case]})


def _initialization_fixture() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[dict], list[dict]]:
    cases, captures, evidence, pairs, ids = [], {}, [], [], []
    for index in range(16):
        case_id = f"train-{index:02d}"
        ids.append(case_id)
        source_ids, target_ids = [100 + index], [200 + index]
        source_geometry, target_geometry = {"tokens": 1, "side": "source"}, {"tokens": 1, "side": "target"}
        case = {"id": case_id, "article_sha256": f"{index + 1:064x}",
                "render_checks": {
                    "phi3": {"prefix_tokens": 1,
                             "prefix_ids": {"sha256": compare.canonical(source_ids)}},
                    "granite": {"prefix_tokens": 1,
                                "prefix_ids": {"sha256": compare.canonical(target_ids)},
                                "target_ids": {"sha256": "a" * 64}},
                }}
        capture = {"file": {"path": f"/capture/{case_id}", "bytes": 1,
                            "sha256": f"{index + 101:064x}"}}
        declaration = {"case_id": case_id, "article_sha256": case["article_sha256"],
            "source_capture_sha256": capture["file"]["sha256"],
            "source_tensor_sha256": f"{index + 201:064x}",
            "source_render_sha256": compare.canonical(
                {"prefix_ids": source_ids, "geometry": source_geometry}),
            "target_render_sha256": compare.canonical(
                {"prefix_ids": target_ids, "geometry": target_geometry})}
        evidence.append({**declaration, "study_split": "training",
            "source_prefix_ids": source_ids, "target_prefix_ids": target_ids,
            "source_geometry": source_geometry, "target_geometry": target_geometry,
            "target_native_prefix_proof": {"input_tokens": 1, "consumed_input_ids": target_ids,
                "input_ids_sha256": compare.canonical([target_ids]), "resulting_cache_tokens": 1}})
        pairs.append({**declaration, "source_tokens": 1, "target_tokens": 1,
                      "alignment_edges": 1})
        cases.append(case)
        captures[case_id] = capture
    payload = {"initialization_ids": ids, "scratch_train_id": ids[0], "cases": cases}
    report = {"schema": "phi-granite-fresh-adapter-initialization/v1", "case_ids": ids,
        "cases": 16, "training_only": True, "seed": 2026100103,
        "dimensions": compare.DIMENSIONS, "parameters": compare.EXPECTED_PARAMETERS,
        "ridge": 0.01, "maximum_tokens": 16_384, "pairs": pairs,
        "reports": [{"layer": layer, "rows": 16, "normalized_mse": 0.1}
                    for layer in range(40)],
        "runtime_io_performed": False, "quality_certified": False, "promotion_allowed": False}
    return payload, captures, report, evidence, cases


@pytest.mark.parametrize("mutation", ["dev", "target_proof", "capture", "layer"])
def test_initialization_report_binds_train_source_and_target_proofs(mutation: str) -> None:
    payload, captures, report, evidence, _ = _initialization_fixture()
    if mutation == "dev":
        evidence[0]["study_split"] = "validation"
    elif mutation == "target_proof":
        evidence[0]["target_native_prefix_proof"]["resulting_cache_tokens"] = 2
    elif mutation == "capture":
        evidence[0]["source_capture_sha256"] = "f" * 64
    elif mutation == "layer":
        report["reports"][0]["normalized_mse"] = float("nan")
    with pytest.raises(compare.ComparisonError):
        compare._validate_initialization_report(report, evidence, payload, captures)


def test_initialization_report_accepts_complete_evidence() -> None:
    payload, captures, report, evidence, _ = _initialization_fixture()
    compare._validate_initialization_report(report, evidence, payload, captures)


def _resource_sample(own_bytes: int, unix: float) -> dict[str, Any]:
    return {"gpu": {"uuid": "GPU-test", "free_bytes": 10_000, "total_bytes": 20_000},
            "host_memory": {"available_bytes": 30_000, "process_rss_bytes": 4_000},
            "processes": [{"pid": 42, "used_bytes": own_bytes}], "own_bytes": own_bytes,
            "free_disk_bytes": 40_000, "unix": unix}


def _scratch_fixture(tmp_path: Path) -> tuple[Path, dict[str, Any], dict[str, Any], dict[str, Any]]:
    payload, captures, report, evidence, cases = _initialization_fixture()
    run = tmp_path / "run-v1"
    root = run / "initialization_scratch"
    manifest = _manifest()
    _write(root / "parameter-before.json", manifest)
    _write(root / "parameter-after.json", manifest)
    _write(root / "initialization-report.json", report)
    _write(root / "initialization-evidence.json", evidence)
    row = _training_row(cases[0], captures[cases[0]["id"]])
    samples = [_resource_sample(100, 1.0), _resource_sample(200, 2.0)]
    scratch = {"case_id": cases[0]["id"], "row": row,
        "optimizer_state_tensor_entries": 27,
        "memory": {"process_observation": samples[-1], "torch_peak_allocated_bytes": 500,
                   "torch_peak_reserved_bytes": 600, "torch_allocated_bytes": 400,
                   "torch_reserved_bytes": 450, "process_samples": samples,
                   "process_sample_count": 2, "maximum_sampled_own_bytes": 200},
        "passed": True, "weights_discarded": True}
    _write(root / "scratch-preflight.json", scratch)
    _write(root / "scratch-barrier.json", {
        "scratch_preflight_sha256": compare.sha(root / "scratch-preflight.json"),
        "initialization_report_sha256": compare.sha(root / "initialization-report.json"),
        "initialization_evidence_sha256": compare.sha(root / "initialization-evidence.json"),
        "production_rebuild_required": True, "passed": True, "quality_certified": False})
    protocol = {"cuda": {"gpu_uuid": "GPU-test", "protected_pid": 99,
                         "process_rss_ceiling_bytes": 10_000,
                         "disk_reserve_bytes": 1_000}}
    return run, payload, captures, protocol


def test_scratch_preflight_binds_full_update_adam_memory_series_and_barrier(
    tmp_path: Path,
) -> None:
    run, payload, captures, protocol = _scratch_fixture(tmp_path)
    result = compare._initialization_scratch(run, payload, captures, protocol)
    assert result["initialization_sha256"]


def test_scratch_preflight_rejects_transient_high_memory_with_low_final_sample(
    tmp_path: Path,
) -> None:
    run, payload, captures, protocol = _scratch_fixture(tmp_path)
    path = run / "initialization_scratch/scratch-preflight.json"
    value = json.loads(path.read_text())
    high = compare.OWN_PROCESS_LIMIT_BYTES + 1
    value["memory"]["process_samples"][0]["own_bytes"] = high
    value["memory"]["process_samples"][0]["processes"][0]["used_bytes"] = high
    value["memory"]["maximum_sampled_own_bytes"] = high
    _write(path, value)
    root = run / "initialization_scratch"
    barrier = json.loads((root / "scratch-barrier.json").read_text())
    barrier["scratch_preflight_sha256"] = compare.sha(path)
    _write(root / "scratch-barrier.json", barrier)
    with pytest.raises(compare.ComparisonError, match="configured bound"):
        compare._initialization_scratch(run, payload, captures, protocol)
