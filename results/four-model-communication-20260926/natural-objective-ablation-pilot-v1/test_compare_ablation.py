from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("compare_ablation_under_test", HERE / "compare_ablation.py")
assert SPEC is not None and SPEC.loader is not None
compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare)


def _arm(delta: float, kl: float, native: float = 1.0) -> dict[str, float]:
    return {"native_nll": native, "arm_nll": native + delta,
            "nll_delta": delta, "kl": kl}


def _rows(*, ablated_delta: float = 0.0, ablated_kl: float = 0.0,
          starting_delta: float = 0.05, starting_kl: float = 0.05,
          unchanged_delta: float = 0.2, unchanged_kl: float = 0.2,
          control_delta: float = 0.4, control_kl: float = 0.4) -> dict[str, list[dict[str, Any]]]:
    result = {name: [] for name in compare.CANDIDATES}
    for bucket in compare.BUCKETS:
        for index in range(32):
            identity = {"case_id": f"{bucket}-{index}", "bucket": bucket}
            result["starting_checkpoint"].append({**identity, "arms": {
                "mapped_correct_source": _arm(starting_delta, starting_kl)}})
            result["unchanged_objective"].append({**identity, "arms": {
                "mapped_correct_source": _arm(unchanged_delta, unchanged_kl)}})
            result["kl_cache_ablation"].append({**identity, "arms": {
                "mapped_correct_source": _arm(ablated_delta, ablated_kl),
                "physical_source_zero": _arm(control_delta, control_kl),
                "shuffled_source": _arm(control_delta + 0.1, control_kl + 0.1),
                "frozen_untrained_mapper": _arm(control_delta + 0.2, control_kl + 0.2)}})
    return result


def test_score_passes_all_six_relative_criteria_but_never_certifies_quality() -> None:
    result = compare.score(_rows())
    assert result["classification"] == "KL_CACHE_OBJECTIVE_ABLATION_SUPPORTED"
    assert result["relative_criteria_passed"] is True
    assert result["quality_certified"] is False
    assert result["route_qualified"] is False
    assert result["promotion_allowed"] is False
    for bucket in result["buckets"].values():
        assert all(bucket["relative_criteria"].values())
        assert bucket["paired_joint_improvements_over_unchanged"] == 32
        assert bucket["cases_beating_all_controls"] == 32


@pytest.mark.parametrize("failure", ["nll", "kl", "paired", "control_mean", "control_cases", "starting"])
def test_score_rejects_every_predeclared_relative_failure(failure: str) -> None:
    rows = _rows()
    ablated = rows["kl_cache_ablation"]
    if failure == "nll":
        for row in ablated:
            row["arms"]["mapped_correct_source"]["nll_delta"] = 0.11
    elif failure == "kl":
        for row in ablated:
            row["arms"]["mapped_correct_source"]["kl"] = 0.11
    elif failure == "paired":
        for row in ablated[:13] + ablated[32:45]:
            row["arms"]["mapped_correct_source"] = _arm(0.3, 0.3)
    elif failure == "control_mean":
        for row in ablated:
            row["arms"]["physical_source_zero"] = _arm(-0.1, -0.1)
    elif failure == "control_cases":
        for row in ablated[:13] + ablated[32:45]:
            row["arms"]["shuffled_source"] = _arm(-0.1, -0.1)
    else:
        for row in ablated:
            row["arms"]["mapped_correct_source"] = _arm(0.06, 0.06)
    result = compare.score(rows)
    assert result["classification"] == "KL_CACHE_OBJECTIVE_ABLATION_NOT_SUPPORTED"


def test_absolute_diagnostics_remain_separate() -> None:
    rows = _rows(ablated_delta=0.03, ablated_kl=0.03, starting_delta=0.04,
                 starting_kl=0.04, unchanged_delta=0.2, unchanged_kl=0.2)
    result = compare.score(rows)
    assert result["relative_criteria_passed"] is True
    assert all(not any(bucket["absolute_diagnostics"].values())
               for bucket in result["buckets"].values())


def _target_case() -> tuple[dict[str, Any], dict[str, Any]]:
    targets = list(range(64))
    case = {"render_checks": {"phi3": {"prefix_tokens": 7,
             "target_ids": {"sha256": compare.canonical(targets)}}}}
    capture = {"file": {"path": "/remote/source.pt", "bytes": 10, "sha256": "a" * 64}}
    return case, capture


def _update(label: str) -> dict[str, Any]:
    targets = list(range(64))
    target_hash = compare.canonical(targets)
    teacher = {"execution_kind": "native_full", "input_tokens": 71,
               "input_ids_sha256": "c" * 64, "target_ids": targets,
               "target_ids_sha256": target_hash}
    mapped = {"execution_kind": "cached_suffix", "input_tokens": 64,
              "cache_tokens_consumed": 7, "input_ids_sha256": "d" * 64,
              "target_ids": targets, "target_ids_sha256": target_hash}
    ce, kl, mse = 1.0, 0.2, 0.5
    return {"objective": compare._objective(label), "ce": ce,
            "kl_native_to_mapped": kl, "normalized_prefix_cache_mse": mse,
            "loss": (ce if label == "unchanged_objective" else 0) + kl + 0.02 * mse,
            "pre_clip_grad_norm": 2.0, "clip_norm": 1.0, "clip_applied": True,
            "clip_scale": 0.5, "input_cache_gradient_tensors": 64,
            "input_cache_gradient_norm": 0.25,
            "scored_tokens": 64, "target_ids_sha256": compare.canonical(targets),
            "source_file": {"path": "/remote/source.pt", "bytes": 10, "sha256": "a" * 64},
            "source_frozen": True, "recipient_frozen": True,
            "teacher_forward_calls": 1, "mapped_forward_calls": 1,
            "source_mappings": 1, "optimizer_updates": 1,
            "teacher_full_prefix_proof": teacher, "mapped_suffix_only_proof": mapped,
            "teacher_forward_trace": [{"model_id": "phi3",
                "purpose": f"objective_ablation_{label}_teacher", "input_tokens": 71,
                "input_ids_sha256": "c" * 64, "cache_present": False}],
            "mapped_forward_trace": [{"model_id": "phi3",
                "purpose": f"objective_ablation_{label}_mapped", "input_tokens": 64,
                "input_ids_sha256": "d" * 64, "cache_present": True,
                "cache_seq_length": 7}]}


@pytest.mark.parametrize("mutation", ["objective", "loss", "target_hash", "nested_target", "source", "clip"])
def test_training_row_replays_objective_lineage_and_nested_target_proofs(mutation: str) -> None:
    case, capture = _target_case()
    row = _update("kl_cache_ablation")
    compare._validate_update(row, case, capture, "kl_cache_ablation")
    if mutation == "objective":
        row["objective"] = compare._objective("unchanged_objective")
    elif mutation == "loss":
        row["loss"] += 1
    elif mutation == "target_hash":
        row["target_ids_sha256"] = "b" * 64
    elif mutation == "nested_target":
        row["mapped_suffix_only_proof"]["target_ids"] = [99] * 64
    elif mutation == "source":
        row["source_file"] = {"path": "/wrong", "bytes": 10, "sha256": "a" * 64}
    else:
        row["clip_scale"] = 1.0
    with pytest.raises(compare.ComparisonError, match="objective, lineage, or forward proof"):
        compare._validate_update(row, case, capture, "kl_cache_ablation")


def test_measurement_identity_uses_actual_candidate_alias_and_no_dev_updates() -> None:
    cases = [{"id": f"case-{index}"} for index in range(64)]
    rows = [{"case_id": case["id"], "candidate": "kl_cache_ablation",
             "checkpoint_sha256": "a" * 64, "optimizer_updates": 0,
             "quality_certified": False, "promotion_allowed": False} for case in cases]
    compare._measurement_identity(rows, cases, "kl_cache_ablation", "a" * 64)
    rows[0]["candidate"] = "endpoint"
    with pytest.raises(compare.ComparisonError, match="schema alias"):
        compare._measurement_identity(rows, cases, "kl_cache_ablation", "a" * 64)


def _progress(unix: float = 101.0) -> list[dict[str, Any]]:
    rows = [{"unix": unix, "progress": {"stage": "source_capture", "completed": i, "total": 576}}
            for i in range(1, 577)]
    rows += [{"unix": unix, "progress": {"stage": "training", "arm": arm,
              "completed": i, "total": 512}} for arm in compare.TRAINING_ARMS for i in range(1, 513)]
    rows += [{"unix": unix, "progress": {"stage": "evaluation", "candidate": candidate,
              "completed": i, "total": 64}} for candidate in compare.CANDIDATES for i in range(1, 65)]
    return rows


def test_progress_requires_exact_full_order_and_dev_after_combined_freeze() -> None:
    rows = _progress()
    compare._validate_progress(rows, 100.0)
    rows[-192]["unix"] = 99.0
    with pytest.raises(compare.ComparisonError, match="combined endpoint freeze"):
        compare._validate_progress(rows, 100.0)
    rows = _progress()
    rows[576]["progress"]["arm"] = "kl_cache_ablation"
    with pytest.raises(compare.ComparisonError, match="progress inventory"):
        compare._validate_progress(rows, 100.0)


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def _manifest() -> dict[str, Any]:
    value = {"tensor_count": 1, "finite": True,
             "tensors": [{"name": "weight", "finite": True}]}
    value["manifest_sha256"] = compare.canonical(value)
    return value


def _control_root(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    root, candidate = tmp_path / "evaluation", _manifest()
    manifests = [candidate, _manifest()]
    _write(root / "adapter-before.json", manifests)
    _write(root / "adapter-after.json", manifests)
    _write(root / "measurements.jsonl", {})
    _write(root / "default-weight-control.json", {"control": "frozen_untrained_mapper",
        "seed": 2026093004, "adapter_class": "PositionAwareAdapter", "dtype": "float32",
        "dimensions": {"source_layers": 36, "source_width": 2048, "target_layers": 32,
                       "target_width": 6144, "rank": 256, "residual_rank": 64},
        "endpoint_parameters_copied": False, "buffer_values_equal": True,
        "buffer_storage_aliased": False, "parameter_storage_aliased": False,
        "training": False, "all_parameters_frozen": True,
        "position_feature_schema": "mesh-alignment-geometry/v1", "position_feature_width": 8,
        "copied_buffers": ["selected", "x_mean", "x_scale", "y_mean", "y_scale"],
        "normalization_buffers": ["x_mean", "x_scale", "y_mean", "y_scale"],
        "normalization_sha256": "a" * 64,
        "parameter_initialization": "adapter_class_default_initialization",
        "parameter_names": ["bias", "decoder", "encoder", "film_scale_bias",
            "film_scale_weight", "film_shift_bias", "film_shift_weight",
            "residual_down", "residual_up"]})
    return root, candidate


@pytest.mark.parametrize(("field", "bad"), [("seed", 1), ("endpoint_parameters_copied", True),
    ("buffer_storage_aliased", True), ("all_parameters_frozen", False),
    ("position_feature_schema", "wrong"), ("parameter_names", [])])
def test_default_control_is_fully_bound(tmp_path: Path, field: str, bad: Any) -> None:
    root, candidate = _control_root(tmp_path)
    compare._control_evidence(root, candidate)
    control = json.loads((root / "default-weight-control.json").read_text())
    control[field] = bad
    _write(root / "default-weight-control.json", control)
    with pytest.raises(compare.ComparisonError, match="control construction"):
        compare._control_evidence(root, candidate)
