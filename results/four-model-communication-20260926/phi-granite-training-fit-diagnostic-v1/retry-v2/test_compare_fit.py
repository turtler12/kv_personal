from __future__ import annotations

import json
from pathlib import Path

import compare_fit as compare
import pytest


def row(case_id: str, bucket: str, kl: float, control_kl: float = 1.0) -> dict:
    return {"case_id": case_id, "bucket": bucket, "parity": {"passed": True}, "arms": {
        "mapped_correct_source": {"nll_delta": kl + 0.1, "kl": kl},
        **{name: {"nll_delta": control_kl + 0.1, "kl": control_kl}
           for name in compare.CONTROLS}}}


def rows(patterns: dict[str, tuple[float, float]]) -> dict[str, list[dict]]:
    return {candidate: [row(f"case-{index:02d}", compare.BUCKETS[index // 8],
                            patterns[candidate][index // 8]) for index in range(16)]
            for candidate in compare.CANDIDATES}


def test_summary_conditions_bias_interpretation_on_failed_start() -> None:
    value = compare.summarize(rows({"starting_checkpoint": (0.5, 0.5),
        "ce_kl_cache": (0.3, 0.3), "kl_cache": (0.01, 0.01), "pure_kl": (0.005, 0.005)}))
    assert value["overall_interpretation"] == "CE_BIAS_CONSISTENT_ON_TRAIN_FIT"
    assert value["winner_selected"] is False
    assert value["controls_descriptive_only"] is True


def test_starting_checkpoint_pass_prevents_objective_attribution() -> None:
    value = compare.summarize(rows({"starting_checkpoint": (0.01, 0.01),
        "ce_kl_cache": (0.3, 0.3), "kl_cache": (0.01, 0.01), "pure_kl": (0.005, 0.005)}))
    assert value["overall_interpretation"] == "ALREADY_FIT_CEILING_NO_ATTRIBUTION"
    assert all(not bucket["baseline_failed_same_criterion"] for bucket in value["buckets"].values())


def test_cache_bias_none_fit_and_mixed_patterns() -> None:
    cache = compare.summarize(rows({"starting_checkpoint": (0.5, 0.5),
        "ce_kl_cache": (0.3, 0.3), "kl_cache": (0.2, 0.2), "pure_kl": (0.01, 0.01)}))
    assert cache["overall_interpretation"] == "CACHE_REGULARIZER_BIAS_CONSISTENT_ON_TRAIN_FIT"
    none = compare.summarize(rows({candidate: (0.5, 0.5) for candidate in compare.CANDIDATES}))
    assert none["overall_interpretation"] == "FIT_NOT_DEMONSTRATED"
    mixed = compare.summarize(rows({"starting_checkpoint": (0.5, 0.5),
        "ce_kl_cache": (0.01, 0.3), "kl_cache": (0.01, 0.3), "pure_kl": (0.01, 0.3)}))
    assert mixed["overall_interpretation"] == "MIXED_ACROSS_BUCKETS"


def test_summary_requires_exact_bucket_inventory() -> None:
    value = rows({candidate: (0.5, 0.5) for candidate in compare.CANDIDATES})
    value["pure_kl"].pop()
    with pytest.raises(compare.ComparisonError, match="bucket inventory"):
        compare.summarize(value)


def test_failed_original_native_parity_is_descriptive_and_parseable() -> None:
    value = {"arms": {"native_cached": {"parity": {
        "maximum_abs_logit_delta": 0.001, "exact_argmax": False,
        "maximum_abs_nll_delta": 2e-4, "kl": 2e-5,
        "passed": False, "original_strict_gate_passed": False}}}}
    assert compare._parity(value) == {"passed": False, "exact_argmax": False,
        "maximum_abs_nll_delta": 2e-4, "kl": 2e-5,
        "maximum_abs_logit_delta": 0.001}


def manifest(name: str) -> dict:
    value = {"finite": True, "tensor_count": 1, "tensors": [{"name": name, "finite": True}]}
    value["manifest_sha256"] = compare.canonical(value)
    return value


def write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def valid_control() -> dict:
    return {"control": "frozen_untrained_mapper", "seed": 2026093004,
        "adapter_class": "PositionAwareAdapter", "dimensions": {"source_layers": 32,
            "source_width": 6144, "target_layers": 40, "target_width": 2048,
            "rank": 256, "residual_rank": 64}, "dtype": "float32",
        "endpoint_parameters_copied": False, "buffer_values_equal": True,
        "buffer_storage_aliased": False, "parameter_storage_aliased": False,
        "training": False, "all_parameters_frozen": True,
        "position_feature_schema": "mesh-alignment-geometry/v1", "position_feature_width": 8,
        "copied_buffers": ["selected", "x_mean", "x_scale", "y_mean", "y_scale"],
        "normalization_buffers": ["x_mean", "x_scale", "y_mean", "y_scale"],
        "parameter_initialization": "adapter_class_default_initialization",
        "parameter_names": ["bias", "decoder", "encoder", "film_scale_bias",
            "film_scale_weight", "film_shift_bias", "film_shift_weight", "residual_down",
            "residual_up"], "normalization_sha256": "a" * 64}


def test_control_evidence_binds_candidate_and_default_construction(tmp_path: Path) -> None:
    candidate, default = manifest("candidate"), manifest("default")
    write(tmp_path / "adapter-before.json", [candidate, default])
    write(tmp_path / "adapter-after.json", [candidate, default])
    write(tmp_path / "default-weight-control.json", valid_control())
    (tmp_path / "measurements.jsonl").write_text("{}\n")
    value = compare._control(tmp_path, candidate["manifest_sha256"])
    assert value["candidate_manifest_sha256"] == candidate["manifest_sha256"]

    changed = valid_control()
    changed["endpoint_parameters_copied"] = True
    write(tmp_path / "default-weight-control.json", changed)
    with pytest.raises(compare.ComparisonError, match="default control"):
        compare._control(tmp_path, candidate["manifest_sha256"])


def test_manifest_rejects_recomputed_incomplete_tensor_inventory() -> None:
    value = manifest("candidate")
    value["tensors"][0]["finite"] = False
    body = dict(value)
    body.pop("manifest_sha256")
    value["manifest_sha256"] = compare.canonical(body)
    with pytest.raises(compare.ComparisonError, match="manifest changed"):
        compare._manifest_value(value, "candidate")
