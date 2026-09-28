from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch


SCRIPT = Path(__file__).with_name("run.py")
SPEC = importlib.util.spec_from_file_location("projection_controls_under_test", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_both_metrics_are_idempotent_orthogonal_and_reconstruct_span() -> None:
    result = MODULE.projection_fixture()
    assert result["raw_rank"] == result["normalized_rank"] == 3
    assert result["raw_idempotence_max_abs"] < 1e-10
    assert result["normalized_idempotence_max_abs"] < 1e-10
    assert result["raw_span_reconstruction_max_abs"] < 1e-10
    assert result["normalized_span_reconstruction_max_abs"] < 1e-10
    assert result["raw_residual_orthogonality_max_abs"] < 1e-10
    assert result["normalized_residual_orthogonality_max_abs"] < 1e-10


def test_each_projection_minimizes_its_metric_with_nonuniform_scale() -> None:
    result = MODULE.projection_fixture()
    assert result["projection_difference_max_abs"] > 1e-3
    assert (
        result["raw_metric_error_raw_projection"]
        <= result["raw_metric_error_normalized_projection"] + 1e-10
    )
    assert (
        result["normalized_metric_error_normalized_projection"]
        <= result["normalized_metric_error_raw_projection"] + 1e-10
    )


def test_float64_tolerance_retains_weak_independent_direction() -> None:
    result = MODULE.weak_direction_fixture()
    assert result["retained_rank_float64"] == 2
    assert result["float64_tolerance"] < result["weak_singular_value"]
    assert result["comparison_float32_tolerance"] > result["weak_singular_value"]


def test_thin_basis_reports_float32_reconstruction_evidence() -> None:
    generator = torch.Generator().manual_seed(7)
    directions = torch.randn(5, 17, generator=generator, dtype=torch.float64)
    _basis64, _basis32, metadata = MODULE.thin_basis64(directions)
    assert metadata["retained_rank"] == 5
    assert len(metadata["complete_singular_spectrum"]) == 5
    assert metadata["basis32_orthogonality_max_abs"] < 2e-6
    assert metadata["direction_reconstruction32_relative_fro"] < 2e-6
    assert metadata["runtime_basis_validation_passed"] is True

    valid_trace = {
        "generation_forward_trace": [
            {
                "used_native_prefix": False,
                "generated_native_prefix": False,
                "prefix_tokens_forwarded": 0,
                "cache_present": True,
                "cache_seq_length": 11,
                "input_tokens": 3,
            },
            {
                "used_native_prefix": False,
                "generated_native_prefix": False,
                "prefix_tokens_forwarded": 0,
                "cache_present": True,
                "cache_seq_length": 14,
                "input_tokens": 1,
            },
        ]
    }
    MODULE.validate_suffix_only_traces(valid_trace, 11)

    invalid_trace = {"forward_trace": [{**valid_trace["generation_forward_trace"][0]}]}
    invalid_trace["forward_trace"][0]["prefix_tokens_forwarded"] = 11
    try:
        MODULE.validate_suffix_only_traces(invalid_trace, 11)
    except AssertionError:
        pass
    else:
        raise AssertionError("native-prefix forwarding was not rejected")

    for invalid_scale in (torch.tensor([0.0]), torch.tensor([float("nan")])):
        try:
            MODULE.validate_scale(invalid_scale)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid y_scale was not rejected")
