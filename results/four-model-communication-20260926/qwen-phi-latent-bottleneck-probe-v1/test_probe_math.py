from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Any

import pytest
import torch


ROOT = Path(__file__).resolve().parent


def load_module() -> Any:
    spec = importlib.util.spec_from_file_location("latent_probe_math", ROOT / "probe_math.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


maths = load_module()


def linear_problem(
    *,
    fit_samples: int = 24,
    eval_samples: int = 16,
    width: int = 6,
    target_width: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(41)
    x_fit = torch.randn(fit_samples, width, generator=generator)
    x_eval = torch.randn(eval_samples, width, generator=generator)
    weight_k = torch.randn(width, target_width, generator=generator)
    weight_v = torch.randn(width, target_width, generator=generator)
    y_fit = torch.stack((x_fit @ weight_k, x_fit @ weight_v), dim=1)
    y_eval = torch.stack((x_eval @ weight_k, x_eval @ weight_v), dim=1)
    return x_fit, x_eval, y_fit, y_eval


def test_fit_only_normalization_and_target_centering_do_not_leak_eval() -> None:
    x_fit, x_eval, y_fit, y_eval = linear_problem()
    first = maths.fit_evaluate_kv(
        [x_fit], [x_eval], y_fit, y_eval, torch, samples_per_document=4
    )
    shifted = maths.fit_evaluate_kv(
        [x_fit],
        [x_eval + 1000.0],
        y_fit,
        y_eval + 500.0,
        torch,
        samples_per_document=4,
    )
    assert first["kernel"] == shifted["kernel"]
    assert first["fit"] == shifted["fit"]
    assert first["features"] == shifted["features"]


def test_known_linear_signal_is_recovered_for_k_and_v() -> None:
    x_fit, x_eval, y_fit, y_eval = linear_problem(fit_samples=40, eval_samples=24)
    result = maths.fit_evaluate_kv(
        [x_fit], [x_eval], y_fit, y_eval, torch, samples_per_document=4
    )
    assert result["eval"]["k"]["article_macro_r2"] > 0.9
    assert result["eval"]["v"]["article_macro_r2"] > 0.9
    assert result["kernel"]["ridge_lambda"] == pytest.approx(
        0.01 * result["kernel"]["mean_diagonal"]
    )
    assert 0 < result["kernel"]["ridge_effective_degrees_of_freedom"] < 40
    assert result["kernel"]["numerical_rank"] <= 6


def test_within_document_position_rotation_degrades_position_signal() -> None:
    documents_fit, documents_eval, positions = 10, 6, 4
    base = torch.eye(positions)
    x_fit = base.repeat(documents_fit, 1)
    x_eval = base.repeat(documents_eval, 1)
    rotated_eval = x_eval.reshape(documents_eval, positions, positions).roll(1, dims=1).reshape(
        -1, positions
    )
    weights = torch.tensor(
        [[1.0, -0.5], [0.2, 1.5], [-1.2, 0.3], [0.7, -0.8]]
    )
    y_fit = torch.stack((x_fit @ weights, x_fit @ (weights * 1.7)), dim=1)
    y_eval = torch.stack((x_eval @ weights, x_eval @ (weights * 1.7)), dim=1)
    correct = maths.fit_evaluate_kv(
        [x_fit], [x_eval], y_fit, y_eval, torch, samples_per_document=positions
    )
    rotated = maths.fit_evaluate_kv(
        [x_fit],
        [rotated_eval],
        y_fit,
        y_eval,
        torch,
        samples_per_document=positions,
    )
    assert correct["eval"]["k"]["article_macro_r2"] > 0.9
    assert correct["eval"]["v"]["article_macro_r2"] > 0.9
    assert rotated["eval"]["k"]["article_macro_r2"] < 0
    assert rotated["eval"]["v"]["article_macro_r2"] < 0


def test_precomputed_kernel_matches_feature_path() -> None:
    x_fit, x_eval, y_fit, y_eval = linear_problem()
    feature = maths.fit_evaluate_kv(
        [x_fit], [x_eval], y_fit, y_eval, torch, samples_per_document=4
    )
    normalized_fit, normalization = maths.fit_block_normalization([x_fit], torch)
    normalized_eval = maths.apply_block_normalization([x_eval], normalization, torch)
    direct = maths.kernel_fit_evaluate_kv(
        normalized_fit.double() @ normalized_fit.double().T,
        normalized_eval.double() @ normalized_fit.double().T,
        y_fit,
        y_eval,
        torch,
        samples_per_document=4,
    )
    assert direct["kernel"]["ridge_lambda"] == pytest.approx(
        feature["kernel"]["ridge_lambda"], rel=0, abs=1e-12
    )
    for split in ("fit", "eval"):
        for channel in ("k", "v"):
            assert direct[split][channel]["pooled_r2"] == pytest.approx(
                feature[split][channel]["pooled_r2"], rel=0, abs=1e-12
            )
            assert direct[split][channel]["document_r2"] == pytest.approx(
                feature[split][channel]["document_r2"], rel=0, abs=1e-12
            )


def test_projection_is_one_shared_cpu_float64_matrix_for_actual_widths() -> None:
    projected_4096 = maths.fixed_gaussian_projection(4096, torch)
    projected_6144 = maths.fixed_gaussian_projection(6144, torch)
    assert projected_4096.shape == (4096, 256)
    assert projected_6144.shape == (6144, 256)
    assert projected_6144.device.type == "cpu"
    assert projected_6144.dtype == torch.float64
    assert torch.equal(projected_4096, projected_6144[:4096])

    generator = torch.Generator().manual_seed(99)
    fit = torch.randn(8, 6144, generator=generator)
    evaluation = torch.randn(8, 6144, generator=generator)
    target_fit = torch.randn(8, 2, 3, generator=generator)
    target_eval = torch.randn(8, 2, 3, generator=generator)
    result = maths.fit_evaluate_kv(
        [fit],
        [evaluation],
        target_fit,
        target_eval,
        torch,
        samples_per_document=2,
        projection=projected_6144,
    )
    assert result["features"]["block_widths"] == [6144]
    assert result["features"]["projected_width"] == 256


def test_multi_block_actual_geometry_and_combined_target_format() -> None:
    generator = torch.Generator().manual_seed(7)
    fit = [
        torch.randn(8, 256, generator=generator),
        torch.randn(8, 4096, generator=generator),
    ]
    evaluation = [
        torch.randn(8, 256, generator=generator),
        torch.randn(8, 4096, generator=generator),
    ]
    target_fit = torch.randn(8, 12, generator=generator)
    target_eval = torch.randn(8, 12, generator=generator)
    projection = maths.fixed_gaussian_projection(4352, torch)
    result = maths.fit_evaluate_kv(
        fit,
        evaluation,
        target_fit,
        target_eval,
        torch,
        samples_per_document=2,
        projection=projection,
    )
    assert result["features"]["block_widths"] == [256, 4096]
    assert result["features"]["combined_width"] == 4352
    assert result["target_width"] == 6


def test_zero_features_and_zero_target_variance_fail_closed() -> None:
    zeros = torch.zeros(8, 3)
    target = torch.randn(8, 2, 2, generator=torch.Generator().manual_seed(2))
    with pytest.raises(ValueError, match="kernel ridge scale"):
        maths.fit_evaluate_kv(
            [zeros], [zeros], target, target, torch, samples_per_document=2
        )

    x_fit = torch.randn(8, 3, generator=torch.Generator().manual_seed(3))
    x_eval = torch.randn(8, 3, generator=torch.Generator().manual_seed(4))
    constant = torch.ones(8, 2, 2)
    with pytest.raises(ValueError, match="target variance"):
        maths.fit_evaluate_kv(
            [x_fit], [x_eval], constant, constant, torch, samples_per_document=2
        )


def test_paired_gate_and_two_split_classification_are_frozen() -> None:
    passing = torch.full((8, 25), 0.03)
    gate = maths.paired_document_gate(passing, passing, torch, samples=512)
    assert gate["passed"] is True
    assert gate["joint_strictly_improved_layers"] == 25
    assert gate["paired_document_bootstrap"]["lower"] == pytest.approx(0.03)

    failing = torch.full((8, 25), 0.019)
    result = maths.classify_signal(passing, passing, failing, passing, torch)
    assert result["selection"]["passed"] is True
    assert result["outer"]["passed"] is False
    assert result["classification"] == "LATENT_BOTTLENECK_LINEAR_SIGNAL_NOT_SUPPORTED"
    assert all(
        result[key] is False
        for key in (
            "quality_certified",
            "qualification_allowed",
            "route_qualified",
            "promotion_allowed",
            "winner_selected",
        )
    )


def test_invalid_geometry_and_nonfinite_inputs_fail_closed() -> None:
    with pytest.raises(ValueError, match="target_fit"):
        maths.kernel_fit_evaluate_kv(
            torch.eye(4),
            torch.eye(4),
            [[1.0]],
            torch.ones(4, 2, 1),
            torch,
            samples_per_document=2,
        )
    bad = torch.ones(8, 3)
    bad[0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        maths.fit_block_normalization([bad], torch)
    with pytest.raises(ValueError, match="geometry"):
        maths.fixed_gaussian_projection(6145, torch)
