from __future__ import annotations

from itertools import combinations_with_replacement
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import layer_metrics as metrics  # noqa: E402


def test_centered_linear_cka_exact_orthogonal_agreement_and_unequal_widths():
    generator = torch.Generator().manual_seed(7)
    source = torch.randn(3, 16, 5, generator=generator, dtype=torch.float64)
    square, _ = torch.linalg.qr(
        torch.randn(8, 8, generator=generator, dtype=torch.float64)
    )
    padded = torch.nn.functional.pad(source, (0, 3))
    target = padded @ square
    scores = metrics.centered_linear_cka(source, target, torch)
    assert scores.shape == (3, 3)
    assert torch.allclose(torch.diag(scores), torch.ones(3, dtype=torch.float64), atol=1e-12)
    assert bool(torch.isfinite(scores).all())


def test_layer_permutation_identification():
    generator = torch.Generator().manual_seed(11)
    source = torch.randn(4, 24, 7, generator=generator, dtype=torch.float64)
    permutation = [2, 0, 3, 1]
    target = source[permutation]
    scores = metrics.centered_linear_cka(source, target, torch)
    mapping = metrics.freeze_mapping(scores.unsqueeze(0), torch)
    assert mapping.source_by_target == tuple(permutation)
    assert mapping.strategy == "independent_argmax"


def test_argmax_ties_choose_lowest_source_layer_and_mapping_is_immutable():
    scores = torch.tensor(
        [[[0.8, 0.2], [0.8, 0.9], [0.1, 0.9]]], dtype=torch.float64
    )
    mapping = metrics.freeze_mapping(scores, torch)
    assert mapping.source_by_target == (0, 1)
    with pytest.raises(Exception):
        mapping.source_by_target = (1, 1)  # type: ignore[misc]


def test_fixed_mapping_provenance_allows_zero_train_documents_only():
    depth = metrics.FrozenLayerMapping((0, 1), "normalized_depth", 2, 2, 0)
    anchor = metrics.FrozenLayerMapping((0, 0), "source0_anchor", 2, 2, 0)
    assert depth.train_documents == anchor.train_documents == 0
    with pytest.raises(ValueError, match="malformed"):
        metrics.FrozenLayerMapping((0, 1), "normalized_depth", 2, 2, 1)
    with pytest.raises(ValueError, match="malformed"):
        metrics.FrozenLayerMapping((0, 1), "independent_argmax", 2, 2, 0)


def test_monotone_path_matches_brute_force_and_lexicographic_ties():
    matrix = torch.tensor(
        [
            [0.9, 0.2, 0.1, 0.0],
            [0.8, 0.7, 0.5, 0.1],
            [0.1, 0.6, 0.8, 0.8],
        ],
        dtype=torch.float64,
    )
    mapping = metrics.freeze_mapping(matrix.unsqueeze(0), torch, monotone=True)
    paths = list(combinations_with_replacement(range(3), 4))
    totals = {
        path: math.fsum(float(matrix[source, target]) for target, source in enumerate(path))
        for path in paths
    }
    best = max(totals.values())
    expected = min(path for path, total in totals.items() if total == best)
    assert mapping.source_by_target == expected
    assert mapping.strategy == "monotone_maximum_sum"

    tied = torch.ones(1, 3, 2, dtype=torch.float64)
    assert metrics.freeze_mapping(tied, torch, monotone=True).source_by_target == (0, 0)


def test_evaluate_uses_frozen_train_mapping_on_untouched_test_documents():
    train = torch.tensor(
        [
            [[0.9, 0.1], [0.2, 0.8]],
            [[0.8, 0.2], [0.1, 0.9]],
        ],
        dtype=torch.float64,
    )
    test = torch.tensor(
        [
            [[0.7, 0.3], [0.4, 0.6]],
            [[0.5, 0.2], [0.1, 0.9]],
        ],
        dtype=torch.float64,
    )
    before = test.clone()
    mapping = metrics.freeze_mapping(train, torch)
    baseline = metrics.FrozenLayerMapping((0, 0), "independent_argmax", 2, 2, 2)
    result = metrics.evaluate_frozen_mapping(test, mapping, baseline, torch)
    assert mapping.source_by_target == (0, 1)
    assert result["selected_scores"] == pytest.approx((0.65, 0.7))
    assert result["baseline_scores"] == pytest.approx((0.5, 0.35))
    assert result["paired_deltas"] == pytest.approx((0.15, 0.35))
    assert result["mean_paired_delta"] == pytest.approx(0.25)
    assert torch.equal(test, before)
    with pytest.raises(TypeError):
        metrics.evaluate_frozen_mapping(test, (0, 1), baseline, torch)  # type: ignore[arg-type]


def test_paired_bootstrap_is_document_resampled_and_deterministic():
    deltas = [0.2, -0.1, 0.4, 0.3]
    first = metrics.paired_bootstrap_ci(deltas, seed=19, samples=2000)
    second = metrics.paired_bootstrap_ci(deltas, seed=19, samples=2000)
    assert first == second
    assert first["mean"] == pytest.approx(np.mean(deltas))
    assert first["lower"] <= first["mean"] <= first["upper"]
    assert first["paired_by_document"] is True


@pytest.mark.parametrize(
    "source,target,message",
    [
        (torch.zeros(1, 4, 3), torch.zeros(1, 4, 5), "zero-variance"),
        (torch.randn(1, 3, 3), torch.randn(1, 3, 5), "at least four"),
        (torch.randn(1, 4, 3), torch.randn(1, 5, 5), "same token count"),
    ],
)
def test_cka_invalid_geometry_and_zero_variance_fail(source, target, message):
    with pytest.raises(ValueError, match=message):
        metrics.centered_linear_cka(source, target, torch)


def test_masked_cka_preserves_strict_api_and_serializes_undefined_cells_as_null():
    source = torch.randn(2, 8, 4, generator=torch.Generator().manual_seed(404))
    target = torch.stack((torch.zeros(8, 5), torch.randn(8, 5)))
    with pytest.raises(ValueError, match="zero-variance"):
        metrics.centered_linear_cka(source, target, torch)
    result = metrics.masked_centered_linear_cka(source, target, torch)
    assert result["invalid_source_layers"] == []
    assert result["invalid_target_layers"] == [0]
    assert result["target_defined"] == [False, True]
    assert all(row[0] is None and row[1] is not None for row in result["scores"])
    assert all(row == [False, True] for row in result["defined"])
    encoded = json.dumps(result, allow_nan=False)
    assert 'null' in encoded and "NaN" not in encoded


def test_nonfinite_guards_and_bootstrap_guards():
    source = torch.randn(1, 4, 3)
    target = torch.randn(1, 4, 5)
    source[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        metrics.centered_linear_cka(source, target, torch)
    with pytest.raises(ValueError, match="finite"):
        metrics.freeze_mapping(torch.tensor([[[float("nan")]]]), torch)
    with pytest.raises(ValueError, match="at least two finite"):
        metrics.paired_bootstrap_ci([0.1], seed=1)


def _linear_ridge_fixture():
    generator = torch.Generator().manual_seed(101)
    source_fit = torch.randn(2, 48, 4, generator=generator, dtype=torch.float64)
    source_eval = torch.randn(2, 24, 4, generator=generator, dtype=torch.float64)
    weights = torch.randn(2, 4, 6, generator=generator, dtype=torch.float64)
    target_fit = torch.stack(
        (
            source_fit[0] @ weights[0],
            source_fit[1] @ weights[1],
        )
    )
    target_eval = torch.stack(
        (
            source_eval[0] @ weights[0],
            source_eval[1] @ weights[1],
        )
    )
    target_fit = target_fit + 0.01 * torch.randn(
        target_fit.shape, generator=generator, dtype=target_fit.dtype
    )
    target_eval = target_eval + 0.01 * torch.randn(
        target_eval.shape, generator=generator, dtype=target_eval.dtype
    )
    return source_fit, target_fit, source_eval, target_eval


def test_centered_kernel_ridge_known_linear_mapping_beats_wrong_layer():
    source_fit, target_fit, source_eval, target_eval = _linear_ridge_fixture()
    result = metrics.centered_kernel_ridge_predictability(
        source_fit, target_fit, source_eval, target_eval, torch
    )
    assert result["k_r2"].shape == (2, 2)
    assert result["v_r2"].shape == (2, 2)
    assert result["k_r2"][0, 0] > 0.98
    assert result["v_r2"][0, 0] > 0.98
    assert result["k_r2"][1, 1] > result["k_r2"][0, 1] + 0.5
    assert result["v_r2"][1, 1] > result["v_r2"][0, 1] + 0.5
    assert bool(torch.isfinite(result["k_r2"]).all())
    assert bool(torch.isfinite(result["v_r2"]).all())


def test_candidate_zero_duplicate_anchor_exactly_matches_anchor_only():
    source_fit, target_fit, source_eval, target_eval = _linear_ridge_fixture()
    result = metrics.centered_kernel_ridge_predictability(
        source_fit, target_fit, source_eval, target_eval, torch
    )
    assert torch.allclose(result["k_r2"][0], result["anchor_k_r2"], atol=1e-12)
    assert torch.allclose(result["v_r2"][0], result["anchor_v_r2"], atol=1e-12)
    assert float(result["lambdas"][0]) == pytest.approx(
        2.0 * result["anchor_lambda"], rel=1e-12
    )


def test_ridge_fit_statistics_and_operators_do_not_use_target_eval():
    source_fit, target_fit, source_eval, target_eval = _linear_ridge_fixture()
    fitted = metrics.fit_centered_kernel_ridge(source_fit, target_fit, torch)
    means = fitted.source_means.clone()
    stds = fitted.source_stds.clone()
    target_means = fitted.target_means.clone()
    operators = fitted.inverse_operators.clone()
    lambdas = fitted.lambdas.clone()
    first = metrics.evaluate_centered_kernel_ridge(
        fitted, source_eval, target_eval, torch
    )
    changed_eval = target_eval + torch.randn_like(target_eval) * 10
    second = metrics.evaluate_centered_kernel_ridge(
        fitted, source_eval, changed_eval, torch
    )
    assert torch.equal(fitted.source_means, means)
    assert torch.equal(fitted.source_stds, stds)
    assert torch.equal(fitted.target_means, target_means)
    assert torch.equal(fitted.inverse_operators, operators)
    assert torch.equal(fitted.lambdas, lambdas)
    assert not torch.equal(first["k_r2"], second["k_r2"])


def test_ridge_unequal_widths_are_finite_and_fixed_statistics_are_clamped():
    generator = torch.Generator().manual_seed(202)
    source_fit = torch.randn(3, 12, 5, generator=generator)
    source_fit[2, :, 4] = 3.0
    target_fit = torch.randn(2, 12, 8, generator=generator)
    source_eval = torch.randn(3, 7, 5, generator=generator)
    target_eval = torch.randn(2, 7, 8, generator=generator)
    fitted = metrics.fit_centered_kernel_ridge(source_fit, target_fit, torch)
    assert float(fitted.source_stds[2, 0, 4]) == pytest.approx(1e-6)
    result = metrics.evaluate_centered_kernel_ridge(
        fitted, source_eval, target_eval, torch
    )
    assert result["k_r2"].shape == (3, 2)
    assert result["v_r2"].shape == (3, 2)
    assert bool(torch.isfinite(result["lambdas"]).all())


def test_ridge_optional_document_macro_scores_preserve_per_document_matrices():
    source_fit, target_fit, source_eval, target_eval = _linear_ridge_fixture()
    result = metrics.centered_kernel_ridge_predictability(
        source_fit,
        target_fit,
        source_eval,
        target_eval,
        torch,
        samples_per_document=8,
    )
    assert result["documents"] == 3
    assert result["samples_per_document"] == 8
    assert result["document_k_r2"].shape == (3, 2, 2)
    assert result["document_v_r2"].shape == (3, 2, 2)
    assert result["document_anchor_k_r2"].shape == (3, 2)
    assert torch.equal(result["k_r2"], result["document_k_r2"].mean(dim=0))
    assert torch.equal(result["v_r2"], result["document_v_r2"].mean(dim=0))
    assert result["pooled_k_r2"].shape == (2, 2)
    with pytest.raises(ValueError, match="equal nonempty documents"):
        metrics.evaluate_centered_kernel_ridge(
            metrics.fit_centered_kernel_ridge(source_fit, target_fit, torch),
            source_eval,
            target_eval,
            torch,
            samples_per_document=7,
        )


def test_ridge_rejects_odd_target_width_and_constant_heldout_target():
    source_fit = torch.randn(1, 8, 3)
    with pytest.raises(ValueError, match="full K/V"):
        metrics.fit_centered_kernel_ridge(
            source_fit, torch.randn(1, 8, 5), torch
        )
    target_fit = torch.zeros(1, 8, 4)
    fitted = metrics.fit_centered_kernel_ridge(source_fit, target_fit, torch)
    with pytest.raises(ValueError, match="variance is zero"):
        metrics.evaluate_centered_kernel_ridge(
            fitted, torch.randn(1, 4, 3), torch.zeros(1, 4, 4), torch
        )


def _masked_ridge_fixture():
    generator = torch.Generator().manual_seed(505)
    source_fit = torch.randn(2, 16, 4, generator=generator, dtype=torch.float64)
    source_eval = torch.randn(2, 8, 4, generator=generator, dtype=torch.float64)
    target_fit = torch.randn(2, 16, 6, generator=generator, dtype=torch.float64)
    target_eval = torch.randn(2, 8, 6, generator=generator, dtype=torch.float64)
    target_fit[0, :, :3] = torch.tensor([1.0, -2.0, 3.0])
    target_eval[0, :, :3] = torch.tensor([1.0, -2.0, 3.0])
    return source_fit, target_fit, source_eval, target_eval


def test_masked_ridge_constant_fit_channel_is_null_with_raw_errors_and_fixed_half_weight():
    source_fit, target_fit, source_eval, target_eval = _masked_ridge_fixture()
    fitted = metrics.fit_centered_kernel_ridge_with_mask(source_fit, target_fit, torch)
    result = metrics.evaluate_centered_kernel_ridge_with_mask(
        fitted, source_eval, target_eval, torch, samples_per_document=4
    )
    assert result["fit_channel_defined"] == {"k": [False, True], "v": [True, True]}
    assert result["unsupported_outer_variation"] is False
    assert all(row[0] is None for row in result["k_r2"])
    assert result["anchor_k_r2"][0] is None
    assert all(row[0] == pytest.approx(0.0) for row in result["k_squared_error"])
    assert result["fit_constant_expected_values"]["k"][0] == pytest.approx([1, -2, 3])
    selection = metrics.equal_weight_masked_selection_score(result)
    for source in range(2):
        expected = (result["v_r2"][source][0] - result["anchor_v_r2"][0]) / 2
        assert selection["scores"][source][0] == pytest.approx(expected)
    assert selection["informative_k_layers"] == 1
    assert selection["informative_v_layers"] == 2
    assert selection["weighting"] == "fixed_equal_k_v_constant_channel_zero_term"
    expected_macro = torch.tensor(result["document_v_r2"], dtype=torch.float64).mean(dim=0)
    assert torch.allclose(torch.tensor(result["v_r2"], dtype=torch.float64), expected_macro)
    assert any(
        abs(result["v_r2"][source][target] - result["pooled_v_r2"][source][target]) > 1e-12
        for source in range(2) for target in range(2)
    )
    expected_anchor_macro = torch.tensor(
        result["document_anchor_v_r2"], dtype=torch.float64
    ).mean(dim=0)
    assert torch.allclose(
        torch.tensor(result["anchor_v_r2"], dtype=torch.float64), expected_anchor_macro
    )
    json.dumps(result, allow_nan=False)


def test_masked_ridge_fit_constant_outer_variation_is_explicitly_unsupported():
    source_fit, target_fit, source_eval, target_eval = _masked_ridge_fixture()
    target_eval[0, 0, 0] += 0.5
    fitted = metrics.fit_centered_kernel_ridge_with_mask(source_fit, target_fit, torch)
    result = metrics.evaluate_centered_kernel_ridge_with_mask(
        fitted, source_eval, target_eval, torch
    )
    assert result["unsupported_outer_variation"] is True
    assert result["unsupported_outer_variation_channels"] == [
        {"target_layer": 0, "channel": "k",
         "evaluation_within_centered_energy": pytest.approx(0.21875),
         "evaluation_fit_mean_deviation_energy": pytest.approx(0.03125),
         "evaluation_relative_fit_mean_energy": pytest.approx(0.25)}
    ]
    assert result["k_r2"][0][0] is None
    assert result["k_squared_error"][0][0] > 0


def test_masked_ridge_constant_shift_from_fit_mean_is_unsupported_without_variance():
    source_fit, target_fit, source_eval, target_eval = _masked_ridge_fixture()
    target_eval[0, :, :3] += 0.25
    fitted = metrics.fit_centered_kernel_ridge_with_mask(source_fit, target_fit, torch)
    result = metrics.evaluate_centered_kernel_ridge_with_mask(
        fitted, source_eval, target_eval, torch
    )
    failure = result["unsupported_outer_variation_channels"][0]
    assert failure["target_layer"] == 0 and failure["channel"] == "k"
    assert failure["evaluation_within_centered_energy"] == pytest.approx(0.0)
    assert failure["evaluation_fit_mean_deviation_energy"] > 0
    assert failure["evaluation_relative_fit_mean_energy"] > 0


def test_masked_ridge_refit_requires_exact_mask_and_constant_expected_values():
    source_fit, target_fit, _source_eval, _target_eval = _masked_ridge_fixture()
    reference = metrics.fit_centered_kernel_ridge_with_mask(source_fit, target_fit, torch)
    refit = metrics.fit_centered_kernel_ridge_with_mask(
        torch.cat((source_fit, source_fit), dim=1),
        torch.cat((target_fit, target_fit), dim=1),
        torch,
    )
    evidence = metrics.assert_masked_ridge_policy_matches(reference, refit, torch)
    assert evidence["matches"] is True
    assert evidence["fit_channel_defined"] == {"k": [False, True], "v": [True, True]}

    shifted = torch.cat((target_fit, target_fit), dim=1)
    shifted[0, :, :3] += 0.25
    changed = metrics.fit_centered_kernel_ridge_with_mask(
        torch.cat((source_fit, source_fit), dim=1), shifted, torch
    )
    with pytest.raises(ValueError, match="expected value changed"):
        metrics.assert_masked_ridge_policy_matches(reference, changed, torch)
