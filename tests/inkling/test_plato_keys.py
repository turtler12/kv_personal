"""Check row-vector rotation direction and inference-only affine calibration."""

import pytest
import torch

from scripts.inkling_plato_keys import fit_maps, predict, state_metrics


def test_rotation_recovers_unseen_rows_with_scale_and_offset():
    torch.manual_seed(7)
    source = torch.randn(600, 2, 16)
    rotation = torch.linalg.qr(torch.randn(16, 16)).Q
    offset = torch.randn(16)
    target = 2 * source[:, 1] @ rotation + offset
    joint = (target - 3) * 0.4
    candidates, info = fit_maps(source[:500], target[:500], joint[:500], 1)
    actual = predict(candidates["procrustes"], source[500:], joint[500:])
    assert state_metrics(actual, target[500:])["relative_mse"] < 1e-12
    assert info["orthogonality_max_error"] < 1e-12
    torch.testing.assert_close(predict(candidates["joint_scaled"], source[500:], joint[500:]), target[500:])
    assert predict(candidates["ridge"], source[500:], joint[500:]).shape == target[500:].shape


def test_squared_relative_error_and_cosine_have_different_meanings():
    target = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    metrics = state_metrics(2 * target, target)
    assert metrics["relative_mse"] == pytest.approx(1)
    assert metrics["mean_cosine"] == pytest.approx(1)
    assert metrics["rms_norm_ratio"] == pytest.approx(2)


def test_baseline_requires_explicit_prediction():
    with pytest.raises(ValueError, match="baseline prediction"):
        predict({"kind": "baseline"}, None, None)


def test_provenance_allows_run_receipts_but_checks_model_revision():
    from copy import deepcopy

    from scripts.inkling_plato_keys import compatible_provenance

    left = {
        "mini": {"revision": "pinned"},
        "capture": {
            "revision": "fit",
            "settings": {
                "mini": {"split": "train", "capture_revision": "fit", "precision": "bf16"},
                "small": {"split": "train", "capture_revision": "fit"},
            },
        },
    }
    right = deepcopy(left)
    right["capture"]["revision"] = "holdout"
    right["capture"]["settings"]["mini"]["split"] = "selection"
    right["capture"]["settings"]["small"]["capture_revision"] = "holdout"
    assert compatible_provenance(left, right)
    right["mini"]["revision"] = "different"
    assert not compatible_provenance(left, right)
