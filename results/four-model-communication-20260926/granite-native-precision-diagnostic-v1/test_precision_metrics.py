import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import precision_metrics as metrics


def test_logit_summary_and_matched_comparison_are_exact_and_finite():
    generator = torch.Generator().manual_seed(11)
    historical = torch.randn(1, 64, 17, generator=generator)
    bf16 = historical.clone()
    bf16[:, :, 3] += 0.2
    targets = [index % 17 for index in range(64)]
    summary = metrics.summarize_logits(historical, targets, torch)
    comparison = metrics.compare_logits(historical, bf16, targets, torch)
    assert summary["shape"] == [1, 64, 17]
    assert len(summary["gold_log_probabilities"]) == 64
    assert len(summary["top2_ids"]) == 64
    assert comparison["maximum_absolute_logit_delta"] == pytest.approx(0.2)
    assert len(comparison["argmax_agreement"]) == 64
    json.dumps({"summary": summary, "comparison": comparison}, allow_nan=False)


def test_tensor_digest_binds_shape_dtype_and_values():
    value = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    assert metrics.tensor_sha256(value, torch) == metrics.tensor_sha256(
        value.clone(), torch
    )
    assert metrics.tensor_sha256(value, torch) != metrics.tensor_sha256(
        value.double(), torch
    )
    assert metrics.tensor_sha256(value, torch) != metrics.tensor_sha256(
        value.reshape(2, 6), torch
    )


def test_energy_reports_exact_zero_and_nonzero_scalars():
    zero = metrics.tensor_energy(torch.zeros(4, 3), torch)
    assert zero["nonzero"] == 0 and zero["minimum_nonzero_absolute"] is None
    varied = metrics.tensor_energy(
        torch.arange(12, dtype=torch.float32).reshape(4, 3), torch
    )
    assert varied["nonzero"] == 11
    assert varied["centered_energy"] > 0


def test_bootstrap_is_paired_deterministic_and_supports_frozen_buckets():
    values = [float(i - 16) / 100 for i in range(32)]
    first = metrics.paired_bootstrap(values, seed=2026100118, samples=1000)
    second = metrics.paired_bootstrap(values, seed=2026100118, samples=1000)
    assert first == second
    assert metrics.paired_bootstrap(values[:16], seed=1, samples=100)["cases"] == 16
    with pytest.raises(ValueError, match="at least two"):
        metrics.paired_bootstrap(values[:1], seed=1)


def test_energy_centers_token_axis_and_reports_gram_norm():
    activation = torch.arange(24, dtype=torch.float32).reshape(1, 4, 6)
    row = metrics.tensor_energy(activation, torch, gram=True)
    assert row["centered_energy"] > 0
    assert row["centered_gram_norm"] > 0


def test_nonfinite_and_bad_geometry_fail_closed():
    targets = [0] * 64
    with pytest.raises(ValueError, match="finite"):
        metrics.summarize_logits(torch.full((1, 64, 2), float("nan")), targets, torch)
    with pytest.raises(ValueError, match="identical"):
        metrics.compare_logits(
            torch.zeros(1, 64, 2), torch.zeros(1, 63, 2), targets, torch
        )
