from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "diagnose_first_source", HERE / "diagnose_first_source.py"
)
assert SPEC is not None and SPEC.loader is not None
diagnostic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnostic)


def test_layer_statistics_distinguishes_constant_and_varying_layers():
    varying = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    constant = torch.ones(4, 5, dtype=torch.float32)
    rows = diagnostic.layer_statistics(torch.stack((constant, varying)), torch)
    assert rows[0]["centered_energy_float64"] == 0
    assert rows[0]["centered_gram_norm_float32_path"] == 0
    assert rows[0]["centered_gram_norm_float64_reference"] == 0
    assert rows[1]["centered_energy_float64"] > 0
    assert rows[1]["centered_gram_norm_float32_path"] > 0
    assert rows[1]["centered_gram_norm_float64_reference"] > 0


def test_layer_statistics_exposes_float32_cancellation_against_float64_reference():
    base = torch.tensor(1e8, dtype=torch.float64)
    offsets = torch.arange(16, dtype=torch.float64).reshape(4, 4)
    rows = diagnostic.layer_statistics((base + offsets).unsqueeze(0), torch)
    assert rows[0]["centered_gram_norm_float64_reference"] > 0
    assert rows[0]["centered_gram_norm_float32_path"] >= 0
    assert rows[0]["finite"] is True


def test_alignment_statistics_reports_zero_mass_and_support():
    weights = torch.tensor([[0.25, 0.75, 0.0], [0.0, 0.0, 0.0]])
    result = diagnostic.alignment_statistics(weights, torch)
    assert result["shape"] == [2, 3]
    assert result["row_mass_maximum"] == pytest.approx(1.0)
    assert result["zero_mass_rows"] == 1
    assert result["row_nonzero_minimum"] == 0
    assert result["row_nonzero_maximum"] == 2


def test_nonfinite_layer_is_reported_without_tensor_output():
    value = torch.ones(1, 4, 3)
    value[0, 0, 0] = float("nan")
    row = diagnostic.layer_statistics(value, torch)[0]
    assert row["finite"] is False
    assert row["minimum"] is None
    assert row["centered_energy_float64"] is None
