from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tools.probe_qwen35_deltanet_components import (
    causal_depthwise_conv1d,
    component_rows,
    document_ranges,
    metric_sums,
    reconstruct_components,
)


def test_document_ranges_are_whole_document_disjoint() -> None:
    splits = document_ranges(3, 2, 4)
    assert list(splits["train"]) == [0, 1, 2]
    assert list(splits["selection"]) == [3, 4]
    assert list(splits["test"]) == [5, 6, 7, 8]
    assert not (set(splits["train"]) & set(splits["selection"]))
    assert not (set(splits["train"]) & set(splits["test"]))
    with pytest.raises(ValueError, match="non-empty"):
        document_ranges(1, 0, 1)


def test_causal_depthwise_conv_matches_manual_full_prefill() -> None:
    projected = torch.tensor([[[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]])
    weight = torch.tensor([[[2.0, 3.0]], [[0.5, 1.0]]])
    actual = causal_depthwise_conv1d(projected, weight, None, torch.nn.functional.silu)
    manual = torch.tensor([[[3.0, 10.0], [8.0, 25.0], [13.0, 40.0]]])
    assert torch.allclose(actual, torch.nn.functional.silu(manual))


def test_reconstruct_components_shapes_and_equations() -> None:
    module = SimpleNamespace(
        activation="silu",
        conv1d=SimpleNamespace(weight=torch.ones(8, 1, 1), bias=None),
        key_dim=2,
        value_dim=4,
        num_k_heads=1,
        num_v_heads=2,
        head_k_dim=2,
        head_v_dim=2,
        A_log=torch.log(torch.tensor([2.0, 3.0])),
        dt_bias=torch.tensor([0.5, -0.5]),
    )
    qkv = torch.arange(16, dtype=torch.float32).reshape(1, 2, 8) / 10
    a = torch.tensor([[[0.0, 1.0], [2.0, 3.0]]])
    b = torch.tensor([[[-1.0, 0.0], [1.0, 2.0]]])
    z = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)
    result = reconstruct_components(module, qkv, a, b, z)

    assert result["q"].shape == (1, 2, 2, 2)
    assert result["k"].shape == (1, 2, 2, 2)
    assert result["v"].shape == (1, 2, 2, 2)
    assert result["a"].shape == (1, 2, 2)
    assert result["z"].shape == (1, 2, 2, 2)
    assert torch.allclose(result["beta"], b.sigmoid())
    expected_g = -module.A_log.exp() * torch.nn.functional.softplus(a + module.dt_bias)
    assert torch.allclose(result["g"], expected_g)
    assert torch.equal(result["q"][:, :, 0], result["q"][:, :, 1])


def test_component_rows_keep_same_layer_band_and_flatten_cells() -> None:
    rows = []
    for document in range(2):
        source = {
            1: {"q": torch.full((1, 2, 2, 3), 10.0 + document)},
            2: {"q": torch.full((1, 2, 2, 3), 20.0 + document)},
        }
        target = {4: {"q": torch.full((1, 2, 3, 3), 30.0 + document)}}
        rows.append({"source": source, "target": target})
    payload = {"source_layers": {4: (1, 2)}, "rows": rows}
    x, y = component_rows(payload, 4, "q", range(2), torch.device("cpu"))

    assert x.shape == (12, 4)
    assert y.shape == (12, 3)
    assert set(x[0].tolist()) == {10.0, 20.0}
    assert torch.all(y[:6] == 30.0)
    assert torch.all(y[6:] == 31.0)


def test_metric_sums_reports_exact_and_mean_baseline_metrics() -> None:
    x = torch.tensor([[1.0], [2.0], [3.0]])
    y = torch.tensor([[2.0], [4.0], [6.0]])
    exact = metric_sums(lambda values: values * 2, x, y, chunk=2)
    mean = metric_sums(lambda values: torch.full_like(values, 4.0), x, y, chunk=2)

    assert exact["nrmse"] == pytest.approx(0.0)
    assert exact["r2"] == pytest.approx(1.0)
    assert exact["cosine"] == pytest.approx(1.0)
    assert exact["rows"] == 3
    assert mean["r2"] == pytest.approx(0.0)
