from __future__ import annotations

import pytest
import torch

from tools.probe_qwen35_component_replay import (
    _finish_metric,
    _metric_accumulator,
    _update_metric,
)


def test_replay_metric_accumulates_multiple_documents() -> None:
    accumulator = _metric_accumulator()
    _update_metric(accumulator, torch.tensor([2.0, 4.0]), torch.tensor([1.0, 2.0]))
    _update_metric(accumulator, torch.tensor([3.0]), torch.tensor([3.0]))
    metric = _finish_metric(accumulator)

    assert metric["nrmse"] == pytest.approx((5.0 / 14.0) ** 0.5)
    assert metric["reference_energy"] == pytest.approx(14.0)
    assert 0.0 < metric["cosine"] <= 1.0
