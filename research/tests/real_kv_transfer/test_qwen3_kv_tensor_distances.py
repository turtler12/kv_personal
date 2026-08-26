from __future__ import annotations

from pathlib import Path

import pytest
import torch

from router.research.real_kv_transfer.mapper import CacheLayer
from router.research.real_kv_transfer.qwen3_kv_tensor_distances import (
    FROZEN_FINEWEB_SAMPLE_OFFSET,
    _stats,
    parse_args,
    tensor_distance_report,
)


def _layer(offset: float = 0.0) -> CacheLayer:
    values = torch.arange(12, dtype=torch.float32).reshape(1, 2, 3, 2) + offset
    return CacheLayer(keys=values, values=values + 1.0)


def test_stats_identity_and_scaled_prediction() -> None:
    target = torch.tensor([1.0, 2.0, 3.0])
    identity = _stats(target, target)
    assert identity == pytest.approx(
        {"nrmse": 0.0, "cosine": 1.0, "residual_target_norm": 0.0, "r2": 1.0}
    )

    scaled = _stats(target * 2, target)
    assert scaled["nrmse"] == pytest.approx(1.0)
    assert scaled["residual_target_norm"] == pytest.approx(1.0)
    assert scaled["cosine"] == pytest.approx(1.0)
    assert scaled["r2"] < 0.0


def test_tensor_distance_report_separates_kv_at_all_granularities() -> None:
    target = (_layer(), _layer(2.0))
    report = tensor_distance_report(target, target)

    assert set(report["aggregate"]) == {"key", "value"}
    assert len(report["per_target_layer"]) == 2
    assert len(report["per_target_layer"][0]["per_kv_head"]) == 2
    assert report["per_target_layer"][1]["target_layer"] == 1
    assert report["aggregate"]["key"]["nrmse"] == pytest.approx(0.0)
    assert report["per_target_layer"][0]["per_kv_head"][1]["value"][
        "r2"
    ] == pytest.approx(1.0)


def test_tensor_distance_report_rejects_unaligned_layers() -> None:
    with pytest.raises(ValueError, match="layer counts differ"):
        tensor_distance_report((_layer(),), (_layer(), _layer()))


def test_cli_freezes_fineweb_offset_and_split_h100_defaults() -> None:
    args = parse_args(
        [
            "--config",
            "config.yaml",
            "--mapper",
            "mapper.pt",
            "--output",
            "metrics.json",
            "--residual-checkpoint",
            "residual.pt",
            "--residual-scale",
            "0.5",
        ]
    )
    assert args.config == Path("config.yaml")
    assert args.residual_checkpoint == Path("residual.pt")
    assert args.residual_scale == pytest.approx(0.5)
    assert args.sample_offset == FROZEN_FINEWEB_SAMPLE_OFFSET == 22_000
    assert args.source_device == "cuda:0"
    assert args.target_device == "cuda:1"
    assert args.local_files_only is True
