from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from router.research.real_kv_transfer.split_gpu_ttft_cost import (
    DEFAULT_PREFIX_LENGTHS,
    _add_derived_metrics,
    _dollars_per_1000,
    _validate_args,
    empirical_break_even,
    parse_args,
)


def _cell(prefix: int, native: float, mapped: float) -> dict:
    return {
        "prefix_length": prefix,
        "methods": {
            "target_native": {
                "e2e": {"p50_ms": native},
                "source_gpu_p50_ms": 0.0,
                "target_gpu_p50_ms": native,
                "source_gpu_mean_ms": 0.0,
                "target_gpu_mean_ms": native + 10.0,
            },
            "mapped_ridge": {
                "e2e": {"p50_ms": mapped},
                "source_gpu_p50_ms": 10.0,
                "target_gpu_p50_ms": mapped - 10.0,
                "source_gpu_mean_ms": 12.0,
                "target_gpu_mean_ms": mapped - 7.0,
            },
        },
    }


def test_default_prefixes_match_public_h100_plan() -> None:
    assert DEFAULT_PREFIX_LENGTHS == (128, 512, 2048, 4096, 8192, 16384)


def test_derived_cost_and_speedup_are_separate_from_timings() -> None:
    cells = [_cell(128, native=100.0, mapped=80.0)]
    _add_derived_metrics(cells, hourly_price=3.0)
    mapped = cells[0]["methods"]["mapped_ridge"]
    assert mapped["absolute_ms_saved_vs_target_native_p50"] == 20.0
    assert mapped["speedup_vs_target_native_p50"] == pytest.approx(1.25)
    assert mapped["total_gpu_seconds_per_request_p50"] == pytest.approx(0.08)
    assert mapped["gpu_seconds_p50"] == {
        "source_gpu_seconds": pytest.approx(0.01),
        "target_gpu_seconds": pytest.approx(0.07),
        "total_gpu_seconds": pytest.approx(0.08),
    }
    assert mapped["total_gpu_seconds_per_request_mean"] == pytest.approx(0.085)
    assert mapped["dollars_per_1000_requests"] == pytest.approx(_dollars_per_1000(0.08, 3.0))
    assert mapped["dollars_per_1000_requests_mean"] == pytest.approx(_dollars_per_1000(0.085, 3.0))
    assert mapped["active_compute_cost"]["total_gpu_seconds_p50"] == pytest.approx(0.08)
    assert mapped["reserved_capacity_cost"]["total_gpu_seconds_p50"] == pytest.approx(0.16)
    assert mapped["reserved_capacity_cost"]["dollars_per_1000_requests_p50"] == pytest.approx(
        _dollars_per_1000(0.16, 3.0)
    )


def test_cost_does_not_double_count_already_summed_gpu_seconds() -> None:
    assert _dollars_per_1000(1.0, 3.6) == pytest.approx(1.0)
    assert _dollars_per_1000(1.0, 3.6, 2) == pytest.approx(1.0)


def test_empirical_break_even_interpolates_first_crossover() -> None:
    cells = [_cell(128, 100.0, 120.0), _cell(512, 100.0, 90.0)]
    _add_derived_metrics(cells, hourly_price=0.0)
    result = empirical_break_even(cells, "mapped_ridge")
    assert result["status"] == "crossover"
    assert result["prefix_length"] == 512
    assert result["interpolated_prefix_length"] == pytest.approx(384.0)


def test_empirical_break_even_reports_no_crossover() -> None:
    cells = [_cell(128, 100.0, 130.0), _cell(512, 100.0, 110.0)]
    _add_derived_metrics(cells, hourly_price=0.0)
    result = empirical_break_even(cells, "mapped_ridge")
    assert result == {
        "status": "no_crossover",
        "best_observed_prefix_length": 512,
        "best_observed_saved_ms": -10.0,
    }


def test_validate_args_rejects_non_public_repetition_count(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    mapper = tmp_path / "mapper.pt"
    cfg.write_text("x")
    mapper.write_text("x")
    args = argparse.Namespace(
        warmups=0,
        repetitions=29,
        prefix_lengths=[128, 512],
        source_device="cuda:0",
        target_device="cuda:1",
        config=cfg,
        ridge_mapper=mapper,
        ridge_nn_checkpoint=None,
        h100_hourly_price=2.0,
    )
    with pytest.raises(ValueError, match=">= 30"):
        _validate_args(args)


def test_parse_args_rejects_same_device(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    mapper = tmp_path / "mapper.pt"
    out = tmp_path / "out.json"
    cfg.write_text("x")
    mapper.write_text("x")
    with pytest.raises(SystemExit):
        parse_args([
            "--config", str(cfg),
            "--ridge-mapper", str(mapper),
            "--output", str(out),
            "--source-device", "cuda:0",
            "--target-device", "cuda:0",
        ])
