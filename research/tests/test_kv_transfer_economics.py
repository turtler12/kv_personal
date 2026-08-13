"""Tests for the public KV-transfer economics calculator."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
from router.research.kv_transfer_economics import (
    QWEN3_14B,
    QWEN3_32B,
    build_report,
    kv_cache_bytes,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODULE = "router.research.kv_transfer_economics"


def _assert_range(actual: dict[str, float], low: float, high: float) -> None:
    assert math.isclose(actual["low"], low, rel_tol=1e-8)
    assert math.isclose(actual["high"], high, rel_tol=1e-8)


def test_100k_cache_sizes_match_qwen3_gqa_shapes() -> None:
    assert kv_cache_bytes(100_000, QWEN3_14B) == 16_384_000_000
    assert kv_cache_bytes(100_000, QWEN3_32B) == 26_214_400_000


@pytest.mark.parametrize("tokens", (0, -1))
def test_cache_size_rejects_non_positive_tokens(tokens: int) -> None:
    with pytest.raises(ValueError, match="tokens must be positive"):
        kv_cache_bytes(tokens, QWEN3_14B)


def test_100k_report_reproduces_planning_costs_and_break_even() -> None:
    report = build_report(tokens=100_000, gpu_count=8, gpu_hourly_usd=4.0)

    assert report["status"] == "planning_extrapolation"
    assert report["assumptions"]["source_prefill_is_sunk"] is True
    assert report["assumptions"]["output_decode_excluded"] is True
    _assert_range(report["conventional_reprefill"]["seconds"], 29.6601032943, 42.2156727936)
    _assert_range(report["conventional_reprefill"]["cost_usd"], 0.2636453626, 0.3752504248)
    _assert_range(report["kv_transfer"]["hot_seconds"], 0.8251577738, 0.8471679688)
    _assert_range(report["kv_transfer"]["hot_cost_usd"], 0.0073347358, 0.0075303819)
    _assert_range(report["kv_transfer"]["cold_total_cost_usd"], 0.0080458469, 0.0089526042)
    _assert_range(report["comparison"]["speedup"], 35.0108884995, 51.1607284467)
    _assert_range(report["comparison"]["cost_reduction_fraction"], 0.9714374572, 0.9804537576)
    assert math.isclose(report["one_time_mapper_fit"]["cost_usd"], 27.7333333333, rel_tol=1e-9)
    assert report["one_time_mapper_fit"]["break_even_switches"] == {
        "low_switches": 76,
        "high_switches": 109,
    }
    _assert_range(report["cross_host"]["total_cost_usd_before_fit"], 0.1828255802, 0.1830212264)


def test_32k_report_uses_measured_paper_anchor_without_extrapolation() -> None:
    report = build_report(tokens=32_768)

    assert report["status"] == "measured_latency_anchor"
    _assert_range(report["conventional_reprefill"]["seconds"], 6.9753, 6.9753)
    _assert_range(report["kv_transfer"]["hot_seconds"], 0.2776, 0.2776)
    assert report["measured_evidence"]["maximum_measured_tokens"] == 32_768


def test_non_anchor_status_distinguishes_interpolation_from_extrapolation() -> None:
    assert build_report(tokens=16_384)["status"] == "planning_interpolation"
    assert build_report(tokens=100_000)["status"] == "planning_extrapolation"


def test_runtime_gpu_cost_changes_do_not_rewrite_measured_fit_hardware() -> None:
    eight_gpu = build_report(tokens=100_000, gpu_count=8)
    four_gpu = build_report(tokens=100_000, gpu_count=4)

    assert math.isclose(
        four_gpu["kv_transfer"]["hot_cost_usd"]["low"],
        eight_gpu["kv_transfer"]["hot_cost_usd"]["low"] / 2,
    )
    assert four_gpu["one_time_mapper_fit"]["gpu_count"] == 8
    assert (
        four_gpu["one_time_mapper_fit"]["cost_usd"] == eight_gpu["one_time_mapper_fit"]["cost_usd"]
    )


def test_public_json_cli_emits_machine_readable_100k_report() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            _MODULE,
            "--tokens",
            "100000",
            "--gpu-count",
            "8",
            "--gpu-hourly-usd",
            "4",
            "--json",
        ],
        cwd=_REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["schema_version"] == "trustrouter.kv-transfer-economics.v1"
    assert report["cache"]["source_bytes"] == 16_384_000_000
    assert report["cache"]["target_bytes"] == 26_214_400_000
    assert report["status"] == "planning_extrapolation"
    assert "extrapolated" in report["limitations"][0]


def test_public_cli_rejects_invalid_inputs() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", _MODULE, "--tokens", "0", "--json"],
        cwd=_REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 2
    assert "positive integer" in completed.stderr
    assert completed.stdout == ""
