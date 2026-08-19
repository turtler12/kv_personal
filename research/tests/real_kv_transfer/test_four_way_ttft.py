from __future__ import annotations

import types
from pathlib import Path

from router.research.real_kv_transfer.four_way_ttft import (
    _cache_nbytes,
    _cuda_peak_report,
    _legacy_cache,
    _phase_gpu_seconds,
    _timing_metrics,
    parse_args,
)
from router.research.real_kv_transfer.latency import PhaseTimingSummary
from router.research.real_kv_transfer.mapper import CacheLayer


class _FakeCuda:
    def __init__(self, *, available: bool = True) -> None:
        self.available = available
        self.reset_called = False
        self.synchronized: list[str] = []

    def is_available(self) -> bool:
        return self.available

    def synchronize(self, device: str) -> None:
        self.synchronized.append(device)

    def reset_peak_memory_stats(self, device: str) -> None:
        assert device == "cuda:0"
        self.reset_called = True

    def max_memory_allocated(self, device: str) -> int:
        assert device == "cuda:0"
        return 1500


def test_cuda_peak_report_records_absolute_and_incremental_peak() -> None:
    fake_cuda = _FakeCuda()
    torch = types.SimpleNamespace(cuda=fake_cuda)
    called = False

    def method() -> object:
        nonlocal called
        called = True
        return object()

    report = _cuda_peak_report(torch, "cuda:0", 1000, method)

    assert called
    assert fake_cuda.reset_called
    assert fake_cuda.synchronized == ["cuda:0", "cuda:0"]
    assert report == {
        "peak_allocated_bytes": 1500,
        "incremental_peak_allocated_bytes": 500,
        "baseline_allocated_bytes": 1000,
    }


def test_cuda_peak_report_is_null_for_non_cuda_without_calling_method() -> None:
    torch = types.SimpleNamespace(cuda=_FakeCuda(available=False))

    def method() -> object:
        raise AssertionError("non-CUDA path must not execute benchmark method")

    assert _cuda_peak_report(torch, "cpu", 123, method) == {
        "peak_allocated_bytes": None,
        "incremental_peak_allocated_bytes": None,
        "baseline_allocated_bytes": 123,
    }


def test_legacy_cache_converts_mapper_cache_layers_for_boundary_decode() -> None:
    key, value = object(), object()

    assert _legacy_cache((CacheLayer(keys=key, values=value),)) == ((key, value),)


class _FakeTensor:
    def __init__(self, numel: int, element_size: int) -> None:
        self._numel = numel
        self._element_size = element_size

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return self._element_size


def test_cache_nbytes_sums_keys_and_values() -> None:
    cache = (
        CacheLayer(keys=_FakeTensor(3, 2), values=_FakeTensor(5, 2)),
        CacheLayer(keys=_FakeTensor(7, 4), values=_FakeTensor(11, 4)),
    )

    assert _cache_nbytes(cache) == 3 * 2 + 5 * 2 + 7 * 4 + 11 * 4


def test_timing_metrics_record_ms_saved_and_speedups() -> None:
    native = PhaseTimingSummary.from_samples("target_native", [100.0, 120.0], warmups=1)
    transfer = PhaseTimingSummary.from_samples("direct", [40.0, 60.0], warmups=1)

    metrics = _timing_metrics(native=native, transfer=transfer)

    assert metrics["p50_ms"] == 50.0
    assert metrics["p95_ms"] == transfer.p95_ms
    assert metrics["mean_ms"] == 50.0
    assert metrics["ms_saved_p50"] == 60.0
    assert metrics["speedup_p50"] == 2.2


def test_phase_gpu_seconds_marks_source_and_target_residency() -> None:
    summary = PhaseTimingSummary.from_samples("e2e", [25.0], warmups=0)

    assert _phase_gpu_seconds(summary, source=True, target=True) == {
        "source_gpu_seconds_mean": 0.025,
        "target_gpu_seconds_mean": 0.025,
        "total_gpu_seconds_mean": 0.05,
    }


def test_parse_args_defaults_prefixes_and_accepts_split_devices(monkeypatch) -> None:
    output = Path("out/result.json")
    monkeypatch.setattr(
        "sys.argv",
        [
            "four_way_ttft.py",
            "--config",
            "config.yaml",
            "--mapper",
            "mapper.pt",
            "--checkpoint",
            "residual.pt",
            "--output",
            str(output),
            "--source-device",
            "cuda:0",
            "--target-device",
            "cuda:1",
            "--warmups",
            "3",
            "--repetitions",
            "4",
        ],
    )

    args = parse_args()

    assert tuple(args.prefix_lengths) == (128, 512, 2048, 4096, 8192, 16384)
    assert args.source_device == "cuda:0"
    assert args.target_device == "cuda:1"
    assert args.warmups == 3
    assert args.repetitions == 4
