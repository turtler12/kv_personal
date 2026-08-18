from __future__ import annotations

import types

from router.research.real_kv_transfer.four_way_ttft import (
    _cuda_peak_report,
    _legacy_cache,
)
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
