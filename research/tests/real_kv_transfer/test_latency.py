"""CPU-only tests for KV-transfer latency helpers."""

# pyright: reportUnknownMemberType=false

from __future__ import annotations

import pytest
from router.research.real_kv_transfer.latency import (
    PhaseTimingSummary,
    benchmark_transfer_phases,
    synchronized_benchmark,
)


class FakeTimer:
    def __init__(self, step_seconds: float = 0.001) -> None:
        self.now = 0.0
        self.step_seconds = step_seconds

    def __call__(self) -> float:
        current = self.now
        self.now += self.step_seconds
        return current


def test_phase_summary_reports_percentiles() -> None:
    summary = PhaseTimingSummary.from_samples("transfer", [1.0, 2.0, 3.0, 4.0], warmups=5)

    assert summary.phase == "transfer"
    assert summary.repetitions == 4
    assert summary.p50_ms == pytest.approx(2.5)
    assert summary.p95_ms == pytest.approx(3.85)
    assert summary.p99_ms == pytest.approx(3.97)


def test_synchronized_benchmark_uses_warmups_repetitions_and_syncs() -> None:
    calls = {"fn": 0, "sync": 0}
    timer = FakeTimer()

    def fn() -> None:
        calls["fn"] += 1

    def sync() -> None:
        calls["sync"] += 1

    summary = synchronized_benchmark(
        fn,
        phase="mapper",
        warmups=3,
        repetitions=4,
        synchronize=sync,
        timer=timer,
    )

    assert calls == {"fn": 7, "sync": 14}
    assert summary.samples_ms == pytest.approx((1.0, 1.0, 1.0, 1.0))


def test_transfer_phase_benchmark_has_explicit_phases_and_excludes_source_prefill() -> None:
    calls = {"mapper": 0, "boundary": 0, "baseline": 0, "sync": 0}
    timer = FakeTimer()

    def mapper() -> str:
        calls["mapper"] += 1
        return "mapped-cache"

    def boundary(cache: str) -> str:
        calls["boundary"] += 1
        assert cache == "mapped-cache"
        return "logits"

    def baseline() -> str:
        calls["baseline"] += 1
        return "target-prefill"

    def sync() -> None:
        calls["sync"] += 1

    result = benchmark_transfer_phases(
        mapper=mapper,
        boundary=boundary,
        baseline_prefill=baseline,
        prefix_length=8192,
        warmups=1,
        repetitions=2,
        synchronize=sync,
        timer=timer,
        peak_vram_bytes=123,
    )

    assert result.prefix_length == 8192
    assert result.mapper.phase == "mapper"
    assert result.boundary.phase == "boundary"
    assert result.transfer.phase == "transfer"
    assert result.baseline_prefill.phase == "baseline_prefill"
    assert result.peak_vram_bytes == 123
    assert result.speedup_p50 == pytest.approx(1.0)
    # mapper phase: 3 calls. boundary setup: 3 calls. transfer total: 3 calls.
    assert calls["mapper"] == 9
    # boundary phase: 3 calls. transfer total: 3 calls.
    assert calls["boundary"] == 6
    assert calls["baseline"] == 3
    assert calls["sync"] == 24
