"""CUDA-synchronized latency helpers for the real Qwen3 KV-transfer POC.

The benchmark helpers do not accept a source-prefill callable. The transfer path
is intentionally scoped to work that begins after the source cache and mapper are
resident: mapping plus target boundary-token decode. This prevents accidentally
charging source prefill to the transfer path.
"""

# Pyright's NumPy 2 overloads and optional torch import expose partially unknown
# implementation types even though public inputs are runtime-checked.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, TypeAlias, TypeVar

import numpy as np

Synchronizer: TypeAlias = Callable[[], None]
Timer: TypeAlias = Callable[[], float]
T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class PhaseTimingSummary:
    """Distribution summary for one measured benchmark phase."""

    phase: str
    warmups: int
    repetitions: int
    samples_ms: tuple[float, ...]
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float

    @classmethod
    def from_samples(
        cls,
        phase: str,
        samples_ms: Sequence[float],
        *,
        warmups: int,
    ) -> PhaseTimingSummary:
        if warmups < 0:
            raise ValueError("warmups must be non-negative")
        samples = np.asarray(tuple(samples_ms), dtype=np.float64)
        if samples.size == 0:
            raise ValueError("at least one measured repetition is required")
        if not np.all(np.isfinite(samples)):
            raise ValueError("latency samples must be finite")
        if np.any(samples < 0.0):
            raise ValueError("latency samples must be non-negative")
        p50, p95, p99 = np.percentile(samples, [50.0, 95.0, 99.0])
        return cls(
            phase=phase,
            warmups=warmups,
            repetitions=int(samples.size),
            samples_ms=tuple(float(value) for value in samples),
            p50_ms=float(p50),
            p95_ms=float(p95),
            p99_ms=float(p99),
            mean_ms=float(np.mean(samples)),
            std_ms=float(np.std(samples)),
            min_ms=float(np.min(samples)),
            max_ms=float(np.max(samples)),
        )

    def to_dict(self, *, include_samples: bool = True) -> dict[str, object]:
        data = asdict(self)
        if not include_samples:
            data.pop("samples_ms")
        return data


@dataclass(frozen=True, slots=True)
class LatencyBenchmarkResult:
    """Explicit latency cell for one prefix length."""

    prefix_length: int
    mapper: PhaseTimingSummary
    boundary: PhaseTimingSummary
    transfer: PhaseTimingSummary
    baseline_prefill: PhaseTimingSummary
    peak_vram_bytes: int | None = None
    cold_mapper_load: PhaseTimingSummary | None = None
    metadata: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if self.prefix_length <= 0:
            raise ValueError("prefix_length must be positive")
        expected = {
            "mapper": self.mapper.phase,
            "boundary": self.boundary.phase,
            "transfer": self.transfer.phase,
            "baseline_prefill": self.baseline_prefill.phase,
        }
        for expected_phase, observed in expected.items():
            if observed != expected_phase:
                raise ValueError(f"expected phase {expected_phase!r}, got {observed!r}")
        if self.peak_vram_bytes is not None and self.peak_vram_bytes < 0:
            raise ValueError("peak_vram_bytes must be non-negative")

    @property
    def speedup_p50(self) -> float:
        return _ratio(self.baseline_prefill.p50_ms, self.transfer.p50_ms)

    @property
    def speedup_p95(self) -> float:
        return _ratio(self.baseline_prefill.p95_ms, self.transfer.p95_ms)

    @property
    def speedup_p99(self) -> float:
        return _ratio(self.baseline_prefill.p99_ms, self.transfer.p99_ms)

    def to_dict(self, *, include_samples: bool = True) -> dict[str, object]:
        return {
            "prefix_length": self.prefix_length,
            "mapper": self.mapper.to_dict(include_samples=include_samples),
            "boundary": self.boundary.to_dict(include_samples=include_samples),
            "transfer": self.transfer.to_dict(include_samples=include_samples),
            "baseline_prefill": self.baseline_prefill.to_dict(include_samples=include_samples),
            "speedup_p50": self.speedup_p50,
            "speedup_p95": self.speedup_p95,
            "speedup_p99": self.speedup_p99,
            "peak_vram_bytes": self.peak_vram_bytes,
            "cold_mapper_load": (
                None
                if self.cold_mapper_load is None
                else self.cold_mapper_load.to_dict(include_samples=include_samples)
            ),
            "metadata": dict(self.metadata or {}),
        }


def torch_cuda_synchronizer(device: object | None = None) -> Synchronizer:
    """Return a lazy torch CUDA synchronizer.

    Importing torch happens only when this function is called. If CUDA is not
    available, the returned callable is a no-op so CPU-only tests can still run.
    """

    torch = _import_torch()
    cuda = getattr(torch, "cuda", None)
    is_available = getattr(cuda, "is_available", None)
    if cuda is None or not callable(is_available) or not bool(is_available()):
        return noop_synchronizer

    def synchronize() -> None:
        cuda.synchronize(device=device)

    return synchronize


def noop_synchronizer() -> None:
    """Synchronization callback for CPU-only tests and non-CUDA runs."""


def synchronized_benchmark(
    fn: Callable[[], object],
    *,
    phase: str,
    warmups: int = 50,
    repetitions: int = 100,
    synchronize: Synchronizer | None = None,
    timer: Timer | None = None,
) -> PhaseTimingSummary:
    """Measure a callable with CUDA synchronization around every invocation."""

    return _benchmark_with_setup(
        setup=None,
        fn=lambda _payload: fn(),
        phase=phase,
        warmups=warmups,
        repetitions=repetitions,
        synchronize=synchronize,
        timer=timer,
    )


def benchmark_transfer_phases(
    *,
    mapper: Callable[[], T],
    boundary: Callable[[T], object],
    baseline_prefill: Callable[[], object],
    prefix_length: int,
    warmups: int = 50,
    repetitions: int = 100,
    synchronize: Synchronizer | None = None,
    timer: Timer | None = None,
    peak_vram_bytes: int | None = None,
    cold_mapper_load: Callable[[], object] | None = None,
    metadata: Mapping[str, object] | None = None,
) -> LatencyBenchmarkResult:
    """Benchmark mapper, boundary, transfer-total, and target-prefill phases.

    ``mapper`` must start from an already-resident source cache. The helper never
    invokes source prefill and has no parameter for it. Boundary-only timing calls
    ``mapper`` as setup outside the timed window, then synchronizes immediately
    before measuring ``boundary(mapped_cache)``.
    """

    if prefix_length <= 0:
        raise ValueError("prefix_length must be positive")
    mapper_summary = synchronized_benchmark(
        mapper,
        phase="mapper",
        warmups=warmups,
        repetitions=repetitions,
        synchronize=synchronize,
        timer=timer,
    )
    boundary_summary = _benchmark_with_setup(
        setup=mapper,
        fn=boundary,
        phase="boundary",
        warmups=warmups,
        repetitions=repetitions,
        synchronize=synchronize,
        timer=timer,
    )

    def transfer_once() -> object:
        mapped_cache = mapper()
        return boundary(mapped_cache)

    transfer_summary = synchronized_benchmark(
        transfer_once,
        phase="transfer",
        warmups=warmups,
        repetitions=repetitions,
        synchronize=synchronize,
        timer=timer,
    )
    baseline_summary = synchronized_benchmark(
        baseline_prefill,
        phase="baseline_prefill",
        warmups=warmups,
        repetitions=repetitions,
        synchronize=synchronize,
        timer=timer,
    )
    cold_summary = None
    if cold_mapper_load is not None:
        cold_summary = synchronized_benchmark(
            cold_mapper_load,
            phase="cold_mapper_load",
            warmups=warmups,
            repetitions=repetitions,
            synchronize=synchronize,
            timer=timer,
        )
    return LatencyBenchmarkResult(
        prefix_length=prefix_length,
        mapper=mapper_summary,
        boundary=boundary_summary,
        transfer=transfer_summary,
        baseline_prefill=baseline_summary,
        peak_vram_bytes=peak_vram_bytes,
        cold_mapper_load=cold_summary,
        metadata=metadata,
    )


def select_prefix_result(
    results: LatencyBenchmarkResult | Sequence[LatencyBenchmarkResult],
    *,
    prefix_length: int,
) -> LatencyBenchmarkResult:
    """Select one latency cell by prefix length."""

    if isinstance(results, LatencyBenchmarkResult):
        if results.prefix_length != prefix_length:
            raise ValueError(
                f"latency result prefix {results.prefix_length} does not match {prefix_length}"
            )
        return results
    for result in results:
        if result.prefix_length == prefix_length:
            return result
    raise ValueError(f"no latency result for prefix length {prefix_length}")


def _benchmark_with_setup(
    *,
    setup: Callable[[], T] | None,
    fn: Callable[[T], object],
    phase: str,
    warmups: int,
    repetitions: int,
    synchronize: Synchronizer | None,
    timer: Timer | None,
) -> PhaseTimingSummary:
    if warmups < 0:
        raise ValueError("warmups must be non-negative")
    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    sync = synchronize or noop_synchronizer
    clock = timer or time.perf_counter

    for _ in range(warmups):
        _run_once(setup=setup, fn=fn, synchronize=sync, timer=clock, measure=False)

    samples_ms: list[float] = []
    for _ in range(repetitions):
        elapsed = _run_once(setup=setup, fn=fn, synchronize=sync, timer=clock, measure=True)
        samples_ms.append(elapsed * 1_000.0)
    return PhaseTimingSummary.from_samples(phase, samples_ms, warmups=warmups)


def _run_once(
    *,
    setup: Callable[[], T] | None,
    fn: Callable[[T], object],
    synchronize: Synchronizer,
    timer: Timer,
    measure: bool,
) -> float:
    payload = setup() if setup is not None else None
    synchronize()
    start = timer() if measure else 0.0
    fn(payload)  # type: ignore[arg-type]
    synchronize()
    if not measure:
        return 0.0
    end = timer()
    elapsed = end - start
    if elapsed < 0.0:
        raise ValueError("timer moved backwards")
    return elapsed


def _ratio(numerator: float, denominator: float) -> float:
    if denominator == 0.0:
        return math.inf if numerator > 0.0 else math.nan
    return float(numerator / denominator)


def _import_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - depends on optional env
        raise RuntimeError("torch is required only for CUDA synchronization") from exc
    return torch
