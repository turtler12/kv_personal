"""QA benchmark registry."""

from __future__ import annotations

from collections.abc import Sequence

from .arc import ARC_CHALLENGE_SPEC, ARC_EASY_SPEC
from .hellaswag import HELLASWAG_SPEC
from .piqa import PIQA_SPEC
from .spec import BenchmarkRow, BenchmarkSpec, load_benchmark_rows

BENCHMARKS: dict[str, BenchmarkSpec] = {
    "piqa": PIQA_SPEC,
    "hellaswag": HELLASWAG_SPEC,
    "arc_challenge": ARC_CHALLENGE_SPEC,
    "arc_easy": ARC_EASY_SPEC,
}


def list_benchmarks() -> list[str]:
    return list(BENCHMARKS)


def get_specs(names: Sequence[str]) -> list[BenchmarkSpec]:
    specs: list[BenchmarkSpec] = []
    for name in names:
        try:
            specs.append(BENCHMARKS[name])
        except KeyError:
            raise KeyError(
                f"unknown benchmark {name!r}; available: {', '.join(BENCHMARKS)}"
            ) from None
    return specs


__all__ = [
    "BENCHMARKS",
    "BenchmarkRow",
    "BenchmarkSpec",
    "get_specs",
    "list_benchmarks",
    "load_benchmark_rows",
]
