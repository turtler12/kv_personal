"""QA benchmark registry.

To ADD a benchmark: drop a `kvt/benchmarks/<name>.py` that calls `register(mc_benchmark(...))`.
It auto-registers on import (no edits here), and `--benchmarks <name>` / heatmaps pick it up.
See README.md for a copy-paste template.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Sequence

from .spec import BENCHMARKS, BenchmarkRow, BenchmarkSpec, load_benchmark_rows, mc_benchmark, register

# Auto-import every benchmark module in this package so each self-registers.
for _info in pkgutil.iter_modules(__path__):
    if _info.name not in {"spec"}:
        importlib.import_module(f"{__name__}.{_info.name}")


def list_benchmarks() -> list[str]:
    return sorted(BENCHMARKS)


def get_specs(names: Sequence[str]) -> list[BenchmarkSpec]:
    specs: list[BenchmarkSpec] = []
    for name in names:
        try:
            specs.append(BENCHMARKS[name])
        except KeyError:
            raise KeyError(
                f"unknown benchmark {name!r}; available: {', '.join(sorted(BENCHMARKS))}"
            ) from None
    return specs


__all__ = [
    "BENCHMARKS", "BenchmarkRow", "BenchmarkSpec", "get_specs", "list_benchmarks",
    "load_benchmark_rows", "mc_benchmark", "register",
]
