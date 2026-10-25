"""Fast data builds: the helpers every builder shares (docs/DATA.md).

* :func:`pmap`: ordered map over forked workers (inputs reach workers by fork, never pickled); serial for few items.
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any, TypeVar

__all__ = ["default_jobs", "pmap"]

T = TypeVar("T")
R = TypeVar("R")
MAX_JOBS = 32


def default_jobs() -> int:
    """``min(cores, 32)``: every builder's default ``--jobs``."""
    return max(1, min(os.cpu_count() or 1, MAX_JOBS))


_WORK: tuple[Callable[[Any], Any], Sequence[Any]] | None = None


def _one(i: int) -> Any:
    assert _WORK is not None
    fn, items = _WORK
    return fn(items[i])


def pmap(fn: Callable[[T], R], items: Sequence[T], jobs: int | None = None, *, min_per_job: int = 4) -> list[R]:
    """``[fn(x) for x in items]`` over ``jobs`` forked workers (default :func:`default_jobs`), in item order."""
    global _WORK
    jobs = default_jobs() if jobs is None else jobs
    jobs = min(jobs, len(items) // max(1, min_per_job))
    if jobs <= 1:
        return [fn(x) for x in items]
    if _WORK is not None:                     # nested call inside a worker: stay serial
        return [fn(x) for x in items]
    _WORK = (fn, items)
    try:
        with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("fork")) as pool:
            return list(pool.map(_one, range(len(items)), chunksize=max(1, len(items) // (8 * jobs))))
    finally:
        _WORK = None
