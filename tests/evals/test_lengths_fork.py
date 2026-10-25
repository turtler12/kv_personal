"""``kvt.evals.lengths.fork_map``: forked workers return what a loop would, in item order."""

from __future__ import annotations

from kvt.evals.base import BenchItem
from kvt.evals.lengths import fork_map


def test_fork_map_equals_a_loop() -> None:
    items = [BenchItem(id=f"i{i}", doc="d", context="", question=str(i), options=(), gold="") for i in range(100)]
    fn = lambda it: (it.id, len(it.question) * 7)   # noqa: E731 - a closure: workers inherit it by fork
    assert fork_map(fn, items, 4) == [fn(it) for it in items]
    assert fork_map(fn, items[:10]) == [fn(it) for it in items[:10]]
