"""Several pipelines in one runner: the earlier pipeline's ready steps are scheduled first."""

from kvt.pipeline.base import StepKey
from kvt.pipeline.dag import Dag


class _N:
    def __init__(self, phase=None, eval_=None):
        self.deps, self.phase = (), phase
        self.spec = type("S", (), {"args": {"eval": eval_} if eval_ else {}})()


def test_rank_orders_pipelines_before_kinds() -> None:
    stats, ev = StepKey("stats", "b/x"), StepKey("eval", "a/y")
    dag = Dag.__new__(Dag)
    object.__setattr__(dag, "steps", {stats: _N(), ev: _N("screen", "e")})
    object.__setattr__(dag, "eval_order", ("e",))
    object.__setattr__(dag, "rank", {ev: 0, stats: 1})
    dag.priorities = lambda: {stats: 5.0, ev: 1.0}
    assert dag.order([stats, ev]) == [ev, stats]
    object.__setattr__(dag, "rank", {})
    assert dag.order([stats, ev]) == [stats, ev]     # one pipeline: training steps first, as before
