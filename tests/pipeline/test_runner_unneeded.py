"""fair-evals: the runner does not rebuild an input whose every dependent is done (e.g. the stats of a fitted map)."""

from __future__ import annotations

from types import SimpleNamespace

from kvt.pipeline.base import StepKey
from kvt.pipeline.runner import unneeded_steps


def test_inputs_of_done_outputs_are_not_needed() -> None:
    k = {n: StepKey(n.rstrip("2"), n) for n in ("stats", "fit", "weights", "eval", "score", "plot", "stats2", "fit2",
                                                  "eval2", "native")}
    deps = {"stats": (), "fit": ("stats",), "weights": (), "eval": ("fit", "weights"), "score": ("eval",),
            "plot": ("score",), "stats2": (), "fit2": ("stats2",), "eval2": ("fit2",), "native": ()}
    dag = SimpleNamespace(steps={k[n]: SimpleNamespace(deps=tuple(k[d] for d in ds)) for n, ds in deps.items()})
    # fit done (its map exists), stats not: stats is not rebuilt; the evals still need weights
    assert unneeded_steps(dag, {k["fit"]}) == {k["stats"]}
    # fit2 not done: its stats are needed again
    assert k["stats2"] not in unneeded_steps(dag, {k["fit"]})
    # an eval step is never skipped, even when its score / plot read done (a score's done ignores missing rows)
    assert k["native"] not in unneeded_steps(dag, {k["fit"], k["score"], k["plot"]})
    assert k["eval"] not in unneeded_steps(dag, {k["fit"], k["score"], k["plot"], k["weights"]})
    # nothing done: nothing is skipped
    assert unneeded_steps(dag, set()) == set()


def test_tick_runs_a_pending_eval_under_a_drawn_plot() -> None:
    """Runner._needed (the tick's rule) agrees with unneeded_steps: a not-done eval / native / score is run even when
    the plot it feeds reads done (2026-10-24: a re-keyed LoCoMo eval under an already drawn plot left the runner idle
    with the eval pending); an input whose every consumer is done (stats of a fitted map, weights) is still skipped."""
    from kvt.pipeline.runner import Runner

    k = {n: StepKey(n.rstrip("2"), n) for n in ("stats", "fit", "weights", "eval", "score", "plot", "native")}
    deps = {"stats": (), "fit": ("stats",), "weights": (), "eval": ("fit", "weights"), "score": ("eval",),
            "plot": ("score",), "native": ("weights",)}
    dag = SimpleNamespace(steps={k[n]: SimpleNamespace(deps=tuple(k[d] for d in ds)) for n, ds in deps.items()})
    runner = object.__new__(Runner)
    runner.dag = dag
    need = runner._needed(frozenset({k["fit"], k["plot"]}))
    assert {k["eval"], k["score"], k["native"], k["weights"]} <= need     # results run; their weights with them
    assert k["stats"] not in need                                        # the fitted map's stats stay skipped
    assert runner._needed(frozenset({k["fit"], k["plot"], k["eval"], k["score"], k["native"]})) == set()
