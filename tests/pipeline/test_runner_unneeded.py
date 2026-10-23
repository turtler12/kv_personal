"""fair-evals: the runner does not rebuild an input whose every dependent is done (e.g. the stats of a fitted map)."""

from __future__ import annotations

from types import SimpleNamespace

from kvt.pipeline.runner import unneeded_steps


def test_inputs_of_done_outputs_are_not_needed() -> None:
    dag = SimpleNamespace(steps={
        "stats": SimpleNamespace(deps=()), "fit": SimpleNamespace(deps=("stats",)),
        "weights": SimpleNamespace(deps=()), "eval": SimpleNamespace(deps=("fit", "weights")),
        "score": SimpleNamespace(deps=("eval",)), "plot": SimpleNamespace(deps=("score",)),
        "stats2": SimpleNamespace(deps=()), "fit2": SimpleNamespace(deps=("stats2",)),
        "eval2": SimpleNamespace(deps=("fit2",))})
    # fit done (its map exists), stats not: stats is not rebuilt; the evals still need weights
    assert unneeded_steps(dag, {"fit"}) == {"stats"}
    # fit2 not done: its stats are needed again
    assert "stats2" not in unneeded_steps(dag, {"fit"})
    # nothing done: nothing is skipped
    assert unneeded_steps(dag, set()) == set()
