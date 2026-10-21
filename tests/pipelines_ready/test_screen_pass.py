"""The reduced first pass of the Qwen ladder: ``screen_suite`` / ``full`` (pipeline fields over globals ``runner``).

* as committed (``screen_suite = "screen6"``, ``full = false``): only the 6 screen evals get eval / native / score nodes,
  every one a screen node, and every plot is a screen plot;
* flipped to ``full = true``: every core13 eval gets a full pass, only screen6 evals keep a screen node (their full
  nodes depend on it), and the screen-pass nodes are the same nodes as before (same keys and digests: reused);
* a pipeline without the fields screens every selected eval (globals ``screen_suite = "none"``, ``full = true``). CPU only.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from pathlib import Path

import pytest

from kvt.pipeline.dag import Dag, PlanContext, load_context, plan

PIPELINES = Path(__file__).resolve().parents[2] / "configs" / "pipelines"
EVAL_KINDS = ("eval", "native", "score")


@pytest.fixture(scope="module")
def planned() -> Iterator[tuple[PlanContext, Dag, Dag]]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HF_HUB_OFFLINE", "1")
        mp.setenv("HF_DATASETS_OFFLINE", "1")
        ctx = load_context(PIPELINES / "ladder-qwen1.7b.toml")
        full = dataclasses.replace(ctx, pipeline=dataclasses.replace(ctx.pipeline, full=True))
        yield ctx, plan(ctx), plan(full)


def _phases(dag: Dag, ctx: PlanContext) -> dict[str, set[str]]:
    """eval id -> the phases of its eval / native / score nodes."""
    ids = set(ctx.evals.evals)
    out: dict[str, set[str]] = {}
    for k in dag.steps:
        if k.kind in EVAL_KINDS:
            segs = k.name.split("/")
            eid = next(s for s in segs if s in ids)
            out.setdefault(eid, set()).add("full" if "full" in segs else "screen")
    return out


def test_first_pass_is_the_screen_suite_only(planned: tuple[PlanContext, Dag, Dag]) -> None:
    ctx, dag, _ = planned
    assert not dag.errors(), "\n".join(map(str, dag.errors()))
    assert (ctx.pipeline.screen_suite, ctx.pipeline.full, ctx.pipeline.screen_n) == ("screen6", False, 100)
    screen6 = set(ctx.evals.suites["screen6"])
    assert screen6 == {"arc", "quality_off", "longbench2_off", "deveval", "math500", "zebralogic"}
    assert _phases(dag, ctx) == {e: {"screen"} for e in screen6}
    assert {k.name.rsplit("/", 1)[1] for k in dag.steps if k.kind == "plot"} == {"screen"}
    assert not any(k.kind == "score" and k.name.startswith("qmsum") for k in dag.steps)   # nothing paid


def test_full_pass_reuses_the_screen(planned: tuple[PlanContext, Dag, Dag]) -> None:
    ctx, first, dag = planned
    assert not dag.errors(), "\n".join(map(str, dag.errors()))
    screen6, core13 = set(ctx.evals.suites["screen6"]), set(ctx.evals.suites["core13"])
    assert _phases(dag, ctx) == {e: {"screen", "full"} if e in screen6 else {"full"} for e in core13}
    for k, node in first.steps.items():                       # every first-pass node is a node of the full pass
        assert dag.steps[k].digest == node.digest, k
    for k, node in dag.steps.items():
        segs = k.name.split("/")
        if k.kind in ("eval", "native") and "full" in segs and set(segs) & screen6:
            assert any(d.kind == k.kind and "screen" in d.name.split("/") for d in node.deps), k


def test_default_screens_every_selected_eval() -> None:
    ctx = load_context(PIPELINES / "mistral.toml")
    assert (ctx.pipeline.screen_suite, ctx.pipeline.full) == (None, None)
    assert (ctx.rules.runner.screen_suite, ctx.rules.runner.full) == (None, True)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HF_HUB_OFFLINE", "1")
        phases = _phases(plan(ctx), ctx)
    assert phases and all(p == {"screen", "full"} for p in phases.values())
