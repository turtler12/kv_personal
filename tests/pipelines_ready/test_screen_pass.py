"""Choosing evals and passes (docs/RUN.md): a pipeline's ``evals`` + ``think`` (every job's unless it sets its own) and
``pass`` (``"screen"`` / ``"full"``; globals ``runner.pass`` by default), on the Qwen ladder. The user's 4-stage flow:

1. ``evals = ["screen6"]``, ``pass = "screen"``: only the screens (first screen_n items) + scores + screen plots;
2. ``pass = "full"`` (as committed): the same screens (same step keys and digests) plus only the full nodes;
3. ``evals = ["core13"]``, ``pass = "screen"``: stage 1's screens reused, only the screens of the 7 new evals added;
4. ``pass = "full"``: stage 2's nodes reused, the new evals' full nodes added;
5. ``think = ["off", "on"]``: stage 4's nodes reused, only the thinking-on evals of the same datasets added.

CPU only (tokenizer fingerprints from the local cache)."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from pathlib import Path

import pytest

from kvt.models.placement import Gpus
from kvt.pipeline.dag import Dag, PlanContext, load_context, plan

PIPELINES = Path(__file__).resolve().parents[2] / "configs" / "pipelines"
EVAL_KINDS = ("eval", "native", "score")


def _stage(ctx: PlanContext, evals: tuple[str, ...], pass_: str, think: tuple[str, ...] = ("off",)) -> PlanContext:
    """``ctx`` with the pipeline's evals / think / pass edited the way the user edits the file (jobs inherit them)."""
    jobs = tuple(dataclasses.replace(j, evals=evals, think=think) for j in ctx.pipeline.jobs)
    pipe = dataclasses.replace(ctx.pipeline, evals=evals, think=think, pass_=pass_, jobs=jobs)
    return dataclasses.replace(ctx, pipeline=pipe)


@pytest.fixture(scope="module")
def stages() -> Iterator[tuple[PlanContext, list[Dag]]]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HF_HUB_OFFLINE", "1")
        mp.setenv("HF_DATASETS_OFFLINE", "1")
        ctx = load_context(PIPELINES / "ladder-qwen1.7b.toml", gpus=Gpus.parse("4x141"))
        flow = ((("screen6",), "screen", ("off",)), (("screen6",), "full", ("off",)), (("core13",), "screen", ("off",)),
                (("core13",), "full", ("off",)), (("core13",), "full", ("off", "on")))
        yield ctx, [plan(_stage(ctx, e, p, t)) for e, p, t in flow]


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


def _digests(dag: Dag) -> dict[str, str]:
    return {str(k): n.digest for k, n in dag.steps.items()}


def test_committed_file_is_stage_2(stages: tuple[PlanContext, list[Dag]]) -> None:
    ctx, dags = stages
    pipe = ctx.pipeline
    evals = ("screen8", "deveval@on", "math500@on")    # + DevEval / MATH-500 with reasoning on (user, 2026-10-21);
    # screen8 = screen6 + RULER + MRCR (fair-evals, user 2026-10-22)
    assert (pipe.evals, pipe.think, pipe.pass_, pipe.screen_n) == (evals, ("off",), "full", 100)
    assert all((j.evals, j.think) == (evals, ("off",)) for j in pipe.jobs)   # inherited from the pipeline
    committed, stage2 = _digests(plan(ctx)), _digests(dags[1])
    assert {k: committed[k] for k in stage2 if k in committed} == stage2   # stage 2 is in it, digests unchanged


def test_each_stage_plans_cleanly(stages: tuple[PlanContext, list[Dag]]) -> None:
    ctx, dags = stages
    screen6 = set(ctx.evals.select(("screen6",), ("off",)))
    core13 = set(ctx.evals.select(("core13",), ("off",)))
    both = set(ctx.evals.select(("core13",), ("off", "on")))
    assert screen6 == {"arc@off", "quality@off", "longbench2@off", "deveval@off", "math500@off", "zebralogic@on"}
    assert both - core13 == {f"{d}@on" for d in ("quality", "contractnli", "bamboo", "longhealth", "longbench2",
                                                  "deveval", "qmsum", "math500", "bcb")}  # hellaswag etc.: off only
    want = ({e: {"screen"} for e in screen6}, {e: {"screen", "full"} for e in screen6},
            {e: {"screen"} for e in core13}, {e: {"screen", "full"} for e in core13},
            {e: {"screen", "full"} for e in both})
    for dag, phases in zip(dags, want, strict=True):
        assert not dag.errors(), "\n".join(map(str, dag.errors()))
        assert _phases(dag, ctx) == phases
    plots = [{k.name.rsplit("/", 1)[1] for k in d.steps if k.kind == "plot"} for d in dags]
    assert plots == [{"screen"}, {"screen", "full"}, {"screen"}, {"screen", "full"}, {"screen", "full"}]
    assert not any("qmsum" in k.name for k in dags[1].steps)                     # nothing paid before core13
    for k, node in dags[1].steps.items():                                       # a full node waits for its screen
        segs = k.name.split("/")
        if k.kind in ("eval", "native") and "full" in segs:
            assert any(d.kind == k.kind and "screen" in d.name.split("/") for d in node.deps), k


def test_each_stage_reuses_the_previous_stages_keys(stages: tuple[PlanContext, list[Dag]]) -> None:
    """Every node of an earlier stage that the later stage still plans has the same key and digest (a cache hit); the
    later stage adds only full nodes (1 -> 2, 3 -> 4) or only the new evals' screens (2 -> 3)."""
    ctx, dags = stages
    d = [_digests(x) for x in dags]
    screen6 = set(ctx.evals.select(("screen6",), ("off",)))
    for a, b in ((0, 1), (0, 2), (1, 3), (2, 3), (3, 4)):
        assert d[a].items() <= d[b].items(), (a, b, sorted(set(d[a].items()) - set(d[b].items()))[:5])

    def added(a: int, b: int) -> list:
        return [k for k in dags[b].steps if str(k) not in d[a] and k.kind != "scorer_env"]

    assert added(0, 1) and all(dags[1].steps[k].phase == "full" for k in added(0, 1))
    assert added(2, 3) and all(dags[3].steps[k].phase == "full" for k in added(2, 3))
    assert added(1, 2) and all(dags[2].steps[k].phase == "screen" for k in added(1, 2))
    assert not any(set(k.name.split("/")) & screen6 for k in added(1, 2) if k.kind in EVAL_KINDS)
    assert added(3, 4) and all(any(s.endswith("@on") for s in k.name.split("/")) for k in added(3, 4)
                               if k.kind in EVAL_KINDS)


def test_default_pass_is_full() -> None:
    ctx = load_context(PIPELINES / "qwen8b-task.toml", gpus=Gpus.parse("4x141"))
    assert (ctx.pipeline.pass_, ctx.rules.runner.pass_) == (None, "full")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HF_HUB_OFFLINE", "1")
        phases = _phases(plan(ctx), ctx)
    assert phases and all(p == {"screen", "full"} for p in phases.values())
