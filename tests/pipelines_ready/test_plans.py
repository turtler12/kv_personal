"""The ready-to-run pipelines (docs/RUN.md) keep planning: each loads, its DAG builds with no plan error, every job map
gets a fit node, and every step kind has a body (else ``kvt run`` refuses before running anything). CPU only."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from kvt.pipeline.dag import Dag, PlanContext, load_context, plan
from kvt.pipeline.steps import missing_bodies

PIPELINES = Path(__file__).resolve().parents[2] / "configs" / "pipelines"
READY = ("ladder-qwen1.7b", "mistral", "glm", "qwen8b-task")


@pytest.fixture(scope="module")
def planned() -> Iterator[dict[str, tuple[PlanContext, Dag]]]:
    """Every ready pipeline planned once; tokenizer fingerprints come from the local cache only (no network)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HF_HUB_OFFLINE", "1")
        mp.setenv("HF_DATASETS_OFFLINE", "1")
        ctxs = {n: load_context(PIPELINES / f"{n}.toml") for n in READY}
        yield {n: (c, plan(c)) for n, c in ctxs.items()}


@pytest.mark.parametrize("name", READY)
def test_plans(name: str, planned: dict[str, tuple[PlanContext, Dag]]) -> None:
    ctx, dag = planned[name]
    assert not dag.errors(), "\n".join(map(str, dag.errors()))
    fits = {k.name for k in dag.steps if k.kind == "fit"}
    assert {f"{j.pair}/{m}" for j in ctx.pipeline.jobs for m in j.maps} <= fits
    assert {k.kind for k in dag.steps} >= {"weights", "fit", "eval", "native", "score", "plot"}


@pytest.mark.parametrize("name", [n if n != "glm" else pytest.param(n, marks=pytest.mark.xfail(
    strict=True, reason="the GLM pair's parity_n adds 'parity' nodes, which have no step body "
    "(scratchpads/cleanup/ifc_READY.md #1)")) for n in READY])
def test_every_step_kind_has_a_body(name: str, planned: dict[str, tuple[PlanContext, Dag]]) -> None:
    assert missing_bodies({k.kind for k in planned[name][1].steps}) == []
