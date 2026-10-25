"""The ready-to-run pipelines (docs/RUN.md) keep planning: each loads, its DAG builds with no plan error, every job map
gets a fit node. CPU only."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from kvt.config.load import pipeline_path
from kvt.models.placement import Gpus
from kvt.pipeline.dag import Dag, PlanContext, load_context, plan, plan_lines

READY = ("qwen3-32b-tok", "qwen3.5-2b-q38-tok", "example")
POD = {"qwen3-32b-tok": "4x141", "qwen3.5-2b-q38-tok": "4x141", "example": "8x141"}   # each one's H200 pod


@pytest.fixture(scope="module")
def planned() -> Iterator[dict[str, tuple[PlanContext, Dag]]]:
    """Every ready pipeline planned once for its pod (``gpus = "auto"``: the plan needs the GPUs' memory);
    tokenizer fingerprints come from the local cache only (no network)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HF_HUB_OFFLINE", "1")
        mp.setenv("HF_DATASETS_OFFLINE", "1")
        ctxs = {n: load_context(pipeline_path(n), gpus=Gpus.parse(POD[n])) for n in READY}
        yield {n: (c, plan(c)) for n, c in ctxs.items()}


@pytest.mark.parametrize("name", READY)
def test_plans(name: str, planned: dict[str, tuple[PlanContext, Dag]]) -> None:
    ctx, dag = planned[name]
    assert not dag.errors(), "\n".join(map(str, dag.errors()))
    fits = {k.name for k in dag.steps if k.kind == "fit"}
    assert {f"{j.pair}/{m}" for j in ctx.pipeline.jobs for m in j.maps} <= fits
    assert {k.kind for k in dag.steps} >= {"weights", "fit", "eval", "native", "score", "plot"}


@pytest.mark.parametrize("name", READY)
def test_plan_lines_summarise_kinds_and_paid_steps(name: str, planned: dict[str, tuple[PlanContext, Dag]]) -> None:
    dag = planned[name][1]
    lines = plan_lines(dag)
    i = lines.index("steps per kind:")
    counts = [int(x.rsplit("x", 1)[1]) for x in lines[i + 1:] if x.startswith("  ") and " gpus=" in x]
    assert sum(counts) == len(dag.steps)
    assert any(x.startswith("paid OpenRouter steps: ") for x in lines)


def test_pipelines_can_run_together(planned: dict[str, tuple[PlanContext, Dag]]) -> None:
    """Pipelines on different pairs running at once on pods sharing one durable tree: their claims list no common
    output key (``kvt.store.writer.claim`` would refuse the later one)."""
    keys = {n: set(planned[n][1].output_keys()) for n in READY}
    assert all(keys.values())
    for a in keys:
        for b in keys:
            assert a >= b or not keys[a] & keys[b], (a, b, sorted(keys[a] & keys[b])[:5])
