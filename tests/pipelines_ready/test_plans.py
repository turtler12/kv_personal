"""The ready-to-run pipelines (docs/RUN.md) keep planning: each loads, its DAG builds with no plan error, every job map
gets a fit node, and every step kind has a body (else ``kvt run`` refuses before running anything). CPU only."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from kvt.models.placement import Gpus
from kvt.pipeline.dag import Dag, PlanContext, load_context, plan, plan_lines
from kvt.pipeline.steps import missing_bodies
from tests.pins_pending import pipeline_param

PIPELINES = Path(__file__).resolve().parents[2] / "configs" / "pipelines"
READY = ("ladder-qwen1.7b", "mistral", "glm", "qwen8b-task")
POD = {"ladder-qwen1.7b": "4x141", "mistral": "4x141", "glm": "8x141", "qwen8b-task": "8x141"}   # each one's H200 pod


@pytest.fixture(scope="module")
def planned() -> Iterator[dict[str, tuple[PlanContext, Dag]]]:
    """Every ready pipeline planned once for its pod (``gpus = "auto"``: the plan needs the GPUs' memory);
    tokenizer fingerprints come from the local cache only (no network)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HF_HUB_OFFLINE", "1")
        mp.setenv("HF_DATASETS_OFFLINE", "1")
        ctxs = {n: load_context(PIPELINES / f"{n}.toml", gpus=Gpus.parse(POD[n])) for n in READY}
        yield {n: (c, plan(c)) for n, c in ctxs.items()}


@pytest.mark.parametrize("name", [pipeline_param(n) for n in READY])
def test_plans(name: str, planned: dict[str, tuple[PlanContext, Dag]]) -> None:
    ctx, dag = planned[name]
    assert not dag.errors(), "\n".join(map(str, dag.errors()))
    fits = {k.name for k in dag.steps if k.kind == "fit"}
    assert {f"{j.pair}/{m}" for j in ctx.pipeline.jobs for m in j.maps} <= fits
    assert {k.kind for k in dag.steps} >= {"weights", "fit", "eval", "native", "score", "plot"}


@pytest.mark.parametrize("name", READY)
def test_every_step_kind_has_a_body(name: str, planned: dict[str, tuple[PlanContext, Dag]]) -> None:
    assert missing_bodies({k.kind for k in planned[name][1].steps}) == []


@pytest.mark.parametrize("name", READY)
def test_plan_lines_summarise_kinds_and_paid_steps(name: str, planned: dict[str, tuple[PlanContext, Dag]]) -> None:
    dag = planned[name][1]
    lines = plan_lines(dag)
    i = lines.index("steps per kind:")
    counts = [int(x.rsplit("x", 1)[1]) for x in lines[i + 1:] if x.startswith("  ") and " gpus=" in x]
    assert sum(counts) == len(dag.steps)
    assert any(x.startswith("paid OpenRouter steps: ") for x in lines)
    assert not any(k.kind == "parity" for k in dag.steps)          # the paid parity report is never planned


def test_morning_pipelines_can_run_together(planned: dict[str, tuple[PlanContext, Dag]]) -> None:
    """ladder / mistral / glm run at the same time on three pods sharing one durable tree: their claims list no common
    output key (``kvt.store.writer.claim`` would refuse the later one)."""
    keys = {n: set(planned[n][1].output_keys()) for n in ("ladder-qwen1.7b", "mistral", "glm")}
    assert all(keys.values())
    for a in keys:
        for b in keys:
            assert a >= b or not keys[a] & keys[b], (a, b, sorted(keys[a] & keys[b])[:5])
