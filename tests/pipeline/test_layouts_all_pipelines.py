"""Every repo pipeline plans its GPU layouts with tensor_parallel "auto" on the pods we rent: no layout error except
for models that do not fit the pod at all."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from kvt.config.schema import ConfigError
from kvt.models.placement import GB, TP_RESERVE, Gpus
from kvt.pipeline.dag import load_context, plan

ROOT = Path(__file__).resolve().parents[2] / "configs" / "pipelines"
PODS = ("2x150", "4x150", "2x288")
LAYOUT = re.compile(r" (infer|train|capture) @ \d+")
NEED = re.compile(r"weights ([\d.]+)(?: \+ ([\d.]+))? GB(?:, map ([\d.]+) GB)?, working set ([\d.]+) GB")


def layout_errors(dag: object, pod: str) -> list[str]:
    """The layout errors of ``dag`` other than weights + working set beyond the pod's GPUs (less the TP reserve)."""
    gpus = Gpus.parse(pod)
    room = (1 - TP_RESERVE) * gpus.count * gpus.mem / GB   # type: ignore[operator]
    out = []
    for i in dag.errors():   # type: ignore[attr-defined]
        m = NEED.search(i.msg)
        if LAYOUT.search(i.where) and not (m and sum(float(x or 0) for x in m.groups()) > room):
            out.append(str(i))
    return out


@pytest.mark.parametrize("pod", PODS)
@pytest.mark.parametrize("name", sorted(p.stem for p in ROOT.glob("*.toml")))
def test_every_pipeline_lays_out(name: str, pod: str) -> None:
    try:
        dag = plan(load_context(ROOT / f"{name}.toml", gpus=Gpus.parse(pod)))
    except (ConfigError, FileNotFoundError, OSError) as e:   # configs / pins this host cannot read: not a layout
        pytest.skip(f"{name}: {type(e).__name__}")
    bad = layout_errors(dag, pod)
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("pod", PODS)
@pytest.mark.parametrize("name", ["gemma4-e4b-tok", "qwen3.5-4b-q38-tok"])
def test_live_pipelines_plan(name: str, pod: str) -> None:
    dag = plan(load_context(ROOT / f"{name}.toml", gpus=Gpus.parse(pod)))
    assert not layout_errors(dag, pod)
    assert all(n.res.gpus <= int(pod.split("x")[0]) for n in dag.steps.values())
