"""Every repo pipeline plans its GPU layouts with tensor_parallel "auto" on the pods we rent: no layout error except
for models that do not fit the pod at all."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from kvt.config.schema import ConfigError
from kvt.models.placement import GB, TP_RESERVE, Gpus, tp_dims
from kvt.models.registry import hf_config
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
@pytest.mark.parametrize("name", sorted(p.stem for p in ROOT.glob("*.toml")))
def test_auto_fits_take_the_widest_degree(name: str, pod: str) -> None:
    """An "auto" fit step plans the widest TP degree its heads split into; every narrower fitting one is a layout."""
    gpus = Gpus.parse(pod)
    try:
        ctx = load_context(ROOT / f"{name}.toml", gpus=gpus)
        dag = plan(ctx)
    except (ConfigError, FileNotFoundError, OSError) as e:
        pytest.skip(f"{name}: {type(e).__name__}")
    unplaced = " ".join(i.where for i in dag.errors())
    for n in dag.steps.values():
        if n.key.kind != "fit":
            continue
        pair = ctx.pairs[str(n.spec.args["pair"])]
        recv = ctx.models[pair.receiver]
        if f"{recv.name} train" in unplaced or f"{recv.name} capture" in unplaced:   # beyond the pod
            continue
        if ctx.pipeline.speed.over(pair.speed).tensor_parallel != "auto":
            assert not n.res.layouts, f"{n.key}: a pinned degree is not moldable"
            continue
        dims = tp_dims(hf_config(recv), recv.weights)
        widest = max(d for d in (1, 2, 4, 8) if d <= gpus.count and dims.mode(d) == "heads")
        assert max(n.res.tp, 1) == widest, f"{n.key}: TP {n.res.tp}, widest {widest}"
        tps = [a.tp for a in n.res.layouts]
        assert tps == sorted(tps) and tps[-1:] in ([], [n.res.tp]) and all(dims.mode(t) == "heads" for t in tps)


@pytest.mark.parametrize("pod", PODS)
@pytest.mark.parametrize("name", ["gemma4-e4b-tok", "qwen3.5-4b-q38-tok"])
def test_live_pipelines_plan(name: str, pod: str) -> None:
    dag = plan(load_context(ROOT / f"{name}.toml", gpus=Gpus.parse(pod)))
    assert not layout_errors(dag, pod)
    assert all(n.res.gpus <= int(pod.split("x")[0]) for n in dag.steps.values())
    if pod == "4x150":   # each fit may launch at TP 1 or 2 beside another, or at TP 4 alone
        fits = [n for n in dag.steps.values() if n.key.kind == "fit"]
        assert fits and all([(a.gpus, a.tp) for a in n.res.layouts] == [(1, 1), (2, 2), (4, 4)] for n in fits)


@pytest.mark.parametrize("pod", ["4x288"])   # the glm5.3-b300 server is 4 B300s
def test_vllm_decoded_map_evals_hold_only_the_source(pod: str) -> None:
    """A mapped eval decoding on a vLLM server plans the source + map without tensor parallelism, in the memory the
    server leaves per GPU (the server holds the receiver)."""
    dag = plan(load_context(ROOT / "glm-tok.toml", gpus=Gpus.parse(pod)))
    served = [n for n in dag.steps.values() if n.key.kind == "eval" and str(n.spec.args.get("backend", "")) ==
              "vllm:glm5.3-b300"]
    assert served
    for n in served:
        assert max(n.res.tp, 1) == 1, f"{n.key}: {n.res}"
    # GLM-4.7-Flash (~60 GB) beside GLM-5.3 at 0.90: a layer split over what the server leaves per GPU (less headroom)
    assert {n.res.gpus for n in served} == {3}
    assert not [i for i in dag.errors() if "beside" in i.where or "server" in i.where]
