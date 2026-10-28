"""Capture steps of ``train_rows = "vllm"`` in the runner: Pro-side captures need the Pro server up (Flash down, they
share GPU 0), Flash-side ones the reverse, the moments / fit steps both down; switching runs Pro up -> Flash up ->
both down with stops before starts and never under a running step. A preloaded teacher memo raises on a miss."""

from __future__ import annotations

import types

import pytest

from kvt.config.schema import VllmServer
from kvt.pipeline.base import Resources, StepKey
from kvt.pipeline.dag import Node, StepSpec
from kvt.pipeline.runner import Runner


def _node(kind: str, name: str, args: dict, deps: tuple[StepKey, ...] = ()) -> Node:
    spec = StepSpec(kind=kind, phase=None, out=name, extent={}, args=args)   # type: ignore[arg-type]
    return Node(key=StepKey(kind, name), deps=deps, phase=None, spec=spec,   # type: ignore[arg-type]
                res=Resources(gpus=0 if kind == "capture" else 4, cpu_threads=2, host_ram_gb=4.0), label=name)


class Proc:
    def __init__(self, rc: int | None) -> None:
        self.rc, self.pid = rc, 1

    def poll(self) -> int | None:
        return self.rc


def _server(name: str, devices: tuple[int, ...]) -> VllmServer:
    return VllmServer(name=name, model=name, port=1, devices=devices, gpu_memory_utilization=0.9, max_model_len=10,
                      inflight=1, shm_gb=1, build_chunk=1, attempts=1)


def _runner() -> tuple[Runner, dict[str, bool], list, dict[str, Node]]:
    srv = {"pro": _server("pro", (0, 1, 2, 3)), "flash": _server("flash", (0,))}
    down = {"servers_down": ["flash", "pro"]}
    t = _node("capture", "p/s/targets", {"role": "targets", "server_up": "pro"})
    te = _node("capture", "p/m/teacher", {"role": "teacher", "server_up": "pro"})
    so = _node("capture", "p/s/sources", {"role": "sources", "server_up": "flash"}, (t.key,))
    pr = _node("capture", "p/m/prefixes", {"role": "prefixes", "server_up": "flash"}, (te.key,))
    st = _node("stats", "p/s", dict(down), (t.key, so.key))
    fi = _node("fit", "p/m", dict(down), (st.key, te.key, pr.key))
    nodes = {n.key.name.rsplit("/", 1)[-1] if n.key.kind == "capture" else n.key.kind: n
             for n in (t, te, so, pr, st, fi)}
    state = {"pro": False, "flash": False}
    calls: list[tuple[str, str]] = []

    def ctl(verb: str, name: str):  # noqa: ANN202
        calls.append((verb, name))
        state[name] = verb == "start"
        return Proc(0), None

    r = Runner.__new__(Runner)
    r.dag = types.SimpleNamespace(steps={n.key: n for n in nodes.values()},   # type: ignore[assignment]
                                  order=lambda ks: sorted(ks, key=lambda k: (k.kind != "capture", str(k))))
    r.ledger = types.SimpleNamespace(mark=lambda k, st, **kw: None)   # type: ignore[assignment]
    r.children, r.switching, r.server_failed, r.server_waits = {}, {}, {}, {}
    r.server_probe, r.server_ctl, r.servers = state.__getitem__, ctl, srv
    r.event = lambda *a, **k: None   # type: ignore[method-assign]
    r._block = lambda k: None   # type: ignore[method-assign]
    r.clock = lambda: 0.0
    r.managed = r._managed()
    return r, state, calls, nodes


def test_capture_steps_switch_pro_then_flash_then_down() -> None:
    r, state, calls, n = _runner()
    assert r.managed == {"pro", "flash"}
    assert r._server_needs(n["targets"].key) == {"pro": True, "flash": False}
    assert r._server_needs(n["sources"].key) == {"flash": True, "pro": False}
    assert r._server_needs(n["stats"].key) == r._server_needs(n["fit"].key) == {"pro": False, "flash": False}
    pro = [n["targets"].key, n["teacher"].key]
    assert r._server_ready(pro, 0) == [] and calls == [("start", "pro")]
    assert r._server_ready(pro, 1) == pro and state == {"pro": True, "flash": False}
    r.children = {n["teacher"].key: types.SimpleNamespace(key=n["teacher"].key, batch=[])}   # teacher still runs
    assert r._server_ready([n["sources"].key], 2) == [] and len(calls) == 1 and "running or ready" in \
        r.server_waits[n["sources"].key]
    r.children = {}
    flash = [n["sources"].key, n["prefixes"].key]
    assert r._server_ready(flash, 3) == [] and calls[-1] == ("stop", "pro")
    assert r._server_ready(flash, 4) == [] and calls[-1] == ("start", "flash")
    assert r._server_ready(flash, 5) == flash
    r.children = {n["prefixes"].key: types.SimpleNamespace(key=n["prefixes"].key, batch=[])}
    assert r._server_ready([n["stats"].key], 6) == [] and calls[-1] == ("start", "flash")   # held under a capture
    r.children = {}
    assert r._server_ready([n["stats"].key], 7) == [] and calls[-1] == ("stop", "flash")
    assert r._server_ready([n["stats"].key, n["fit"].key], 8) == [n["stats"].key, n["fit"].key]
    assert state == {"pro": False, "flash": False}
    assert calls == [("start", "pro"), ("stop", "pro"), ("start", "flash"), ("stop", "flash")]


def test_preloaded_teacher_memo_raises_on_a_miss(tmp_path) -> None:  # noqa: ANN001
    import torch

    from kvt.train.teacher import TeacherCache

    memo = TeacherCache(gpu_gb=0, host_gb=0, disk_dir=tmp_path)
    memo.put("a", torch.ones(2, 3))
    memo.flush()
    pre = TeacherCache(gpu_gb=0, host_gb=0, disk_dir=tmp_path, strict=True)
    assert torch.equal(pre.get("a"), torch.ones(2, 3)) and pre.disk_hits == 1
    with pytest.raises(RuntimeError, match="capture step"):
        pre.get("b")
    assert TeacherCache(gpu_gb=0, host_gb=0, disk_dir=tmp_path).get("b") is None


def test_dsv4_smoke_vllm_rows_plan() -> None:
    """dsv4-smoke on ``smoke_tad_tok_masked_vllm``: four capture steps on the two servers, the stats and fit steps with
    both down, then the export (Flash up, Pro down) and the decode; the HF recipe plans no capture."""
    import dataclasses
    from pathlib import Path

    from kvt.config.load import load_pair
    from kvt.config.schema import ConfigError
    from kvt.models.placement import Gpus
    from kvt.pipeline.dag import load_context, plan, plan_lines

    root = Path(__file__).resolve().parents[2] / "configs" / "pipelines"
    try:
        ctx = load_context(root / "dsv4-smoke.toml", gpus=Gpus.parse("8x288"))
        job = dataclasses.replace(ctx.pipeline.jobs[0], maps=("smoke_tad_tok_masked_vllm",),
                                  arms=("map:smoke_tad_tok_masked_vllm",))
        ctx = dataclasses.replace(ctx, pipeline=dataclasses.replace(ctx.pipeline, jobs=(job,)),
                                  pairs={**ctx.pairs, job.pair: load_pair(job.pair, maps=job.maps)})
        dag = plan(ctx)
    except (ConfigError, FileNotFoundError, OSError) as e:   # configs / pins this host cannot read
        pytest.skip(f"{type(e).__name__}: {e}")
    text = "\n".join(plan_lines(dag))
    cap = {str(n.spec.args["role"]): n for k, n in dag.steps.items() if k.kind == "capture"}
    assert {r: n.spec.args["server_up"] for r, n in cap.items()} == {
        "targets": "deepseek-v4-pro-b300", "teacher": "deepseek-v4-pro-b300",
        "sources": "deepseek-v4-flash-b300", "prefixes": "deepseek-v4-flash-b300"}
    assert all(n.res.gpus == 0 and n.spec.args["disk"] for n in cap.values())
    fit = next(n for k, n in dag.steps.items() if k.kind == "fit")
    assert fit.res.two_phase and fit.spec.args["servers_down"] == ["deepseek-v4-flash-b300", "deepseek-v4-pro-b300"]
    assert "[deepseek-v4-pro-b300 up] disk ~" in text and "[deepseek-v4-flash-b300 DOWN] [deepseek-v4-pro-b300 DOWN]" \
        in text
    exports = [n for k, n in dag.steps.items() if k.kind == "export"]
    assert exports and all(fit.key in n.deps for n in exports)
    assert not [i for i in dag.errors()], dag.errors()


def test_teacher_only_capture_after_stats_then_pro_down() -> None:
    """``stage2.teacher = "vllm"``: stats (HF, no server state) -> capture teacher (Pro up) -> fit (Pro down); a fit
    whose stage 1 restores skips the stats although its teacher capture still runs."""
    from kvt.pipeline.runner import unneeded_steps

    st = _node("stats", "p/s", {})
    te = _node("capture", "p/m/teacher", {"role": "teacher", "server_up": "pro"}, (st.key,))
    fi = _node("fit", "p/m", {"servers_down": ["pro"]}, (st.key, te.key))
    state, calls = {"pro": False}, []

    def ctl(verb: str, name: str):  # noqa: ANN202
        calls.append((verb, name))
        state[name] = verb == "start"
        return Proc(0), None

    r = Runner.__new__(Runner)
    steps = {n.key: n for n in (st, te, fi)}
    r.dag = types.SimpleNamespace(steps=steps, order=lambda ks: list(ks))   # type: ignore[assignment]
    r.ledger = types.SimpleNamespace(mark=lambda k, s, **kw: None)   # type: ignore[assignment]
    r.children, r.switching, r.server_failed, r.server_waits = {}, {}, {}, {}
    r.server_probe, r.server_ctl, r.servers = state.__getitem__, ctl, {"pro": _server("pro", (0, 1, 2, 3))}
    r.event = lambda *a, **k: None   # type: ignore[method-assign]
    r._block = lambda k: None   # type: ignore[method-assign]
    r.clock = lambda: 0.0
    r.managed = r._managed()
    assert r.managed == {"pro"}
    assert r._server_needs(st.key) == {} and r._server_needs(te.key) == {"pro": True}
    assert r._server_needs(fi.key) == {"pro": False}
    assert r._server_ready([te.key], 0) == [] and calls == [("start", "pro")]
    assert r._server_ready([te.key], 1) == [te.key]
    assert r._server_ready([fi.key], 2) == [] and calls[-1] == ("stop", "pro")
    assert r._server_ready([fi.key], 3) == [fi.key] and state == {"pro": False}
    dag = types.SimpleNamespace(steps=steps)
    assert unneeded_steps(dag, set()) == set()   # type: ignore[arg-type]
    assert unneeded_steps(dag, set(), {fi.key}) == {st.key}   # type: ignore[arg-type]
