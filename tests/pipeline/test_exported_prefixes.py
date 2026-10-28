"""Exported prefixes in the plan and the runner: the export steps leave every result key and the plan diff unchanged
(live <-> exported), an export with every row landed is done; the runner stops / starts the servers each step needs
(stops first, never under a running step), fails the steps when a server does not come up, and requeues a decode
whose batch is consumed."""

from __future__ import annotations

import dataclasses
import types
from pathlib import Path

import pytest

from kvt.config.schema import ConfigError, VllmServer
from kvt.models.placement import Gpus
from kvt.pipeline import runner as runner_mod
from kvt.pipeline.base import Resources, StepKey
from kvt.pipeline.dag import Node, StepSpec, load_context, plan, plan_diff
from kvt.pipeline.runner import Runner

ROOT = Path(__file__).resolve().parents[2] / "configs" / "pipelines"


def _plans() -> tuple[object, object]:
    try:
        ctx = load_context(ROOT / "exportdec-smoke.toml", gpus=Gpus.parse("4x288"))
        live = dataclasses.replace(ctx, pipeline=dataclasses.replace(
            ctx.pipeline, jobs=tuple(dataclasses.replace(j, prefixes=None) for j in ctx.pipeline.jobs)))
        return plan(live), plan(ctx)
    except (ConfigError, FileNotFoundError, OSError) as e:   # configs / pins this host cannot read
        pytest.skip(f"{type(e).__name__}: {e}")


def test_export_steps_change_no_key_and_no_plan_line(monkeypatch: pytest.MonkeyPatch) -> None:
    live, exp = _plans()
    ev = {k: n for k, n in exp.steps.items() if k.kind != "export"}   # type: ignore[attr-defined]
    assert set(ev) == set(live.steps)   # type: ignore[attr-defined]
    for k, n in ev.items():
        assert n.digest == live.steps[k].digest and n.spec.out == live.steps[k].spec.out, k   # type: ignore[attr-defined]
    exports = [n for k, n in exp.steps.items() if k.kind == "export"]   # type: ignore[attr-defined]
    evals = [n for n in ev.values() if n.key.kind == "eval"]
    assert exports and evals and all(n.spec.args["prefixes"] == "exported" and n.res.gpus == 0 for n in evals)
    assert all(e.key in n.deps for n in evals for e in exports if e.phase == n.phase and
               e.key.name.rsplit("/", 1)[0] == n.key.name.rsplit("/", 1)[0])
    assert all(n.spec.args["server_down"] == "glm5.3-b300" and n.res.gpus == 1 for n in exports)
    assert plan_diff(live.to_json(), exp) == [] and plan_diff(exp.to_json(), live) == []   # type: ignore[attr-defined]
    from kvt.pipeline.steps import EvalBody

    monkeypatch.setattr(EvalBody, "todo", lambda self: [])   # every row landed (under either path)
    assert all(n.done() for n in exports)


# -- runner
def _node(kind: str, name: str, args: dict, deps: tuple[StepKey, ...] = ()) -> Node:
    spec = StepSpec(kind=kind, phase="screen", out=name, extent={}, args=args)   # type: ignore[arg-type]
    return Node(key=StepKey(kind, name), deps=deps, phase="screen", spec=spec,   # type: ignore[arg-type]
                res=Resources(gpus=1 if kind == "export" else 0, cpu_threads=2, host_ram_gb=4.0), label=name)


class Proc:
    def __init__(self, rc: int | None) -> None:
        self.rc, self.pid = rc, 1

    def poll(self) -> int | None:
        return self.rc


def _runner(rc: dict[tuple[str, str], int] | None = None) -> tuple[Runner, dict[str, bool], list, list]:
    srv = {"recv": VllmServer(name="recv", model="r", port=1, devices=(0, 1, 2, 3), gpu_memory_utilization=0.9,
                              max_model_len=10, inflight=1, shm_gb=1, build_chunk=1, attempts=1),
           "src": VllmServer(name="src", model="s", port=2, devices=(0,), gpu_memory_utilization=0.9,
                             max_model_len=10, inflight=1, shm_gb=1, build_chunk=1, attempts=1)}
    e = _node("export", "p/map/ev/screen", {"server_down": "recv", "backend": "vllm:recv", "source_backend": "vllm:src"})
    d = _node("eval", "p/map/ev/screen", {"prefixes": "exported", "backend": "vllm:recv", "source_backend": "vllm:src"},
              (e.key,))
    state = {"recv": True, "src": False}
    calls: list[tuple[str, str]] = []
    marks: list[tuple[StepKey, str]] = []

    def ctl(verb: str, name: str):  # noqa: ANN202
        calls.append((verb, name))
        code = (rc or {}).get((verb, name), 0)
        if code == 0:
            state[name] = verb == "start"
        return Proc(code), None

    r = Runner.__new__(Runner)
    steps = {n.key: n for n in (e, d)}
    r.dag = types.SimpleNamespace(steps=steps, order=lambda ks: sorted(ks, key=lambda k: k.kind != "export"))   # type: ignore[assignment]
    r.ledger = types.SimpleNamespace(mark=lambda k, st, **kw: marks.append((k, st)))   # type: ignore[assignment]
    r.children, r.switching, r.server_failed, r.server_waits = {}, {}, {}, {}
    r.server_probe, r.server_ctl, r.servers = state.__getitem__, ctl, srv
    r.event = lambda *a, **k: None   # type: ignore[method-assign]
    r._block = lambda k: None   # type: ignore[method-assign]
    r.clock = lambda: 0.0
    r.managed = r._managed()
    return r, state, calls, marks


def test_runner_switches_servers_around_export_and_decode() -> None:
    r, state, calls, _ = _runner()
    e, d = list(r.dag.steps)   # type: ignore[attr-defined]
    assert r.managed == {"recv", "src"}
    assert r._server_needs(e) == {"recv": False, "src": True}
    assert r._server_needs(d) == {"recv": True, "src": False}   # they share GPU 0
    assert r._server_ready([e], 0) == [] and calls == [("stop", "recv")]   # stops before starts
    assert r._server_ready([e], 1) == [] and calls[-1] == ("start", "src")
    assert r._server_ready([e], 2) == [e] and state == {"recv": False, "src": True}
    r.children = {e: types.SimpleNamespace(key=e, batch=[])}   # the export runs: the decode waits, nothing switches
    assert r._server_ready([d], 3) == [] and len(calls) == 2 and "running or ready" in r.server_waits[d]
    r.children = {}
    assert r._server_ready([d], 4) == [] and calls[-1] == ("stop", "src")
    assert r._server_ready([d], 5) == [] and calls[-1] == ("start", "recv")
    assert r._server_ready([d], 6) == [d] and state == {"recv": True, "src": False} and not r.server_waits


def test_a_server_that_does_not_come_up_fails_the_steps_needing_it() -> None:
    r, _, calls, marks = _runner(rc={("start", "src"): 1})
    e, _ = list(r.dag.steps)   # type: ignore[attr-defined]
    r._server_ready([e], 0)
    r._server_ready([e], 1)
    assert calls == [("stop", "recv"), ("start", "src")]
    assert r._server_ready([e], 2) == [] and marks == [(e, "failed")] and "src" in r.server_failed


def test_a_consumed_export_batch_requeues_its_export_and_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    r, _, _, marks = _runner()
    e, d = list(r.dag.steps)   # type: ignore[attr-defined]
    status = {e: "done", d: "running"}
    r.ledger = types.SimpleNamespace(   # type: ignore[assignment]
        row=lambda k: {"attempt": 1, "status": status[k]}, stop_request=lambda k: None,
        mark=lambda k, st, **kw: marks.append((k, st)))
    r.statuses = lambda: status   # type: ignore[method-assign]
    r._done = lambda n: False   # type: ignore[method-assign]   # files consumed, rows of the next batch missing
    dropped: list[StepKey] = []
    r._drop_export = lambda n: dropped.append(n.key)   # type: ignore[method-assign]
    r._exited(r.dag.steps[d], 0, types.SimpleNamespace(batch=[], log_path=None))   # type: ignore[attr-defined]
    assert dropped == [d] and marks == [(e, "pending"), (d, "pending")]
    assert runner_mod.served(r.dag.steps[d]) and not runner_mod.served(r.dag.steps[e])   # type: ignore[attr-defined]
