"""status.json: every planned step, row progress, eval x arm table, alerts; ``kvt status`` reads it without a DAG."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from kvt import paths
from kvt.pipeline import status as S
from kvt.pipeline.base import Resources, StepKey
from kvt.pipeline.dag import Dag, Node, StepSpec
from kvt.pipeline.ledger import Ledger
from tests.pipeline.test_pipeline_runner import env, make_dag, make_runner, pipe  # noqa: F401 - env fixture


def _rows(path: Path, rows: list[dict], header: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        if header:
            f.write(json.dumps({"header": {"x": 1}}) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_tail_reads_incrementally_and_prefers_retry(tmp_path: Path) -> None:
    p = tmp_path / "r.jsonl"
    _rows(p, [{"rid": "a|first", "correct": False}, {"rid": "b|first", "correct": True}], header=True)
    t = S._Tail(p, 1)
    t.update()
    assert t.ids == {"a", "b"} and t.vals == {"a": (False, 0.0), "b": (False, 1.0)}
    with open(p, "a") as f:
        f.write(json.dumps({"rid": "a|retry", "score": 0.5}) + "\n" + '{"rid": "c|fi')   # torn last line
    t.update()
    assert t.ids == {"a", "b"} and t.vals["a"] == (True, 0.5)
    with open(p, "a") as f:
        f.write('rst"}\n')
    t.update()
    assert t.ids == {"a", "b", "c"}


def test_runner_writes_every_step_and_failures(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"a": {"plan": ["crash"]}, "b": {"deps": ["a"]}, "c": {}}, led)
    r = make_runner(env, dag, led, pipe(1, retries=1))
    r.start()
    r.loop()
    snap, where = S.read("fake")
    assert where == "hot" and snap is not None and snap["final"] is True
    assert {s["key"] for s in snap["steps"]} == {str(k) for k in keys.values()} and snap["total"] == 3
    assert any(a.startswith(f"failed {keys['a']}") for a in snap["alerts"])
    view = S.checked(snap, where)
    assert view["runner_alive"] is False
    text = "\n".join(S.lines(view))
    assert "1/3 done" in text and "runner exited" in text and f"failed {keys['a']}" in text


@dataclass
class RowBody:
    rel: str

    def outputs(self) -> tuple[str, ...]:
        return (self.rel,)

    def done(self) -> bool:
        return False

    def wanted(self) -> list:
        return [type("It", (), {"id": f"q{i}"})() for i in range(4)]


def _node(kind: str, name: str, args: dict, rel: str, phase: str = "screen") -> Node:
    return Node(key=StepKey(kind, name), deps=(), phase=phase, label=name, res=Resources(gpus=int(kind != "score"), cpu_threads=1, host_ram_gb=1.0),
                spec=StepSpec(kind=kind, phase=phase, out=rel, extent={}, args=args), _body=RowBody(rel))


def test_progress_and_table(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    args = {"eval": "mrcr", "pair": "p", "arm": "map:sup1k", "n": 4}
    ev = _node("eval", "p/map/mrcr/screen", args, "results/mrcr/m/k.jsonl")
    sc = _node("score", "s/p/map/mrcr/screen", {**args, "scorer": "x"}, "results/mrcr/m/k.scores/x.jsonl")
    nat = _node("native", "r/native/mrcr/screen", {"eval": "mrcr", "model": "r", "arm": "native", "backend": "hf",
                                                    "n": 4}, "results/mrcr/r/n.jsonl")
    dag = Dag(steps={n.key: n for n in (ev, sc, nat)}, pipeline="fake")
    r = make_runner(env, dag, led, pipe(2))
    for n in dag.steps.values():
        led.ensure(n.key, n.phase)
    log_rel = paths.run_log_rel("fake", ev.step_id, "pod-t", 1)
    _rows(paths.hot(log_rel), [])
    paths.hot(log_rel).write_text("loading\nprogress x: 2/4 rows\n")
    led.mark(ev.key, "running", attempt=1, pid=1, gpus=[0], started=time.time() - 60, heartbeat=time.time(),
             log=log_rel)
    led.mark(nat.key, "done", attempt=1, started=1.0, finished=5.0)
    hot = paths.hot_root()
    _rows(hot / ev.spec.out, [{"rid": "q0|first"}, {"rid": "q1|first"}, {"rid": "zz|first"}], header=True)
    _rows(hot / nat.spec.out, [{"rid": f"q{i}|first", "correct": i < 3} for i in range(4)], header=True)
    _rows(hot / sc.spec.out, [{"rid": "q0|first|s", "score": 1.0}, {"rid": "q1|first|s", "score": 0.0}], header=True)
    snap = r.monitor.snapshot(r)
    run = next(s for s in snap["steps"] if s["key"] == str(ev.key))
    assert (run["rows_done"], run["rows_total"], run["last"]) == (2, 4, "progress x: 2/4 rows")
    _rows(hot / ev.spec.out, [{"rid": "q2|first"}])
    run = next(s for s in r.monitor.snapshot(r)["steps"] if s["key"] == str(ev.key))
    assert run["rows_done"] == 3 and run["eta_s"] >= 0
    table = {(t["who"], t["arm"]): t for t in snap["table"]}
    assert table[("p", "map:sup1k")]["mean"] == 0.5 and table[("p", "map:sup1k")]["rows"] == 3
    assert table[("r", "native")]["mean"] == 0.75 and table[("r", "native")]["state"] == "screen:done"
    assert not any("GPUs idle" in a for a in snap["alerts"])
    _rows(hot / "results/mrcr/m/k.shard1.jsonl", [{"rid": "q3|first"}], header=True)   # a shard counts too
    run = next(s for s in r.monitor.snapshot(r)["steps"] if s["key"] == str(ev.key))
    assert run["rows_done"] == 4
    text = "\n".join(S.lines(S.checked(r.monitor.snapshot(r), "hot")))
    assert "[" in text and "4/4" in text and "map:sup1k" in text and "native r" in text


def test_grid_rows_evals_columns_arms() -> None:
    table = [{"eval": "mrcr", "who": "p", "arm": "map:a", "rows": 34, "n": 100, "mean": 0.4, "scored": 30,
              "state": "screen:running"},
             {"eval": "mrcr", "who": "m27", "arm": "native@openrouter:x", "rows": 100, "n": 100, "mean": 0.5,
              "scored": 100, "state": "screen:done"},
             {"eval": "ruler", "who": "m27", "arm": "native", "rows": 0, "n": 100, "mean": None, "scored": 0,
              "state": "screen:pending"}]
    head, mrcr, ruler = S.grid(table)
    assert head.split() == ["eval", "map:a", "native", "m27"]
    assert mrcr.split() == ["mrcr", "34/100", "0.400*", "100/100", "0.500"]
    assert ruler.split() == ["ruler", ".", "0/100~"]


def test_old_status_files_still_render() -> None:
    old = {"pipeline": "p", "pod": "x", "time": 1000.0, "runner_alive": True, "runner_pid": "123",
           "gpus": {"busy": [0], "total": "2 x 150.1 GB"}, "counts": {"done": 1, "running": 1},
           "steps": [{"key": "eval-k", "kind": "eval", "status": "running", "gpus": [0], "attempt": 1,
                      "label": "eval map:a mrcr@off screen n=100", "phase": "screen"}]}
    text = "\n".join(S.lines(S.checked(old, "hot", now=1005.0, pid_ok=True)))
    assert "1/2 done" in text and "runner alive (pid 123)" in text and "running" in text.split("evals")[1]


def test_a_hung_nvidia_smi_never_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = __import__("threading").Event()
    monkeypatch.setattr(S, "gpu_use", lambda: gate.wait() and [])
    smi, t0 = S._Smi(), time.monotonic()
    smi.poll(1000.0)
    smi.poll(1000.0 + S.STATUS_EVERY_S)          # still in flight: no second thread
    assert time.monotonic() - t0 < 1.0 and smi.hung_s(1000.0 + 2 * S.SMI_HUNG_S) is not None
    gate.set()


def test_checked_flags_a_dead_or_silent_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(paths.ENV_POD, "pod-t")
    base = {"pipeline": "p", "pod": "pod-t", "time": 1000.0, "runner_alive": True, "final": False,
            "counts": {"pending": 2}, "alerts": []}
    dead = S.checked({**base, "runner_pid": 2**22 + 12345}, "hot", now=1001.0)
    assert dead["runner_alive"] is False and "gone" in dead["alerts"][0]
    stale = S.checked({**base, "pod": "other", "runner_pid": 1}, "durable", now=1000.0 + 3 * S.STALE_S)
    assert stale["runner_alive"] is False and "old" in stale["alerts"][0]


def test_progress_lines(capsys: pytest.CaptureFixture[str]) -> None:
    with S.Progress("arm ev", 4, every_s=0.05) as p:
        p.add(1, 100)
        time.sleep(0.2)
        p.add(1, 100)
    out = capsys.readouterr().out.splitlines()
    assert len(out) >= 2 and out[-1].startswith("progress arm ev: 2/4 items here") and "tok/s" in out[-1]


def test_status_cli_reads_without_a_dag(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from kvt.cli import main

    assert main(["status", "configs/pipelines/fake.toml"]) == 1
    p = paths.hot(paths.run_status_rel("fake"))
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"pipeline": "fake", "pod": "x", "time": time.time(), "runner_alive": True,
                             "runner_pid": 1, "counts": {"done": 1}, "total": 1, "steps": [], "table": [],
                             "alerts": []}))
    assert main(["status", "fake", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["source"] == "hot"


def test_too_long_rows_count_as_rows_and_show_in_the_grid(tmp_path: Path) -> None:
    p = tmp_path / "r.jsonl"
    _rows(p, [{"rid": "a|first", "score": 1.0, "finish": "stop"}, {"rid": "b|first", "finish": "too_long"}],
          header=True)
    t = S._Tail(p, 1)
    t.update()
    assert t.ids == {"a", "b"} and t.long == {"b"} and set(t.vals) == {"a"}
    table = [{"eval": "mrcr", "who": "m", "arm": "native", "rows": 100, "n": 100, "mean": 0.5, "scored": 96,
              "too_long": 4, "state": "screen:done"}]
    assert S.grid(table)[1].split() == ["mrcr", "100/100", "0.500", "(4", "too", "long)"]
