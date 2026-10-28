"""``kvt wait``: done / step glob, a failed step (log tail), a dead or exited runner, a stall, timeout, planning."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from kvt import paths
from kvt.pipeline import wait as W

P = "pw"


@pytest.fixture
def hot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(paths.ENV_HOT, str(tmp_path / "hot"))
    monkeypatch.setenv(paths.ENV_DURABLE, str(tmp_path / "durable"))
    monkeypatch.setenv(paths.ENV_POD, "pod-w")
    monkeypatch.setattr(W, "runner_pid", lambda: os.getpid())
    (tmp_path / "hot" / "_hot").mkdir(parents=True)
    return tmp_path / "hot"


def step(key: str, status: str, **kw: object) -> dict[str, object]:
    return {"key": key, "label": kw.pop("label", key), "status": status, "attempt": 1, **kw}


def put(steps: list[dict[str, object]], *, final: bool = False, pid: int | None = None, left: list[str] | None = None,
        age: float = 0.0) -> None:
    counts: dict[str, int] = {}
    for s in steps:
        counts[str(s["status"])] = counts.get(str(s["status"]), 0) + 1
    snap = {"pipeline": P, "pod": "pod-w", "time": time.time() - age, "final": final, "runner_alive": not final,
            "runner_pid": os.getpid() if pid is None else pid, "counts": counts, "steps": steps, "alerts": [],
            "total": len(steps)}
    if left is not None:
        snap["needed_left"] = left
    f = paths.hot(paths.run_status_rel(P))
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(snap))


def event(name: str, key: str | None = None, **detail: object) -> None:
    f = paths.hot(paths.run_events_rel(P, "pod-w"))
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "a") as fh:
        fh.write(json.dumps({"ts": time.time(), "step_id": key, "event": name, "attempt": detail.get("attempt"),
                             "detail": detail}) + "\n")


def run(until: str = "done", script: list | None = None, **kw: object) -> tuple[int, list[str]]:
    """``wait`` with a fake clock (+100 s per poll); ``script`` callables run one per poll."""
    out: list[str] = []
    now = [time.time()]
    todo = list(script or [])

    def sleep(_: float) -> None:
        now[0] += 100.0
        if todo:
            todo.pop(0)()
        assert now[0] < time.time() + 1e6, "wait did not return"

    rc = W.wait(P, until=until, out=out.append, clock=lambda: now[0], sleep=sleep, **kw)
    return rc, out


def dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def test_returns_when_every_step_is_done_and_prints_new_events(hot: Path) -> None:
    put([step("eval-a", "running"), step("eval-b", "pending")])
    event("start", "eval-old")   # before wait started: not printed

    def finish() -> None:
        event("done", "eval-a", attempt=1, rc=0)
        put([step("eval-a", "done"), step("eval-b", "done")])

    rc, out = run(script=[finish])
    assert rc == W.EXIT_DONE and out[-1] == f"DONE {P}: 2 steps done"
    assert any("done  eval-a  attempt=1  rc=0" in x for x in out) and not any("eval-old" in x for x in out)


def test_a_failed_step_exits_at_once_with_its_log_tail(hot: Path) -> None:
    log = "runs/pw/logs/a/pod-w-1.log"
    paths.hot(log).parent.mkdir(parents=True)
    paths.hot(log).write_text("".join(f"line {i}\n" for i in range(100)) + "ValueError: bad config\n")
    put([step("eval-a", "failed", error="exit code 1: ValueError: bad config", log=log), step("eval-b", "running")])
    rc, out = run()
    assert rc == W.EXIT_FAILED and out[0].startswith("FAILED eval-a (attempt 1): exit code 1: ValueError")
    assert out[-1] == "  ValueError: bad config" and len(out) == 2 + W.TAIL_LINES


def test_dead_runner_is_reported(hot: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(W, "runner_pid", lambda: None)
    (hot / "_hot" / f"runner-{P}.log").write_text("Traceback\nKilled\n")
    put([step("eval-a", "running")], pid=dead_pid())
    rc, out = run()
    head = [x for x in out if not x.startswith("ALERT ")][0]   # the status's own alert prints first
    assert rc == W.EXIT_DEAD and head.startswith("RUNNER DEAD (pid") and "gone" in head
    assert out[-1] == "  Killed"


def test_exited_runner_with_steps_left(hot: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(W, "runner_pid", lambda: None)
    put([step("eval-a", "paused"), step("eval-b", "done")], final=True)
    rc, out = run()
    assert rc == W.EXIT_DEAD and out[0].startswith("RUNNER EXITED with 1 steps not done")


def test_unneeded_pending_steps_count_as_done(hot: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(W, "runner_pid", lambda: None)
    put([step("stats-a", "pending"), step("eval-b", "done")], final=True, left=[])
    assert run()[0] == W.EXIT_DONE


def test_stall_exits_with_the_running_step_log(hot: Path) -> None:
    log = "runs/pw/logs/a/pod-w-1.log"
    paths.hot(log).parent.mkdir(parents=True)
    paths.hot(log).write_text("progress eval: 3/9\n")
    old = time.time() - 10_000
    os.utime(paths.hot(log), (old, old))
    put([step("eval-a", "running", log=log)])
    rc, out = run(stall_s=250.0, script=[lambda: put([step("eval-a", "running", log=log)])] * 10)
    head = next(x for x in out if x.startswith("STALLED"))   # after the status's alert and the 5-min report line
    assert rc == W.EXIT_STALL and head.startswith("STALLED: no event and no log output for 5m")
    assert out[-1] == "  progress eval: 3/9"


def test_log_output_keeps_a_slow_step_alive(hot: Path) -> None:
    log = paths.hot("runs/pw/logs/a/pod-w-1.log")
    log.parent.mkdir(parents=True)
    log.write_text("x\n")
    put([step("eval-a", "running", log="runs/pw/logs/a/pod-w-1.log")])
    n = [0]

    def beat() -> None:   # the step prints every poll (its mtime follows the fake clock)
        n[0] += 1
        t = time.time() + 100.0 * n[0]
        os.utime(log, (t, t))
        if n[0] == 6:
            put([step("eval-a", "done")])

    assert run(stall_s=150.0, script=[beat] * 6)[0] == W.EXIT_DONE


def test_until_glob(hot: Path) -> None:
    put([step("eval-a", "done", label="eval map mrcr"), step("eval-b", "running"), step("plot-x", "pending")])
    assert run(until="*mrcr*")[0] == W.EXIT_DONE
    rc, out = run(until="fit-*")
    assert rc == W.EXIT_USAGE and "no step of pw matches 'fit-*'" in out[0]


def test_until_glob_blocked_names_the_failed_ancestor(hot: Path) -> None:
    put([step("fit-a", "failed", error="exit code 1: boom"), step("eval-a", "blocked", error="blocked by failed fit-a"),
         step("eval-b", "running")])
    rc, out = run(until="eval-a")
    assert rc == W.EXIT_FAILED and out[0].startswith("FAILED fit-a")
    put([step("fit-a", "failed", error="boom"), step("eval-b", "done")])
    rc, out = run(until="eval-b")
    assert rc == W.EXIT_DONE and out[0].startswith("note: fit-a failed (not waited on)")


def test_timeout(hot: Path) -> None:
    put([step("eval-a", "running")])
    event("start", "eval-a")
    rc, out = run(timeout_s=250.0, stall_s=1e9)
    assert rc == W.EXIT_TIMEOUT and out[-1].startswith("TIMEOUT after")


def test_planning_runner_without_status_then_done(hot: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rc, out = run(script=[lambda: put([step("eval-a", "done")])])
    assert rc == W.EXIT_DONE
    monkeypatch.setattr(W, "runner_pid", lambda: None)
    paths.hot(paths.run_status_rel(P)).unlink()
    rc, out = run()
    assert rc == W.EXIT_DEAD and out[0] == f"RUNNER DEAD: no runner on this pod and no status.json for {P}"


def test_status_of_a_previous_runner_waits_for_the_new_one(hot: Path) -> None:
    """A final status.json of an earlier runner while a new runner plans: not 'exited', it waits."""
    put([step("eval-a", "pending")], final=True, pid=dead_pid())
    rc, _ = run(script=[lambda: put([step("eval-a", "done")])])
    assert rc == W.EXIT_DONE


def test_done_pipeline_while_a_runner_of_other_pipelines_lives(hot: Path) -> None:
    """The pod's live runner (its lease: other pipelines) is not this pipeline's: an earlier runner's final status
    that is done is DONE at once, one with steps left is an exited runner, and no status at all is no runner."""
    from kvt.pipeline.lease import Lease

    Lease(["other"]).write()                            # the live runner (runner_pid = this pid) runs "other"
    put([step("eval-a", "done")], final=True, pid=dead_pid())
    rc, out = run(script=[])
    assert rc == W.EXIT_DONE and out[-1] == f"DONE {P}: 1 steps done"
    put([step("eval-a", "pending")], final=True, pid=dead_pid())
    rc, out = run()
    assert rc == W.EXIT_DEAD and out[0].startswith("RUNNER EXITED with 1 steps not done")
    paths.hot(paths.run_status_rel(P)).unlink()
    rc, out = run()
    assert rc == W.EXIT_DEAD and "runs other pipelines" in out[0]
    Lease(["other", P]).write()                         # this pipeline joins it: an old status means it plans
    put([step("eval-a", "pending")], final=True, pid=dead_pid())
    rc, _ = run(script=[lambda: put([step("eval-a", "done")])])
    assert rc == W.EXIT_DONE


def test_cli_parses_wait() -> None:
    from kvt.cli import build_parser

    a = build_parser().parse_args(["wait", "configs/pipelines/x.toml", "--until", "eval-*", "--timeout", "60",
                                   "--stall", "5"])
    assert (a.until, a.timeout, a.stall) == ("eval-*", 60.0, 5.0) and a.handler.__name__ == "_wait"


def test_runner_pid_reads_the_lock_file_without_taking_the_lock(hot: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.pipeline import runner as R

    monkeypatch.undo()
    monkeypatch.setenv(paths.ENV_HOT, str(hot))
    assert W.runner_pid() is None
    with R.runner_lock():
        kvt = b"kvt" in Path("/proc/self/cmdline").read_bytes()   # a pid counts only when its argv names kvt
        assert W.runner_pid() == (os.getpid() if kvt else None)
    R.runner_lock_path().write_text(f"{dead_pid()}\n")
    assert W.runner_pid() is None
    from kvt.pipeline.lease import Lease

    Lease(["pw"]).write()                               # kvt up's lease while the runner plans (no lock yet)
    assert W.runner_pid() == (os.getpid() if kvt else None)
