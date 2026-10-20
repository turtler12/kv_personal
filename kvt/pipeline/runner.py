"""``kvt run | status | stop``: the one pipeline runner.

``kvt run P``: build and check the DAG (``kvt.pipeline.dag.plan``; ``--plan`` stops here), claim ``<durable>/WRITER``
(``--takeover`` for another pod's claim), take the pod's ledger, restore what the DAG needs, then tick every
:data:`TICK_S` (5 s) in ONE process:

* **Reconcile on start.** Every node's ``done()`` (a pure predicate on durable outputs) is authoritative: done nodes
  are marked done, ``done`` rows whose outputs vanished are re-run, failed / blocked / paused rows get a fresh set of
  retries. ``running`` rows of a previous runner are adopted when their pid is alive and is ``kvt step <key>``;
  otherwise (dead pid, or a stale heartbeat without a verifiable process) they are requeued.
* **Launch.** Ready steps (all deps done) in critical-path order get a contiguous GPU set from the
  :class:`~kvt.pipeline.scheduler.Scheduler`; each runs as its own session (``python -m kvt step <key>``) with
  ``CUDA_VISIBLE_DEVICES`` = its GPUs and ``OMP_NUM_THREADS`` / ``MKL_NUM_THREADS`` = its CPU threads, output to
  ``runs/<p>/logs/<step_key>/<attempt>.log``. A CUDA crash kills only the child.
* **Exit handling.** rc 0 and ``done()`` -> done (and a push). Anything else is a failure: up to
  ``PipelineConfig.retries`` retries after ``retry_backoff_s[attempt - 1]``; an OOM (rc :data:`OOM_EXIT` or an OOM
  line in the log tail) first halves the step's ``"auto"`` speed knobs (``kvt.pipeline.ledger.halve_auto``; recipe
  fields never change). A final failure marks every descendant ``blocked`` and stays visible; scores therefore only
  ever run after their eval succeeded.
* **I/O.** One thread does all durable I/O, serially: the WRITER heartbeat every 60 s (losing the claim stops
  launches and pushes), a push after each finished step and every ``push_every_s``, stage-2 / select_k resume slots
  every ``push_resume_every_s``, mid-pass moments every ``push_moments_every_s``, and a final full push at exit.
* **Stop.** ``kvt stop <glob> --pause`` asks matching steps to checkpoint and exit (training steps poll
  ``LedgerStopSignal``; other steps get SIGTERM, which flushes their RowLogs); a paused step is not retried until the
  next ``kvt run``. ``--finalize`` asks training steps (fit, control) to keep their best checkpoint and finish. The
  glob ``*`` also stops the runner from launching anything new.

Events go to the ledger and ``runs/<p>/events.jsonl``; ``runs/<p>/status.json`` is the last ``kvt status --json``.
"""

from __future__ import annotations

import contextlib
import fnmatch
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Literal

from kvt import paths
from kvt.config.schema import PipelineConfig, SpeedConfig
from kvt.pipeline.base import StepContext, StepKey
from kvt.pipeline.dag import BODIES, Dag, Node, PlanContext, load_bodies, load_context, plan, plan_lines
from kvt.pipeline.ledger import HEARTBEAT_S, STALE_S, Ledger, effective_speed, halve_auto
from kvt.pipeline.scheduler import Scheduler

log = logging.getLogger(__name__)

TICK_S = 5.0
OOM_EXIT = 75
"""Exit code ``kvt step`` returns on a CUDA out-of-memory error (the runner also scans the log tail)."""
OOM_PATTERNS = ("CUDA out of memory", "OutOfMemoryError", "CUBLAS_STATUS_ALLOC_FAILED", "cudaErrorMemoryAllocation")
LOG_TAIL_BYTES = 16384
POLLING_KINDS = frozenset({"fit", "control"})
"""Step kinds whose bodies poll the ledger stop signal (others are paused with SIGTERM)."""
STATUS_EVERY_S = 30.0
RUNNER_STOP = "stop_runner"
EXIT_OK, EXIT_FAILED, EXIT_PLAN, EXIT_STOPPED, EXIT_WRITER = 0, 1, 2, 3, 4

Command = Callable[[StepKey], Sequence[str]]


def step_command(key: StepKey) -> list[str]:
    """``python -m kvt step <key>`` with this interpreter."""
    return [sys.executable, "-m", "kvt", "step", str(key)]


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as f:
            return f.read().rsplit(")", 1)[-1].split()[0] != "Z"
    except OSError:
        return True


def cmdline_of(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return ""


def node_speed(ctx: PlanContext | None, node: Node, pipeline: PipelineConfig) -> SpeedConfig:
    """The step's base speed knobs: the pipeline's, overridden by its pair's."""
    pair = node.spec.args.get("pair")
    if ctx is not None and isinstance(pair, str) and pair in ctx.pairs:
        return pipeline.speed.over(ctx.pairs[pair].speed)
    return pipeline.speed


def log_attempt(pipeline: str, key: StepKey, attempt: int) -> int:
    """The log index for a launch: ``attempt``, moved past any log already present (restored from another pod)."""
    d = paths.hot(paths.run_log_rel(pipeline, str(key), 0)).parent
    have = [int(p.stem) for p in d.glob("*.log") if p.stem.isdigit()] if d.is_dir() else []
    return max([attempt, *[h + 1 for h in have]])


# ------------------------------------------------------------------------------------------------- I/O thread
class IoWorker:
    """The runner's single durable-I/O thread: WRITER heartbeat, periodic and on-demand pushes, final push."""

    def __init__(self, pipeline: PipelineConfig, pod: str, *, events: Callable[[str, Mapping[str, object]], None],
                 push_fn: Callable[..., object] | None = None, heartbeat_fn: Callable[[str], None] | None = None,
                 clock: Callable[[], float] = time.time, poll_s: float = 1.0) -> None:
        from kvt.store import sync, writer

        self.pipeline, self.pod, self.events, self.clock, self.poll_s = pipeline, pod, events, clock, poll_s
        self.push_fn = sync.push_report if push_fn is None else push_fn
        self.heartbeat_fn = writer.heartbeat if heartbeat_fn is None else heartbeat_fn
        self.lost: Exception | None = None
        self._wake = threading.Event()
        self._halt = threading.Event()
        self._requested = False
        now = clock()
        self._last = {"heartbeat": now, "files": now, "other": now, "moments": now}
        self._thread = threading.Thread(target=self._loop, name="kvt-io", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def request_push(self) -> None:
        self._requested = True
        self._wake.set()

    def _heartbeat(self) -> bool:
        from kvt.store.writer import WriterHeld

        try:
            self.heartbeat_fn(self.pod)
        except WriterHeld as e:
            self.lost = e
            self.events("writer_lost", {"error": str(e)})
            return False
        except OSError as e:
            self.events("writer_heartbeat_failed", {"error": repr(e)})
        self._last["heartbeat"] = self.clock()
        return True

    def _push(self, resume: Literal["all", "none", "moments", "other"]) -> None:
        if not self._heartbeat():
            return
        try:
            rep = self.push_fn(None, resume=resume)
        except Exception as e:  # noqa: BLE001 - a failed push is retried next round, never fatal
            self.events("push_failed", {"error": repr(e), "resume": resume})
            return
        copied = list(getattr(rep, "copied", []))
        refused = list(getattr(rep, "refused", []))
        if copied or refused:
            self.events("push", {"resume": resume, "copied": len(copied), "refused": [r for r, _ in refused][:20]})

    def due(self) -> Literal["all", "none", "moments", "other"] | None:
        """Which push is due now (None: nothing)."""
        p, now = self.pipeline, self.clock()
        files = self._requested or now - self._last["files"] >= p.push_every_s
        other = now - self._last["other"] >= p.push_resume_every_s
        moments = now - self._last["moments"] >= p.push_moments_every_s
        if not (files or other or moments):
            return None
        if other and moments:
            return "all"
        return "other" if other else "moments" if moments else "none"

    def step(self) -> None:
        """One iteration (the thread body; tests call it directly)."""
        if self.lost is not None:
            return
        mode = self.due()
        now = self.clock()
        if mode is not None:
            self._requested = False
            self._push(mode)
            self._last["files"] = now
            if mode in ("all", "other"):
                self._last["other"] = now
            if mode in ("all", "moments"):
                self._last["moments"] = now
        elif now - self._last["heartbeat"] >= 60.0:
            self._heartbeat()

    def _loop(self) -> None:
        while not self._halt.is_set():
            self.step()
            self._wake.wait(self.poll_s)
            self._wake.clear()

    def close(self, *, final_push: bool = True) -> None:
        self._halt.set()
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=600)
        if final_push and self.lost is None:
            self._push("all")


# ------------------------------------------------------------------------------------------------- runner
@dataclass
class _Child:
    key: StepKey
    proc: subprocess.Popen[bytes] | None     # None: adopted from a previous runner (not our child)
    pid: int
    gpus: tuple[int, ...]
    log_path: Path | None
    beat: float


class Runner:
    """Ticks the DAG to completion (module doc). ``command`` builds a step's argv (tests pass fake steps); ``io`` =
    the I/O thread (None: no WRITER heartbeat / pushes)."""

    def __init__(self, dag: Dag, *, pipeline: PipelineConfig, ledger: Ledger, scheduler: Scheduler,
                 ctx: PlanContext | None = None, command: Command = step_command, io: IoWorker | None = None,
                 clock: Callable[[], float] = time.time, tick_s: float = TICK_S, cwd: Path | None = None) -> None:
        self.dag, self.pipeline, self.ledger, self.sched, self.ctx = dag, pipeline, ledger, scheduler, ctx
        self.command, self.io, self.clock, self.tick_s = command, io, clock, tick_s
        self.cwd = paths.repo_root() if cwd is None else cwd
        self.children: dict[StepKey, _Child] = {}
        self.not_before: dict[StepKey, float] = {}
        self._status_at = -float("inf")
        self._events_lock = threading.Lock()

    # -- events / status ----------------------------------------------------------------------------------------------
    def event(self, key: StepKey | str | None, name: str, detail: Mapping[str, object] | None = None) -> None:
        line = self.ledger.event(key, name, detail)
        with self._events_lock, contextlib.suppress(OSError):
            path = paths.hot(paths.run_events_rel(self.pipeline.name))
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(line, sort_keys=True) + "\n")

    def write_status(self, force: bool = False) -> None:
        now = self.clock()
        if not force and now - self._status_at < STATUS_EVERY_S:
            return
        self._status_at = now
        from kvt.store import atomic

        with contextlib.suppress(OSError):
            atomic.write_json_atomic(paths.hot(paths.run_status_rel(self.pipeline.name)),
                                     status_snapshot(self.dag, self.ledger, self.pipeline))

    # -- start --------------------------------------------------------------------------------------------------------
    def _done(self, node: Node) -> bool:
        try:
            return bool(node.done())
        except Exception as e:  # noqa: BLE001 - a broken predicate means "not done", and is reported
            self.event(node.key, "done_check_failed", {"error": repr(e)})
            return False

    def start(self) -> None:
        """Reconcile the ledger with the DAG and the durable outputs (module doc)."""
        led = self.ledger
        for k, n in self.dag.steps.items():
            led.ensure(k, n.phase)
        rows = {r["step_key"]: r for r in led.rows()}
        for k, n in self.dag.steps.items():
            r = rows.get(str(k), {})
            st = r.get("status", "pending")
            if st == "running" and self._adopt(n, r):
                continue
            if st == "running":
                self.event(k, "requeue", {"reason": "process gone", "pid": r.get("pid")})
            if self._done(n):
                if st != "done":
                    led.mark(k, "done", finished=self.clock())
                    self.event(k, "done", {"verified": True})
                continue
            led.clear_stop(k)
            fresh = st in ("failed", "blocked", "paused")
            led.mark(k, "pending", pid=None, pgid=None, gpus=None, **({"attempt": 0} if fresh else {}))
        led.set_meta(RUNNER_STOP, None)
        self.write_status(force=True)

    def _adopt(self, node: Node, row: Mapping[str, object]) -> bool:
        pid = row.get("pid")
        hb = row.get("heartbeat")
        if not isinstance(pid, int) or not pid_alive(pid):
            return False
        if f"step {node.key}" not in cmdline_of(pid):
            stale = not isinstance(hb, int | float) or self.clock() - hb > STALE_S
            if stale:
                return False
        gpus = tuple(row.get("gpus") or ())  # type: ignore[arg-type]
        self.sched.adopt(node.key, gpus, node.res)
        self.children[node.key] = _Child(node.key, None, pid, gpus, None, self.clock())
        self.event(node.key, "adopt", {"pid": pid, "gpus": list(gpus)})
        return True

    # -- tick ---------------------------------------------------------------------------------------------------------
    def statuses(self) -> dict[StepKey, str]:
        rows = {r["step_key"]: r["status"] for r in self.ledger.rows()}
        return {k: str(rows.get(str(k), "pending")) for k in self.dag.steps}

    def stopping(self) -> bool:
        return self.ledger.meta(RUNNER_STOP) is not None or (self.io is not None and self.io.lost is not None)

    def tick(self) -> bool:
        """One scheduling round; False once nothing is running and nothing more can start."""
        now = self.clock()
        for child in list(self.children.values()):
            self._poll(child, now)
        st = self.statuses()
        done = frozenset(k for k, s in st.items() if s == "done")
        ready = [k for k in self.dag.ready(done)
                 if st[k] in ("pending", "ready") and k not in self.children and self.not_before.get(k, 0) <= now]
        if not self.stopping():
            ordered = self.dag.order(ready)
            for a in self.sched.pick([(k, self.dag.steps[k].res) for k in ordered]):
                self._launch(self.dag.steps[a.key], a.gpus)
        self.write_status()
        if self.children:
            return True
        if self.stopping():
            return False
        waiting = [k for k in self.dag.ready(done) if st[k] in ("pending", "ready") and k not in self.children]
        return bool(waiting)

    def _launch(self, node: Node, gpus: tuple[int, ...]) -> None:
        k = node.key
        row = self.ledger.row(k) or {}
        attempt = int(row.get("attempt") or 0) + 1   # type: ignore[call-overload]
        idx = log_attempt(self.pipeline.name, k, attempt)
        rel = paths.run_log_rel(self.pipeline.name, str(k), idx)
        log_path = paths.hot(rel)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
        env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = str(max(1, node.res.cpu_threads))
        logf: IO[bytes] = open(log_path, "ab")  # noqa: SIM115 - handed to the child, closed below
        try:
            proc = subprocess.Popen(list(self.command(k)), stdout=logf, stderr=subprocess.STDOUT, env=env,
                                    cwd=self.cwd, start_new_session=True)
        except OSError as e:
            logf.close()
            self.sched.release(k)
            self.ledger.mark(k, "pending", attempt=attempt, error=f"launch failed: {e!r}")
            self._failure(node, attempt, None, f"launch failed: {e!r}", log_path)
            return
        logf.close()
        now = self.clock()
        self.ledger.mark(k, "running", attempt=attempt, pid=proc.pid, pgid=proc.pid, gpus=list(gpus), started=now,
                         heartbeat=now, finished=None, rc=None, error=None, log=rel)
        self.children[k] = _Child(k, proc, proc.pid, gpus, log_path, now)
        self.event(k, "start", {"attempt": attempt, "pid": proc.pid, "gpus": list(gpus), "log": rel})

    def _poll(self, child: _Child, now: float) -> None:
        if child.proc is not None:
            rc = child.proc.poll()
            alive = rc is None
        else:
            rc, alive = None, pid_alive(child.pid)
        if alive:
            if now - child.beat >= HEARTBEAT_S:
                self.ledger.heartbeat(child.key, now)
                child.beat = now
            return
        del self.children[child.key]
        self.sched.release(child.key)
        self._exited(self.dag.steps[child.key], rc, child)

    def _exited(self, node: Node, rc: int | None, child: _Child) -> None:
        k, led, now = node.key, self.ledger, self.clock()
        row = led.row(k) or {}
        attempt = int(row.get("attempt") or 1)  # type: ignore[call-overload]
        stop = led.stop_request(k)
        if stop == "pause":
            led.clear_stop(k)
            led.mark(k, "paused", finished=now, rc=rc, pid=None)
            self.event(k, "pause", {"attempt": attempt, "rc": rc})
            return
        if rc in (0, None) and self._done(node):
            led.clear_stop(k)
            led.mark(k, "done", finished=now, rc=rc, error=None, pid=None)
            self.event(k, "done", {"attempt": attempt, "rc": rc})
            if self.io is not None:
                self.io.request_push()
            return
        why = "exited 0 but its outputs are incomplete (done() is false)" if rc == 0 else \
            "adopted process ended without finished outputs" if rc is None else f"exit code {rc}"
        self._failure(node, attempt, rc, why, child.log_path)

    def _failure(self, node: Node, attempt: int, rc: int | None, why: str, log_path: Path | None) -> None:
        k, led, now = node.key, self.ledger, self.clock()
        if rc == OOM_EXIT or (rc not in (0, None) and _log_has_oom(log_path)):
            base = node_speed(self.ctx, node, self.pipeline)
            halved = halve_auto(base, led.knobs(k))
            if halved:
                led.record_knobs(k, halved)
                self.event(k, "oom_halve", {"attempt": attempt, "knobs": halved})
            why = f"out of memory ({why})"
        if attempt <= self.pipeline.retries:
            wait = self.pipeline.retry_backoff_s[attempt - 1]
            self.not_before[k] = now + wait
            led.mark(k, "pending", finished=now, rc=rc, error=why, pid=None)
            self.event(k, "retry", {"attempt": attempt, "rc": rc, "error": why, "backoff_s": wait})
            return
        led.mark(k, "failed", finished=now, rc=rc, error=why, pid=None)
        self.event(k, "fail", {"attempt": attempt, "rc": rc, "error": why})
        for d in sorted(self.dag.descendants(k), key=str):
            led.mark(d, "blocked", error=f"blocked by failed {k}")

    # -- loop ---------------------------------------------------------------------------------------------------------
    def exit_code(self) -> int:
        st = self.statuses()
        if self.io is not None and self.io.lost is not None:
            return EXIT_WRITER
        if any(s == "failed" for s in st.values()):
            return EXIT_FAILED
        if all(s == "done" for s in st.values()):
            return EXIT_OK
        return EXIT_STOPPED

    def loop(self, *, final_push: bool = True) -> int:
        try:
            while self.tick():
                time.sleep(self.tick_s)
        finally:
            self.write_status(force=True)
            if self.io is not None:
                self.io.close(final_push=final_push)
            self.ledger.set_meta(RUNNER_STOP, None)
        rc = self.exit_code()
        self.event(None, "runner_exit", {"rc": rc})
        return rc


def _log_has_oom(path: Path | None) -> bool:
    if path is None:
        return False
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - LOG_TAIL_BYTES))
            tail = f.read().decode(errors="replace")
    except OSError:
        return False
    return any(p in tail for p in OOM_PATTERNS)


# ------------------------------------------------------------------------------------------------- status
def status_snapshot(dag: Dag, ledger: Ledger, pipeline: PipelineConfig) -> dict[str, object]:
    """The ``kvt status --json`` object: counts per status, every non-pending step, GPU use, runner liveness."""
    now = time.time()
    rows = {r["step_key"]: r for r in ledger.rows()}
    counts: dict[str, int] = {}
    steps, busy = [], []
    for k, n in dag.steps.items():
        r = rows.get(str(k), {})
        st = str(r.get("status", "pending"))
        counts[st] = counts.get(st, 0) + 1
        if st == "running":
            busy += list(r.get("gpus") or ())  # type: ignore[arg-type]
        if st != "pending":
            hb = r.get("heartbeat")
            steps.append({"key": str(k), "kind": k.kind, "phase": n.phase, "label": n.label, "status": st,
                          "attempt": r.get("attempt"), "gpus": list(r.get("gpus") or ()), "pid": r.get("pid"),  # type: ignore[arg-type]
                          "heartbeat_age_s": None if not isinstance(hb, int | float) else round(now - hb, 1),
                          "error": r.get("error"), "log": r.get("log")})
    runner_pid = ledger.meta("runner_pid")
    return {"pipeline": pipeline.name, "time": now, "runner_pid": runner_pid,
            "runner_alive": pid_alive(int(runner_pid)) if runner_pid and runner_pid.isdigit() else False,
            "pod": ledger.meta("pod"), "gpus": {"total": pipeline.gpus, "busy": sorted(busy)},
            "counts": counts, "stale_after_s": STALE_S, "steps": steps}


def status_lines(snap: Mapping[str, object]) -> list[str]:
    counts = snap["counts"]
    gpus = snap["gpus"]
    out = [f"pipeline {snap['pipeline']}  runner {'alive' if snap['runner_alive'] else 'not running'}"
           f" (pid {snap['runner_pid']})  GPUs busy {len(gpus['busy'])}/{gpus['total']}",  # type: ignore[index]
           "  " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items()))]  # type: ignore[union-attr]
    for s in snap["steps"]:  # type: ignore[attr-defined]
        if s["status"] in ("running", "failed", "paused"):
            extra = f" gpus={s['gpus']} hb={s['heartbeat_age_s']}s" if s["status"] == "running" else \
                f" error={s['error']}"
            out.append(f"  {s['status']:8s} {s['key']}  {s['label']}  attempt={s['attempt']}{extra}")
    return out


# ------------------------------------------------------------------------------------------------- entry points
def restrict(dag: Dag, kinds: Iterable[str]) -> Dag:
    """The sub-DAG of the given step kinds plus everything they depend on."""
    want = {k for k in dag.steps if k.kind in set(kinds)}
    todo = list(want)
    while todo:
        for d in dag.steps[todo.pop()].deps:
            if d not in want:
                want.add(d)
                todo.append(d)
    return Dag(steps={k: n for k, n in dag.steps.items() if k in want}, issues=list(dag.issues),
               pipeline=dag.pipeline)


def _take_ledger(ledger: Ledger, ctx: PlanContext, pod: str, dag: Dag) -> None:
    other = ledger.meta("runner_pid")
    if other and other.isdigit() and int(other) != os.getpid() and pid_alive(int(other)) \
            and "kvt" in cmdline_of(int(other)):
        raise RuntimeError(f"another runner (pid {other}, pipeline {ledger.meta('pipeline')!r}) owns "
                           f"{ledger.path}; one runner per pod")
    for k, v in (("pipeline", ctx.pipeline.name), ("pipeline_path", str(ctx.path)), ("runner_pid", str(os.getpid())),
                 ("pod", pod), ("plan_sha", dag.sha())):
        ledger.set_meta(k, v)


def restore_scope(dag: Dag) -> list[str]:
    """What a fresh pod restores before running: the runner's own ``runs/<p>/`` and every node's inputs + outputs."""
    rels = [paths.run_rel(dag.pipeline)]
    for n in dag.steps.values():
        rels += [*n.inputs(), *n.outputs()]
    return list(dict.fromkeys(rels))


def planned_node(key: str, ledger: Ledger | None = None) -> tuple[Node, PlanContext]:
    """For ``kvt step <key>`` (``kvt/pipeline/steps.py run_step``): rebuild the DAG of the pipeline this pod's runner
    runs (ledger meta ``pipeline_path``) and return the node and its context. Refuses a key that is not in the plan
    (the pipeline TOML was edited since ``kvt run`` started: restart the runner)."""
    led = Ledger() if ledger is None else ledger
    path = led.meta("pipeline_path")
    if not path:
        raise LookupError(f"{led.path}: no pipeline recorded (steps are launched by kvt run)")
    ctx = load_context(Path(path))
    dag = plan(ctx)
    k = StepKey.parse(key)
    if k not in dag.steps:
        raise LookupError(f"{key} is not a step of {path} (plan sha {dag.sha()} vs the runner's "
                          f"{led.meta('plan_sha')}); restart kvt run after editing configs")
    return dag.steps[k], ctx


def step_context(node: Node, ctx: PlanContext, ledger: Ledger | None = None,
                 log_fn: Callable[[str], None] = print) -> StepContext:
    """The ``StepContext`` a step body runs with: devices 0..gpus-1 (after CUDA_VISIBLE_DEVICES), the pipeline + pair
    speed knobs with the ledger's resolved / OOM-halved values applied, the roots and the attempt number."""
    led = Ledger() if ledger is None else ledger
    row = led.row(node.key) or {}
    speed = effective_speed(node_speed(ctx, node, ctx.pipeline), led.knobs(node.key))
    return StepContext(gpus=tuple(range(node.res.gpus)), speed=speed, hot=paths.hot_root(),
                       durable=paths.durable_root(), attempt=int(row.get("attempt") or 1),  # type: ignore[call-overload]
                       log=log_fn)


def run(pipeline: Path, *, plan_only: bool, takeover: bool, kinds: Iterable[str] | None = None,
        restore: bool = True) -> int:
    """``kvt run``: plan, then (unless ``plan_only``) claim, restore and run (module doc); ``kinds`` restricts the run
    to those step kinds and their dependencies (e.g. ``("scorer_env",)`` from ``scripts/pod_setup.sh``)."""
    from kvt.store import sync, writer

    ctx = load_context(Path(pipeline))
    dag = plan(ctx)
    if kinds:
        dag = restrict(dag, kinds)
    print("\n".join(plan_lines(dag)))
    if dag.errors():
        print(f"kvt run: {len(dag.errors())} plan error(s); nothing ran", file=sys.stderr)
        return EXIT_PLAN
    if plan_only:
        return EXIT_OK
    load_bodies()
    missing = sorted({k.kind for k in dag.steps} - set(BODIES))
    if missing:
        print(f"kvt run: no step bodies for kinds {missing} (kvt/pipeline/steps.py)", file=sys.stderr)
        return EXIT_PLAN
    pod = writer.pod_id()
    sync.probe()
    writer.claim(ctx.pipeline.name, pod, takeover=takeover)
    ledger = Ledger()
    _take_ledger(ledger, ctx, pod, dag)
    if restore:
        rep = sync.restore_report(restore_scope(dag))
        print(f"restore: {len(rep.copied)} copied, {rep.skipped} up to date, {len(rep.refused)} skipped")
    runner: Runner | None = None

    def on_term(signum: int, frame: object) -> None:
        ledger.set_meta(RUNNER_STOP, "pause")

    signal.signal(signal.SIGTERM, on_term)
    io = IoWorker(ctx.pipeline, pod, events=lambda e, d: runner.event(None, e, d) if runner else None)
    runner = Runner(dag, pipeline=ctx.pipeline, ledger=ledger, scheduler=Scheduler(ctx.pipeline.gpus), ctx=ctx,
                    io=io)
    runner.start()
    io.start()
    return runner.loop()


def status(pipeline: Path, *, as_json: bool) -> int:
    """``kvt status [--json]``: the DAG's state from this pod's ledger."""
    ctx = load_context(Path(pipeline))
    snap = status_snapshot(plan(ctx), Ledger(), ctx.pipeline)
    print(json.dumps(snap, sort_keys=True) if as_json else "\n".join(status_lines(snap)))
    return 0


def stop(pattern: str, *, mode: Literal["finalize", "pause"]) -> int:
    """``kvt stop <glob> --finalize|--pause`` (module doc). The glob matches step keys (``fit-*``, a full key) or
    kinds; ``*`` also stops the runner from launching new steps. Returns 0, or 1 when nothing matched."""
    ledger = Ledger()
    hits = 0
    for r in ledger.rows():
        key, kind = str(r["step_key"]), str(r["kind"])
        if r["status"] != "running" or not (fnmatch.fnmatchcase(key, pattern) or fnmatch.fnmatchcase(kind, pattern)):
            continue
        if mode == "finalize" and kind not in POLLING_KINDS:
            print(f"skip {key}: --finalize applies to {sorted(POLLING_KINDS)} steps only")
            continue
        ledger.request_stop(key, mode)
        hits += 1
        pgid = r.get("pgid")
        if mode == "pause" and kind not in POLLING_KINDS and isinstance(pgid, int) and pid_alive(pgid):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pgid, signal.SIGTERM)
        print(f"{mode} requested: {key}")
    if pattern == "*":
        ledger.set_meta(RUNNER_STOP, mode)
        print("runner: no new steps will start")
        return 0
    return 0 if hits else 1


__all__ = ["EXIT_FAILED", "EXIT_OK", "EXIT_PLAN", "EXIT_STOPPED", "EXIT_WRITER", "OOM_EXIT", "IoWorker", "Runner",
           "planned_node", "restore_scope", "restrict", "run", "status", "status_snapshot", "step_context", "stop"]
