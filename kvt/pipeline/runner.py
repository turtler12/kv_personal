"""``kvt run | status | stop``: the one pipeline runner.

``kvt run P``: build and check the DAG (``kvt.pipeline.dag.plan``; ``--plan`` stops here and prints the diff against
the frozen plan), claim ``<durable>/WRITERS/<p>.json`` (``kvt.store.writer``: refused while another pod runs P
or another running pipeline writes one of its outputs; ``--takeover`` overrides), take the pod's ledger, restore
what the DAG needs (:func:`restore_pipeline`), check the plan against the frozen ``runs/<p>/plan.json`` (a changed plan
is refused unless ``--replan``, which accepts and rewrites it), then tick every :data:`TICK_S` (5 s), or as soon as a
child exits, in ONE process.
Cadences, heartbeat and staleness come from ``globals [runner]``.

* **Reconcile on start.** Every node's ``done()`` (a pure predicate on durable outputs) is authoritative: done nodes
  are marked done, ``done`` rows whose outputs vanished are re-run, failed / blocked / paused rows get a fresh set of
  retries. ``running`` rows of a previous runner are adopted when their pid is alive and is ``kvt step <key>``;
  otherwise (dead pid, or a stale heartbeat without a verifiable process) they are requeued.
* **Launch.** Ready steps (all deps done) in critical-path order get a contiguous GPU set from the
  :class:`~kvt.pipeline.scheduler.Scheduler`; each runs as its own session (``python -m kvt step <key> --pipeline P``)
  with ``CUDA_VISIBLE_DEVICES`` = its GPUs (mapped through the runner's own list, :func:`visible_devices`) and
  ``OMP_NUM_THREADS`` / ``MKL_NUM_THREADS`` = its CPU threads, output to ``runs/<p>/logs/<step_id>/<pod>-<attempt>.log``. A CUDA crash kills only the child. A tensor-parallel step
  (``Resources.tp`` = N > 1, ``kvt.pipeline.tensor_parallel``) runs as ``torchrun`` with N rank processes on its GPUs
  (each rank ``cpu_threads / N`` threads); the ledger tracks the torchrun process, which forwards SIGTERM to the ranks
  and fails the step when one rank fails; rank 0 writes the step's ledger rows, heartbeats and outputs.
* **Batches.** A ready local eval / native / traces node that no free GPU can take now joins a launched process of
  the same arm (:func:`arm_signature`: same kind, arm and resources; shared evenly among this tick's processes of that
  arm): its ledger row is ``running`` with that pid, and the process runs it after its own node on the models it
  already loaded (``kvt.pipeline.steps.run_step``), marking each node done as it finishes, so its score starts at
  once. When the process exits, every node of it that is not done is a failure of that node (retried alone).
* **Exit handling.** rc 0 and ``done()`` -> done (and a push). Anything else is a failure: up to
  ``PipelineConfig.retries`` retries after ``retry_backoff_s[attempt - 1]``. A GPU OOM (rc :data:`OOM_EXIT`, or
  the node's own ledger error :data:`OOM_ERROR`: always for a node of a batch process, and marked by any rank of a
  tensor-parallel step) is retried at once with memory scale ``0.5 ** OOMs`` (:data:`~kvt.models.placement.MEM_SCALE_ENV`,
  which every ``"auto"`` sizer multiplies its room by); the second OOM widens the step's layout (:func:`wider`);
  when nothing is left to change it fails. A host OOM (the cgroup's ``oom_kill`` count rose) fails at once. A final
  failure marks every descendant ``blocked`` and stays visible; scores therefore only ever run after their eval
  succeeded.
* **Busy GPUs.** Before a launch the runner reads ``nvidia-smi``: a GPU holding more than :data:`FOREIGN_GB` that no
  step of this runner holds counts as busy (logged) until it is freed.
* **I/O.** One thread does all durable I/O, serially: the claim heartbeat every ``heartbeat_s`` and before each push
  (losing the claim stops launches and pushes), a push after each finished step and every ``push_every_s``, stage-2 /
  stage-1 resume slots every ``push_resume_every_s``, mid-pass moments every ``push_moments_every_s`` (only with
  ``push_stats``: by default stage-1 moments stay on hot, ``kvt.paths.pushable``), and a final full
  push at exit; then the claim is released.
* **Stop.** ``kvt stop <glob> --pause`` asks matching steps to checkpoint and exit (training steps poll
  ``LedgerStopSignal``; other steps get SIGTERM, which flushes their RowLogs); a paused step is not retried until the
  next ``kvt run``. ``--finalize`` asks training steps (fit, control) to keep their best checkpoint and finish. The
  glob ``*`` also stops the runner from launching anything new.

Events go to the ledger and ``runs/<p>/events.<pod>.jsonl``; ``runs/<p>/status.json`` is the last ``kvt status
--json``.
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
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Literal

from kvt import paths
from kvt.config.schema import PipelineConfig, RunnerRules, SpeedConfig
from kvt.models.placement import GB, MEM_SCALE_ENV, Gpus, oom_kills
from kvt.pipeline.base import Resources, StepContext, StepKey
from kvt.pipeline.dag import Dag, Node, PlanContext, load_context, nodes, plan, plan_diff, plan_lines
from kvt.pipeline.ledger import Ledger
from kvt.pipeline.scheduler import Assignment, Scheduler
from kvt.pipeline.steps import missing_bodies
from kvt.store import sync

log = logging.getLogger(__name__)

TICK_S = 5.0
EXIT_POLL_S = 0.1
"""How often the runner checks its children for an exit between ticks."""
OOM_EXIT = 75
"""Exit code ``kvt step`` returns on a CUDA out-of-memory error (``kvt.models.placement.is_oom``)."""
OOM_ERROR = "out of memory"
"""Ledger error a batch process writes on the one node that ran out of memory."""
FOREIGN_GB = 2.0
"""GPU memory a GPU free in the schedule may hold before it counts as busy (another process uses it)."""
POLLING_KINDS = frozenset({"fit", "control"})
"""Step kinds whose bodies poll the ledger stop signal (others are paused with SIGTERM)."""
STATUS_EVERY_S = 30.0
RUNNER_STOP = "stop_runner"
EXIT_OK, EXIT_FAILED, EXIT_PLAN, EXIT_STOPPED, EXIT_WRITER = 0, 1, 2, 3, 4

Command = Callable[[StepKey], Sequence[str]]


def step_command(pipeline: Path, gpus: Gpus) -> Command:
    """``python -m kvt step <key> --pipeline <pipeline> --from-runner --gpus <the runner's GPUs>`` with this
    interpreter. A step process sees only its own devices (CUDA_VISIBLE_DEVICES), so it must plan with the runner's
    GPU description, not detect its own: ``gpus = "auto"`` would otherwise give it another DAG (shard counts, plot
    dependencies) than the runner's."""
    desc = [] if gpus.mem is None else ["--gpus", f"{gpus.count}x{gpus.mem / GB:.9f}"]
    return lambda key: [sys.executable, "-m", "kvt", "step", str(key), "--pipeline", str(pipeline), "--from-runner",
                        *desc]


def visible_devices(gpus: Sequence[int], parent: str | None) -> str:
    """The ``CUDA_VISIBLE_DEVICES`` of a step on the runner's planned devices ``gpus``. The runner plans on the devices
    IT sees (``Gpus.detect`` counts ``0..n-1`` after its own ``CUDA_VISIBLE_DEVICES``), so a planned index ``g`` is
    the ``g``-th entry of the runner's ``parent`` list (ids or UUIDs, verbatim), not physical GPU ``g``: two runners
    started on ``0,1`` and ``2,3`` must not both land on physical GPUs 0-1. Unset / empty ``parent`` (a runner that
    sees every device, or a CPU host planning a described pod), or a list too short for ``gpus`` (a ``--gpus``
    description larger than what is visible; such a step fails on its devices anyway): the indices as they are."""
    entries = [e.strip() for e in (parent or "").split(",") if e.strip()]
    if entries and all(0 <= g < len(entries) for g in gpus):
        return ",".join(entries[g] for g in gpus)
    if entries:
        log.warning("CUDA_VISIBLE_DEVICES=%s lists fewer devices than the planned GPUs %s: passing the indices as they "
                    "are", parent, list(gpus))
    return ",".join(str(g) for g in gpus)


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


# ------------------------------------------------------------------------------------------------- I/O thread
class IoWorker:
    """The runner's single durable-I/O thread: WRITER heartbeat, periodic and on-demand pushes, final push."""

    def __init__(self, rules: RunnerRules, pod: str, *, events: Callable[[str, Mapping[str, object]], None],
                 heartbeat_fn: Callable[[str], None], push_fn: Callable[..., object] | None = None,
                 clock: Callable[[], float] = time.time, poll_s: float = 1.0) -> None:
        self.rules, self.pod, self.events, self.clock, self.poll_s = rules, pod, events, clock, poll_s
        self.push_fn = sync.push_report if push_fn is None else push_fn
        self.heartbeat_fn = heartbeat_fn   # (pod) -> None: kvt.store.writer.heartbeat of this pipeline
        self.lost: Exception | None = None
        self._wake = threading.Event()
        self._halt = threading.Event()
        self._requested = False
        now = clock()
        self._last = {"heartbeat": now, "files": now, "other": now, "moments": now}
        self._thread = threading.Thread(target=self._loop, name="kvt-io", daemon=True)

    def _event(self, name: str, detail: Mapping[str, object]) -> None:
        """Report an I/O event; never raises (a full disk also fails the ledger write: the thread must survive it)."""
        try:
            self.events(name, detail)
        except Exception as e:  # noqa: BLE001 - reporting is best effort; stderr reaches the runner log
            print(f"kvt-io: could not record event {name} {dict(detail)}: {e!r}", file=sys.stderr, flush=True)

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
            self._event("writer_lost", {"error": str(e)})
            return False
        except OSError as e:
            self._event("writer_heartbeat_failed", {"error": repr(e)})
        self._last["heartbeat"] = self.clock()
        return True

    def _push(self, resume: Literal["all", "none", "moments", "other"]) -> None:
        if not self._heartbeat():
            return
        try:
            rep = self.push_fn(None, resume=resume)
        except Exception as e:  # noqa: BLE001 - a failed push is retried next round, never fatal
            self._event("push_failed", {"error": repr(e), "resume": resume})
            return
        copied = list(getattr(rep, "copied", []))
        refused = list(getattr(rep, "refused", []))
        if copied or refused:
            self._event("push", {"resume": resume, "copied": len(copied), "refused": [r for r, _ in refused][:20]})

    def due(self) -> Literal["all", "none", "moments", "other"] | None:
        """Which push is due now (None: nothing)."""
        p, now = self.rules, self.clock()
        files = self._requested or now - self._last["files"] >= p.push_every_s
        other = now - self._last["other"] >= p.push_resume_every_s
        moments = p.push_stats and now - self._last["moments"] >= p.push_moments_every_s   # off: hot-only moments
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
        elif now - self._last["heartbeat"] >= self.rules.heartbeat_s:
            self._heartbeat()

    def _loop(self) -> None:
        while not self._halt.is_set():
            try:
                self.step()
            except Exception as e:  # noqa: BLE001 - e.g. ENOSPC: the next round retries; a dead thread never would
                print(f"kvt-io: I/O round failed (retried next round): {e!r}", file=sys.stderr, flush=True)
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
BATCH_KINDS = frozenset({"eval", "native", "traces"})


def arm_signature(node: Node) -> tuple[object, ...] | None:
    """What a node's process loads (kind, pair, arm, model, backend, GPUs), for a local GPU eval / native / traces
    node; None for every other node (it never shares a process)."""
    if node.key.kind not in BATCH_KINDS or node.res.gpus == 0:
        return None
    a = node.spec.args
    return (node.key.kind, a.get("pair"), a.get("arm"), a.get("model"), a.get("backend"), node.res.gpus, node.res.tp)


@dataclass
class _Child:
    key: StepKey
    proc: subprocess.Popen[bytes] | None     # None: adopted from a previous runner (not our child)
    pid: int
    gpus: tuple[int, ...]
    log_path: Path | None
    beat: float
    batch: list[StepKey] = field(default_factory=list)   # further nodes this process runs (module doc: Batches)
    oom_kills: int | None = None                          # the cgroup's oom_kill count at launch



SKIPPABLE_KINDS = frozenset({"stats", "answers"})
"""Training inputs a runner may skip when every step that consumes them is done (their outputs are big and only
feed fits). Eval / native / score / plot steps are never skipped: a score step's ``done`` only checks the rows that
exist, so it can read done while its eval still owes rows."""
RESULT_KINDS = frozenset({"eval", "native", "score", "plot"})
"""Steps whose outputs are results: a not-done one always runs (the runner's tick never treats it as unneeded)."""


def unneeded_steps(dag: Dag, done: set[StepKey]) -> set[StepKey]:
    """Not-done :data:`SKIPPABLE_KINDS` steps that nothing still needs: a not-done step is needed when nothing depends
    on it (an output the pipeline wants) or a needed step depends on it (e.g. the stage-1 stats of a fitted map on a
    pod that restored only the map are not needed). Re-evaluated at every runner start, so a step whose output
    disappears makes its inputs needed again."""
    dependents: dict[StepKey, set[StepKey]] = {k: set() for k in dag.steps}
    for k, n in dag.steps.items():
        for d in n.deps:
            dependents.setdefault(d, set()).add(k)
    needed = {k for k in dag.steps if k not in done and not dependents[k]}
    changed = True
    while changed:
        changed = False
        for k in dag.steps:
            if k not in done and k not in needed and dependents[k] & needed:
                needed.add(k)
                changed = True
    return {k for k in dag.steps if k not in done and k not in needed and k.kind in SKIPPABLE_KINDS}


class Runner:
    """Ticks the DAG to completion (module doc). ``command`` builds a step's argv (tests pass fake steps); ``io`` =
    the I/O thread (None: no WRITER heartbeat / pushes)."""

    def __init__(self, dag: Dag, *, pipeline: PipelineConfig, rules: RunnerRules, ledger: Ledger,
                 scheduler: Scheduler, command: Command, ctx: PlanContext | None = None, io: IoWorker | None = None,
                 clock: Callable[[], float] = time.time, tick_s: float = TICK_S, cwd: Path | None = None,
                 gpu_probe: Callable[[int, str | None], dict[int, float]] | None = None) -> None:
        self.dag, self.pipeline, self.rules, self.ledger, self.sched = dag, pipeline, rules, ledger, scheduler
        self.ctx, self.command, self.io, self.clock, self.tick_s = ctx, command, io, clock, tick_s
        self.gpu_probe = gpu_probe   # GB in use per GPU (:func:`gpu_used_gb`); None: no busy-GPU check
        self.cwd = paths.repo_root() if cwd is None else cwd
        self.pod = paths.pod_id()
        self.children: dict[StepKey, _Child] = {}
        self.not_before: dict[StepKey, float] = {}
        self.wide: dict[StepKey, tuple[int, int]] = {}   # layouts widened after OOMs (``Ledger.layout``)
        self._status_at = -float("inf")
        self._events_lock = threading.Lock()

    # -- events / status ----------------------------------------------------------------------------------------------
    def event(self, key: StepKey | str | None, name: str, detail: Mapping[str, object] | None = None) -> None:
        line = self.ledger.event(key, name, detail)
        with self._events_lock, contextlib.suppress(OSError):
            path = paths.hot(paths.run_events_rel(self.pipeline.name, self.pod))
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
                                     status_snapshot(self.dag, self.ledger, self.pipeline, self.rules))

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
        widened = led.layouts()
        self.wide = {k: widened[str(k)] for k in self.dag.steps
                     if str(k) in widened and widened[str(k)][0] <= self.sched.gpus}
        rows = {r["step_key"]: r for r in led.rows()}
        done = {k for k, n in self.dag.steps.items() if self._done(n)}
        unneeded = unneeded_steps(self.dag, done)
        for k, n in self.dag.steps.items():
            r = rows.get(str(k), {})
            st = r.get("status", "pending")
            if st == "running" and self._adopt(n, r):
                continue
            if st == "running":
                self.event(k, "requeue", {"reason": "process gone", "pid": r.get("pid")})
            if k in done:
                if st != "done":
                    led.mark(k, "done", finished=self.clock())
                    self.event(k, "done", {"verified": True})
                continue
            if k in unneeded:   # an input of finished outputs only (e.g. the stats of a fitted map): not rebuilt
                led.mark(k, "done", finished=self.clock())
                self.event(k, "skipped", {"reason": "every step that needs it is done"})
                continue
            led.clear_stop(k)
            fresh = st in ("failed", "blocked", "paused")
            if fresh:   # a fresh set of retries starts from the planned layout at full memory
                led.clear_oom(k)
                self.wide.pop(k, None)
            led.mark(k, "pending", pid=None, pgid=None, gpus=None, **({"attempt": 0} if fresh else {}))
        led.set_meta(RUNNER_STOP, None)
        self.write_status(force=True)

    def _adopt(self, node: Node, row: Mapping[str, object]) -> bool:
        pid = row.get("pid")
        hb = row.get("heartbeat")
        if not isinstance(pid, int) or not pid_alive(pid):
            return False
        starts = [e for e in self.ledger.events(node.key) if e["event"] == "start"]
        owner_key = (starts[-1]["detail"].get("with") if starts else None) or str(node.key)   # type: ignore[union-attr]
        if f" step {owner_key} " not in cmdline_of(pid) + " ":   # not the process running this node (pid reused?):
            stale = not isinstance(hb, int | float) or self.clock() - hb > self.rules.stale_after_s   # fresh hb keeps it
            if stale:
                return False
        owner = next((c for c in self.children.values() if c.pid == pid), None)
        if owner is not None:                 # another node of an adopted process (module doc: Batches)
            owner.batch.append(node.key)
            self.event(node.key, "adopt", {"pid": pid, "with": str(owner.key)})
            return True
        gpus = tuple(row.get("gpus") or ())  # type: ignore[arg-type]
        self.sched.adopt(node.key, gpus, self._res(node.key))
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
        needed = self._needed(done)
        ready = [k for k in self.dag.ready(done) if k in needed
                 and st[k] in ("pending", "ready") and k not in self.children and self.not_before.get(k, 0) <= now]
        if not self.stopping():
            ordered = self.dag.order(ready)
            if self.gpu_probe is not None and len(self.sched.busy()) < self.sched.gpus \
                    and any(self._res(k).gpus for k in ordered):
                self._foreign_busy()
            placed = self.sched.pick([(k, self._res(k)) for k in ordered])
            batches = self._batches(placed, [k for k in ordered if k not in {a.key for a in placed}])
            for a in placed:
                self._launch(self.dag.steps[a.key], a.gpus, batches[a.key])
        self.write_status()
        if self.children:
            return True
        if self.stopping():
            return False
        waiting = [k for k in self.dag.ready(done)
                   if k in needed and st[k] in ("pending", "ready") and k not in self.children]
        return bool(waiting)

    def _needed(self, done: frozenset[StepKey]) -> set[StepKey]:
        """Steps still worth running: not done, and a result (:data:`RESULT_KINDS`: never skipped, like
        :func:`unneeded_steps`), a sink (nothing depends on it) or a dependency of a needed step. An INPUT step whose
        every consumer is done is skipped: on a fresh pod the restore brings a finished map but not the stats it was
        fitted from (55 GB of moments; recomputing them cost ~30 GPU-min and 110 GB of disk). A not-done eval is run
        even when its plot reads done (2026-10-24: a re-keyed LoCoMo eval under an already drawn plot left the
        runner idle with the eval pending)."""
        users: dict[StepKey, list[StepKey]] = defaultdict(list)
        for k, n in self.dag.steps.items():
            for d in n.deps:
                users[d].append(k)
        memo: dict[StepKey, bool] = {}

        def need(k: StepKey) -> bool:
            if k not in memo:
                memo[k] = False                     # a cycle (none in a DAG) would read as not needed
                memo[k] = k not in done and (k.kind in RESULT_KINDS or not users[k] or any(need(u) for u in users[k]))
            return memo[k]

        return {k for k in self.dag.steps if need(k)}

    def _batches(self, placed: Sequence[Assignment], left: Sequence[StepKey]) -> dict[StepKey, list[StepKey]]:
        """Ready nodes no GPU takes now (``left``, priority order), each given to the least loaded process launched
        now on the same arm (module doc: Batches)."""
        out: dict[StepKey, list[StepKey]] = {a.key: [] for a in placed}
        owners: dict[object, list[StepKey]] = defaultdict(list)
        for a in placed:
            sig = arm_signature(self.dag.steps[a.key])
            if sig is not None:
                owners[sig].append(a.key)
        for k in left:
            same = owners.get(arm_signature(self.dag.steps[k]))
            if same:
                out[min(same, key=lambda o: len(out[o]))].append(k)
        return out

    def _launch(self, node: Node, gpus: tuple[int, ...], batch: Sequence[StepKey] = ()) -> None:
        k = node.key
        row = self.ledger.row(k) or {}
        attempt = int(row.get("attempt") or 0) + 1   # type: ignore[call-overload]
        rel = paths.run_log_rel(self.pipeline.name, node.step_id, self.pod, attempt)
        log_path = paths.hot(rel)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = visible_devices(gpus, os.environ.get("CUDA_VISIBLE_DEVICES"))
        res = self._res(k)
        ranks = max(1, res.tp)
        env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = str(max(1, res.cpu_threads // ranks))
        env[MEM_SCALE_ENV] = str(0.5 ** self.ledger.ooms(k))
        argv = list(self.command(k))
        if ranks > 1:   # a tensor-parallel step: one rank process per GPU under torchrun (module doc: Launch)
            from kvt.models.placement import SOURCE_TP_ENV
            from kvt.pipeline.tensor_parallel import torchrun_argv

            argv = torchrun_argv(argv, ranks)
            env[SOURCE_TP_ENV] = "1" if res.source_tp else "0"   # the plan's source sharding, not re-derived
        logf: IO[bytes] = open(log_path, "ab")  # noqa: SIM115 - handed to the child, closed below
        try:
            proc = subprocess.Popen(argv, stdout=logf, stderr=subprocess.STDOUT, env=env,
                                    cwd=self.cwd, start_new_session=True)
        except OSError as e:
            logf.close()
            self.sched.release(k)
            self.ledger.mark(k, "pending", attempt=attempt, error=f"launch failed: {e!r}")
            self._failure(node, attempt, None, f"launch failed: {e!r}", oom=False)
            return
        logf.close()
        now = self.clock()
        for i, b in enumerate((k, *batch)):
            n = attempt if i == 0 else int((self.ledger.row(b) or {}).get("attempt") or 0) + 1   # type: ignore[call-overload]
            self.ledger.mark(b, "running", attempt=n, pid=proc.pid, pgid=proc.pid, gpus=list(gpus), started=now,
                             heartbeat=now, finished=None, rc=None, error=None, log=rel)
            self.event(b, "start", {"attempt": n, "pid": proc.pid, "gpus": list(gpus), "log": rel,
                                    **({"with": str(k)} if i else {})})
        self.children[k] = _Child(k, proc, proc.pid, gpus, log_path, now, list(batch), oom_kills())

    def _poll(self, child: _Child, now: float) -> None:
        if child.proc is not None:
            rc = child.proc.poll()
            alive = rc is None
        else:
            rc, alive = None, pid_alive(child.pid)
        if alive:
            if now - child.beat >= self.rules.heartbeat_s:
                for k in (child.key, *child.batch):
                    self.ledger.heartbeat(k, now)
                child.beat = now
            return
        del self.children[child.key]
        self.sched.release(child.key)
        for k in (child.key, *child.batch):
            self._exited(self.dag.steps[k], rc, child)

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
        if (rc in (0, None) or row.get("status") == "done") and self._done(node):   # done: the process marked it
            led.clear_stop(k)
            led.clear_oom(k)
            self.wide.pop(k, None)
            led.mark(k, "done", finished=now, rc=rc, error=None, pid=None)
            self.event(k, "done", {"attempt": attempt, "rc": rc})
            if self.io is not None:
                self.io.request_push()
            return
        why = "exited 0 but its outputs are incomplete (done() is false)" if rc == 0 else \
            "adopted process ended without finished outputs" if rc is None else f"exit code {rc}"
        oom = row.get("error") == OOM_ERROR or (not child.batch and rc == OOM_EXIT)   # the row: any rank of a TP step
        kills = oom_kills()
        if rc not in (0, None) and not oom and None not in (kills, child.oom_kills) and kills > child.oom_kills:  # type: ignore[operator]
            why = (f"host out of memory ({why}; the cgroup OOM-killed a process: host RAM, not GPU memory, ran "
                   f"out; lower the step's host memory use or run it alone)")
            led.mark(k, "failed", finished=now, rc=rc, error=why, pid=None)
            self.event(k, "fail", {"attempt": attempt, "rc": rc, "error": why})
            self._block(k)
            return
        self._failure(node, attempt, rc, why, oom=oom)

    def _failure(self, node: Node, attempt: int, rc: int | None, why: str, *, oom: bool) -> None:
        k, led, now = node.key, self.ledger, self.clock()
        if oom and self._oom_retry(node, attempt, rc, why):
            return
        if oom:
            why = f"out of memory at every layout and memory scale tried ({why}): needs a bigger pod"
        elif attempt <= self.pipeline.retries:
            wait = self.pipeline.retry_backoff_s[attempt - 1]
            self.not_before[k] = now + wait
            led.mark(k, "pending", finished=now, rc=rc, error=why, pid=None)
            self.event(k, "retry", {"attempt": attempt, "rc": rc, "error": why, "backoff_s": wait})
            return
        led.mark(k, "failed", finished=now, rc=rc, error=why, pid=None)
        self.event(k, "fail", {"attempt": attempt, "rc": rc, "error": why})
        self._block(k)

    def _block(self, k: StepKey) -> None:
        for d in sorted(self.dag.descendants(k), key=str):
            self.ledger.mark(d, "blocked", error=f"blocked by failed {k}")

    def _oom_retry(self, node: Node, attempt: int, rc: int | None, why: str) -> bool:
        """Requeue ``node`` at once after a GPU OOM, at half the memory scale, the second time on a wider layout;
        False when neither is left (module doc: Exit handling)."""
        k, led = node.key, self.ledger
        self.not_before.pop(k, None)
        n = led.add_oom(k)
        res = self._res(k)
        if n >= 2:
            wide = wider(res, self.sched.gpus, tp_ok=lambda d: self._splits(node, d))
            if wide is not None:
                led.set_layout(k, wide.gpus, wide.tp)
                self.wide[k] = (wide.gpus, wide.tp)
                led.set_meta(f"oom:{k}", None)
                self.event(k, "oom_widen", {"attempt": attempt, "gpus": wide.gpus, "tp": wide.tp})
                n = 0
            elif n > 2:
                return False
        led.mark(k, "pending", finished=self.clock(), rc=rc, error=f"out of memory ({why})", pid=None)
        self.event(k, "retry", {"attempt": attempt, "rc": rc, "error": f"out of memory ({why})",
                                "mem_scale": 0.5 ** n, "backoff_s": 0})
        return True

    def _splits(self, node: Node, n: int) -> bool:
        """Whether ``node``'s receiver may run tensor parallel over ``n`` GPUs (its plan allows it and the heads
        split)."""
        a = node.spec.args
        if self.ctx is None or node.key.kind == "control" or str(a.get("arm", "")).startswith("control") \
                or node_speed(self.ctx, node, self.pipeline).tensor_parallel == "off":
            return False
        pair = self.ctx.pairs.get(str(a.get("pair")))
        name = a.get("model") or (pair.receiver if pair is not None else None)
        if name not in self.ctx.models:
            return False
        from kvt.models.placement import tp_dims
        from kvt.models.registry import hf_config

        spec = self.ctx.models[str(name)]
        try:
            mode = tp_dims(hf_config(spec), spec.weights).mode(n)
        except (OSError, ValueError):
            return False
        return mode is not None and not (node.key.kind == "fit" and mode == "experts")

    def _res(self, k: StepKey) -> Resources:
        """``k``'s resources: as planned, or as widened after OOMs (``Ledger.layout``)."""
        res = self.dag.steps[k].res
        wide = self.wide.get(k)
        return res if wide is None else _with_layout(res, *wide)

    def _foreign_busy(self) -> None:
        """Mark GPUs that hold more than :data:`FOREIGN_GB` without a step of ours as busy in the scheduler."""
        assert self.gpu_probe is not None
        used = self.gpu_probe(self.sched.gpus, os.environ.get("CUDA_VISIBLE_DEVICES"))
        mine = {g for c in self.children.values() for g in c.gpus}
        busy = {g for g, gb in used.items() if gb > FOREIGN_GB and g not in mine}
        if busy != self.sched.foreign:
            self.event(None, "gpus_busy", {"gpus": sorted(busy), "used_gb": {str(g): round(used[g], 1) for g in busy}})
        self.sched.foreign = busy

    # -- loop ---------------------------------------------------------------------------------------------------------
    def _wait(self) -> None:
        """Sleep until the next tick, or until one of our children exits (its dependents launch at once)."""
        end = time.monotonic() + self.tick_s
        while (left := end - time.monotonic()) > 0:
            if any(c.proc is not None and c.proc.poll() is not None for c in self.children.values()):
                return
            time.sleep(min(EXIT_POLL_S, left))

    def exit_code(self) -> int:
        st = self.statuses()
        if self.io is not None and self.io.lost is not None:
            return EXIT_WRITER
        if any(s == "failed" for s in st.values()):
            return EXIT_FAILED
        done = frozenset(k for k, s in st.items() if s == "done")
        if not self._needed(done):              # every step done, or only steps nothing needs (_needed)
            return EXIT_OK
        return EXIT_STOPPED

    def loop(self, *, final_push: bool = True) -> int:
        try:
            while self.tick():
                self._wait()
        finally:
            self.write_status(force=True)
            if self.io is not None:
                self.io.close(final_push=final_push)
            self.ledger.set_meta(RUNNER_STOP, None)
        rc = self.exit_code()
        self.event(None, "runner_exit", {"rc": rc})
        return rc


def wider(res: Resources, pod: int, tp_ok: Callable[[int], bool] = lambda n: False) -> Resources | None:
    """The next layout after repeated OOMs, within ``pod``: twice the tensor-parallel degree when the step is tensor
    parallel or one GPU whose receiver splits (``tp_ok``), else a layer split over twice the GPUs."""
    gpus = min(pod, 2 * max(1, res.gpus))
    pow2 = 1 << (gpus.bit_length() - 1)
    if res.tp > 1 or (res.gpus == 1 and pow2 > 1 and tp_ok(pow2)):
        return _with_layout(res, pow2, pow2) if pow2 > res.gpus and tp_ok(pow2) else None
    return _with_layout(res, gpus, 1) if gpus > res.gpus else None


def _with_layout(res: Resources, gpus: int, tp: int) -> Resources:
    return Resources(gpus=gpus, cpu_threads=8 * gpus, host_ram_gb=float(32 * gpus), tokens=res.tokens, tp=tp,
                     source_tp=res.source_tp and tp > 1)


def gpu_used_gb(count: int, parent: str | None) -> dict[int, float]:
    """GB in use on each of the runner's ``count`` GPUs (``nvidia-smi``, no CUDA context); {} when unreadable."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    used: dict[str, float] = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            with contextlib.suppress(ValueError):
                used[parts[0]] = used[parts[1]] = float(parts[2]) / 1024
    entries = visible_devices(range(count), parent).split(",")
    return {g: used[e] for g, e in enumerate(entries) if e in used}


# ------------------------------------------------------------------------------------------------- status
def status_snapshot(dag: Dag, ledger: Ledger, pipeline: PipelineConfig, rules: RunnerRules) -> dict[str, object]:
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
            "pod": ledger.meta("pod"), "gpus": {"total": dag.devices, "busy": sorted(set(busy))},
            "counts": counts, "stale_after_s": rules.stale_after_s, "steps": steps}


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
    for k, v in (("pipeline", ctx.pipeline.name), ("runner_pid", str(os.getpid())), ("pod", pod),
                 ("plan_sha", dag.sha())):
        ledger.set_meta(k, v)


def restore_pipeline(dag: Dag) -> sync.SyncReport:
    """What a fresh pod restores (serially, durable -> hot): first the whole ``data/`` tree (building a step body
    reads the data pins that name its inputs), then ``runs/<p>/`` and every node's inputs and outputs, then the resume
    state of the nodes that are not done on the restored tree."""
    reps = [sync.restore_report(["data"])]
    rels = [paths.run_rel(dag.pipeline), *(r for n in dag.steps.values() for r in (*n.inputs(), *n.outputs()))]
    reps.append(sync.restore_report(list(dict.fromkeys(rels)), probe_first=False))
    resume = [r for n in dag.steps.values() if not n.done() for r in n.resume_rels()]
    if resume:
        reps.append(sync.restore_report(list(dict.fromkeys(resume)), probe_first=False))
    return sync.SyncReport(copied=[c for r in reps for c in r.copied], skipped=sum(r.skipped for r in reps),
                           refused=[x for r in reps for x in r.refused])


def frozen_plan(pipeline: str) -> dict[str, object] | None:
    """The frozen ``runs/<p>/plan.json`` on hot (restored with ``runs/<p>/``), None before the first run (or with no
    hot root: ``--plan`` on a laptop)."""
    try:
        path = paths.hot(paths.run_plan_rel(pipeline))
    except paths.RootNotSet:
        return None
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


@dataclass
class Planned:
    """The DAG ``kvt step`` runs nodes of: rebuilt with :func:`kvt.pipeline.dag.nodes` (``kvt run`` checked the
    configs), with the frozen plan's digests."""

    dag: Dag
    ctx: PlanContext
    frozen: Mapping[str, str]

    def node(self, key: str) -> Node:
        """The node ``key``; refused when it is not in the plan, or when its digest differs from the frozen plan
        (configs edited since ``kvt run``)."""
        k = StepKey.parse(key)
        if k not in self.dag.steps:
            raise LookupError(f"{key} is not a step of {self.ctx.path}")
        if self.frozen and self.frozen.get(key) != self.dag.steps[k].digest:
            raise LookupError(f"{key} differs from the frozen plan of {self.ctx.pipeline.name}; run kvt run --replan")
        return self.dag.steps[k]


def planned(pipeline: Path, gpus: Gpus | None = None) -> Planned:
    """For ``kvt step <key> --pipeline P [--gpus NxGB]``: the pipeline's DAG (on the runner's GPUs when given) and
    frozen plan."""
    ctx = load_context(Path(pipeline), gpus=gpus)
    frozen = frozen_plan(ctx.pipeline.name)
    return Planned(nodes(ctx, frozen), ctx, {s["key"]: s["digest"] for s in frozen["steps"]} if frozen else {})  # type: ignore[index]


def step_context(node: Node, ctx: PlanContext, ledger: Ledger, log_fn: Callable[[str], None] = print) -> StepContext:
    """The ``StepContext`` a step body runs with: devices 0..gpus-1 (after CUDA_VISIBLE_DEVICES; widened after OOMs,
    ``Ledger.layout``), the pipeline + pair speed knobs, the roots and the attempt number."""
    row = ledger.row(node.key) or {}
    wide = ledger.layout(node.key)
    gpus = node.res.gpus if wide is None else wide[0]
    return StepContext(gpus=tuple(range(gpus)), speed=node_speed(ctx, node, ctx.pipeline), hot=paths.hot_root(),
                       durable=paths.durable_root(), attempt=int(row.get("attempt") or 1),  # type: ignore[call-overload]
                       log=log_fn)


def run(pipeline: Path, *, plan_only: bool, takeover: bool, replan: bool = False, kinds: Iterable[str] = (),
        restore: bool = True, gpus: str | None = None) -> int:
    """``kvt run``: plan, then (unless ``plan_only``) claim, restore, check the frozen plan and run (module doc).
    ``kinds`` restricts the run to those step kinds and their dependencies (``scripts/pod_setup.sh``: scorer envs);
    a restricted run neither checks nor writes the frozen plan, except with ``replan``: then it writes the FULL plan
    (``kvt step`` checks every node it runs against it). ``gpus`` (``"<n>x<GB>"``, ``plan_only`` only) plans
    for other GPUs than this host's."""
    from kvt.models.placement import Gpus
    from kvt.store import writer

    if gpus is not None and not plan_only:
        print("kvt run: --gpus describes another pod; it needs --plan", file=sys.stderr)
        return EXIT_PLAN
    ctx = load_context(Path(pipeline), gpus=None if gpus is None else Gpus.parse(gpus))
    full = plan(ctx)
    kinds = tuple(kinds)
    dag = restrict(full, kinds) if kinds else full
    freeze = replan or not kinds        # check / write the frozen plan (always the full one)
    print("\n".join(plan_lines(dag)))
    if dag.errors():
        print(f"kvt run: {len(dag.errors())} plan error(s); nothing ran", file=sys.stderr)
        return EXIT_PLAN
    frozen = frozen_plan(ctx.pipeline.name) if freeze else None
    if frozen is not None:
        print("\n".join(plan_diff(frozen, full) or ["plan unchanged since the frozen plan.json"]))
    if plan_only:
        return EXIT_OK
    missing = missing_bodies({k.kind for k in dag.steps})
    if missing:
        print(f"kvt run: no step bodies for kinds {missing} (kvt/pipeline/steps.py)", file=sys.stderr)
        return EXIT_PLAN
    pod = paths.pod_id()
    sync.probe()
    writer.claim(ctx.pipeline.name, pod, takeover=takeover, outputs=dag.output_keys())
    ledger = Ledger()
    _take_ledger(ledger, ctx, pod, dag)
    if restore:
        rep = restore_pipeline(dag)
        print(f"restore: {len(rep.copied)} copied, {rep.skipped} up to date, {len(rep.refused)} skipped")
    if freeze:
        frozen = frozen_plan(ctx.pipeline.name)
        diff = plan_diff(frozen, full) if frozen is not None else []
        if diff and not replan:
            print("kvt run: the plan differs from the frozen plan.json (above); rerun with --replan to accept it:\n"
                  + "\n".join(diff), file=sys.stderr)
            return EXIT_PLAN
        from kvt.store import atomic

        atomic.write_json_atomic(paths.hot(paths.run_plan_rel(ctx.pipeline.name)), full.to_json())
    runner: Runner | None = None

    def on_term(signum: int, frame: object) -> None:
        ledger.set_meta(RUNNER_STOP, "pause")

    signal.signal(signal.SIGTERM, on_term)
    rules = ctx.rules.runner
    io = IoWorker(rules, pod, events=lambda e, d: runner.event(None, e, d) if runner else None,
                  heartbeat_fn=lambda p: writer.heartbeat(ctx.pipeline.name, p))
    runner = Runner(dag, pipeline=ctx.pipeline, rules=rules, ledger=ledger, scheduler=Scheduler(ctx.devices().count),
                    command=step_command(Path(pipeline).resolve(), ctx.devices()), ctx=ctx, io=io,
                    gpu_probe=gpu_used_gb if ctx.devices().mem is not None else None)
    runner.start()
    io.start()
    try:
        return runner.loop()
    finally:
        with contextlib.suppress(OSError):
            writer.release(ctx.pipeline.name, pod)


def status(pipeline: Path, *, as_json: bool) -> int:
    """``kvt status [--json]``: the DAG's state from this pod's ledger."""
    ctx = load_context(Path(pipeline))
    snap = status_snapshot(nodes(ctx, frozen_plan(ctx.pipeline.name)), Ledger(), ctx.pipeline, ctx.rules.runner)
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
