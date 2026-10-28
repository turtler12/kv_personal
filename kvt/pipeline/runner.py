"""``kvt run | up | stop``: the one pipeline runner (one per pod, held by a ``flock`` lock).

``kvt run P [P2 ...]`` plans and checks the DAGs (``--plan`` stops there), claims ``<durable>/WRITERS/<p>.json``,
restores inputs, writes ``runs/<p>/plan.json`` and snapshots configs to ``<hot>/_hot/configs/<sha>/`` (steps read only
the snapshot), then ticks: ready steps get GPUs from the Scheduler and run as ``python -m kvt step <key>`` (``torchrun``
when TP > 1); ready same-arm eval / native / traces nodes join a launched process. A GPU OOM retries at half memory
scale, then wider; deterministic errors fail at once and block descendants (not plots). SIGTERM / ``kvt stop`` pauses
steps (SIGKILL after :data:`KILL_AFTER_S`). Export steps and the eval steps decoding their files need the vLLM
servers they name down / up: the runner stops and starts those servers itself (``scripts/vllm_serve.sh``) between
them. ``kvt status`` reads ``runs/<p>/status.json``."""

from __future__ import annotations

import contextlib
import dataclasses
import fnmatch
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Literal

from kvt import paths
from kvt.config.schema import PipelineConfig, RunnerRules, SpeedConfig, VllmServer
from kvt.models.placement import GB, Gpus, oom_kills
from kvt.pipeline.base import Resources, StepContext, StepKey
from kvt.pipeline.dag import Dag, Node, PlanContext, configs_root, load_context, nodes, plan, plan_diff, plan_lines
from kvt.pipeline.lease import Lease
from kvt.pipeline.lease import remove as lease_remove
from kvt.pipeline.ledger import Ledger
from kvt.pipeline.scheduler import Assignment, Scheduler
from kvt.pipeline.status import Monitor, log_tail, pid_alive, smi
from kvt.store import sync

log = logging.getLogger(__name__)

TICK_S = 5.0
EXIT_POLL_S = 0.1
"""How often the runner checks its children for an exit between ticks."""
OOM_EXIT = 75
"""Exit code ``kvt step`` returns on a CUDA out-of-memory error (``kvt.models.placement.is_oom``)."""
OOM_ERROR = "out of memory"
"""Ledger error a batch process writes on the one node that ran out of memory."""
LOG_TAIL_BYTES = 16384
FOREIGN_GB = 2.0
"""GPU memory a GPU free in the schedule may hold before it counts as busy (another process uses it)."""
POLLING_KINDS = frozenset({"fit", "control"})
"""Step kinds whose bodies poll the ledger stop signal (others are paused with SIGTERM)."""
RUNNER_STOP = "stop_runner"
TERM_AFTER_S = 20.0
"""After a runner stop, seconds before the training steps (asked to checkpoint and pause) also get SIGTERM."""
KILL_AFTER_S = 35.0
"""After a runner stop, seconds before every remaining step's process tree gets SIGKILL."""
UP_WAIT_S = 900.0
"""``kvt up``: seconds it waits for the detached runner to plan and claim before returning anyway."""
DETERMINISTIC = frozenset({"ValueError", "KeyError", "TypeError", "AssertionError", "NotImplementedError",
                           "ConfigError", "FileNotFoundError", "LookupError", "IndexError", "AttributeError",
                           "NameError", "ImportError", "ModuleNotFoundError", "ZeroDivisionError", "WriterHeld",
                           "SlowPathError", "ServerStateError", "InjectionMissing"})
"""Exception types that fail a step at once (no retry)."""
TRANSIENT_PATTERNS = ("NCCL", "CUDA error", "cudaError", "CUBLAS_STATUS", "CUDNN_STATUS", "DurableUnavailable",
                      "ClaimTimeout", "TimeoutError", "ConnectionError", "BrokenPipeError", "Input/output error",
                      "Stale file handle", "Errno 5]", "Errno 116]", "Too many open files")
"""Error-line fragments that are retried (with backoff)."""
_EXC_LINE = re.compile(r"^(?:\[rank\d+\]:\s*)?((?:[A-Za-z_]\w*\.)*([A-Za-z_]\w*(?:Error|Exception|Exit|Held|Timeout)))"
                       r"(?::\s.*)?$")
EXIT_OK, EXIT_FAILED, EXIT_PLAN, EXIT_STOPPED, EXIT_WRITER = 0, 1, 2, 3, 4

Command = Callable[[StepKey], Sequence[str]]


def step_command(pipeline: Path, gpus: Gpus) -> Command:
    """``kvt step <key> --from-runner`` argv; passes the runner's GPU description so the step plans the same DAG
    (a step sees only its own devices)."""
    desc = [] if gpus.mem is None else ["--gpus", f"{gpus.count}x{gpus.mem / GB:.9f}"]
    return lambda key: [sys.executable, "-m", "kvt", "step", str(key), "--pipeline", str(pipeline), "--from-runner",
                        *desc]


def visible_devices(gpus: Sequence[int], parent: str | None) -> str:
    """``CUDA_VISIBLE_DEVICES`` for planned indices ``gpus``: entries of the runner's own ``parent`` list (not
    physical ids); the indices as-is when ``parent`` is unset or too short."""
    entries = [e.strip() for e in (parent or "").split(",") if e.strip()]
    if entries and all(0 <= g < len(entries) for g in gpus):
        return ",".join(entries[g] for g in gpus)
    if entries:
        log.warning("CUDA_VISIBLE_DEVICES=%s lists fewer devices than the planned GPUs %s: passing the indices as they "
                    "are", parent, list(gpus))
    return ",".join(str(g) for g in gpus)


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


# -- I/O thread
class IoWorker:
    """The runner's single durable-I/O thread: WRITER heartbeat and periodic / requested pushes."""

    def __init__(self, rules: RunnerRules, pod: str, *, events: Callable[[str, Mapping[str, object]], None],
                 heartbeat_fn: Callable[[str], None], push_fn: Callable[..., object] | None = None,
                 clock: Callable[[], float] = time.time, poll_s: float = 1.0) -> None:
        self.rules, self.pod, self.events, self.clock, self.poll_s = rules, pod, events, clock, poll_s
        self.push_fn = sync.push_report if push_fn is None else push_fn
        self.heartbeat_fn = heartbeat_fn
        self.lost: Exception | None = None
        self._wake = threading.Event()
        self._halt = threading.Event()
        self._requested: bool | None = None   # None: no request; else whether it includes resume slots
        self._refused: set[str] = set()
        now = clock()
        self._last = {"heartbeat": now, "files": now}
        self._thread = threading.Thread(target=self._loop, name="kvt-io", daemon=True)

    def _event(self, name: str, detail: Mapping[str, object]) -> None:
        """Report an I/O event; never raises (the thread must survive a full disk)."""
        try:
            self.events(name, detail)
        except Exception as e:  # noqa: BLE001 - reporting is best effort; stderr reaches the runner log
            print(f"kvt-io: could not record event {name} {dict(detail)}: {e!r}", file=sys.stderr, flush=True)

    def start(self) -> None:
        self._thread.start()

    def request_push(self, *, resume: bool = False) -> None:
        self._requested = bool(self._requested) or resume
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

    def _push(self, resume: bool) -> None:
        if not self._heartbeat():
            return
        try:
            rep = self.push_fn(None, resume=resume)
        except Exception as e:  # noqa: BLE001 - a failed push is retried next round, never fatal
            self._event("push_failed", {"error": repr(e), "resume": resume})
            return
        copied = list(getattr(rep, "copied", []))
        new = sorted({r for r, _ in getattr(rep, "refused", [])} - self._refused)
        self._refused.update(new)
        if copied or new:
            self._event("push", {"resume": resume, "copied": len(copied), "refused": len(new), "first": new[:5]})

    def due(self) -> bool | None:
        """None: no push due; else whether the due push includes resume slots."""
        if self._requested is not None:
            return self._requested
        return False if self.clock() - self._last["files"] >= self.rules.push_every_s else None

    def step(self) -> None:
        """One iteration of the thread body."""
        if self.lost is not None:
            return
        resume = self.due()
        now = self.clock()
        if resume is not None:
            self._requested = None
            self._push(resume)
            self._last["files"] = now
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
            self._push(True)


# -- runner
BATCH_KINDS = frozenset({"eval", "native", "traces", "export"})


def arm_signature(node: Node) -> tuple[object, ...] | None:
    """What a local GPU or OpenRouter eval / native / traces node's process loads; None for nodes that never share
    a process."""
    api = any(t.startswith("openrouter:") for t in node.res.tokens)
    if node.key.kind not in BATCH_KINDS or not (node.res.gpus or api):
        return None
    a = node.spec.args
    return (node.key.kind, a.get("pair"), a.get("arm"), a.get("model"), a.get("backend"), node.res.gpus, node.res.tp)


@dataclass(frozen=True)
class Member:
    """One pipeline of a runner: its config, plan context, (restricted) DAG and step command."""

    pipeline: PipelineConfig
    ctx: PlanContext | None
    dag: Dag
    command: Command


@dataclass
class _Switch:
    """A vLLM server start / stop the runner launched (``scripts/vllm_serve.sh``)."""

    name: str
    verb: Literal["start", "stop"]
    proc: subprocess.Popen[bytes]
    started: float
    log_path: Path | None


@dataclass
class _Child:
    key: StepKey
    proc: subprocess.Popen[bytes] | None     # None: adopted from a previous runner
    pid: int
    gpus: tuple[int, ...]
    log_path: Path | None
    beat: float
    batch: list[StepKey] = field(default_factory=list)   # further nodes this process runs
    oom_kills: int | None = None                          # the cgroup's oom_kill count at launch



SKIPPABLE_KINDS = frozenset({"stats", "answers", "capture"})
"""Training inputs a runner may skip when every step that consumes them is done (their outputs are big and only
feed fits). Eval / native / score / plot steps are never skipped."""
RESULT_KINDS = frozenset({"eval", "native", "score", "plot"})
"""Steps whose outputs are results: a not-done one always runs (the runner's tick never treats it as unneeded)."""


def unneeded_steps(dag: Dag, done: set[StepKey], restorable: Collection[StepKey] = ()) -> set[StepKey]:
    """Not-done :data:`SKIPPABLE_KINDS` steps that neither are sinks nor feed a needed step (re-evaluated each
    runner start); a fit in ``restorable`` (or a capture feeding only such fits) does not need its stats."""
    dependents: dict[StepKey, set[StepKey]] = {k: set() for k in dag.steps}
    for k, n in dag.steps.items():
        for d in n.deps:
            dependents.setdefault(d, set()).add(k)
    restores = set(restorable) | {k for k in dag.steps if k.kind == "capture" and dependents[k]
                                  and dependents[k] <= set(restorable)}
    needed = {k for k in dag.steps if k not in done and not dependents[k]}
    changed = True
    while changed:
        changed = False
        for k in dag.steps:
            if k not in done and k not in needed and any(
                    u in needed and not (k.kind == "stats" and u in restores) for u in dependents[k]):
                needed.add(k)
                changed = True
    return {k for k in dag.steps if k not in done and k not in needed and k.kind in SKIPPABLE_KINDS}


def stage1_restorable(node: Node) -> bool:
    """Whether fit ``node`` has a stage-1 base on hot (map file + record with a digest), so needs no stats."""
    try:
        rels = getattr(node.body(), "stage1_base_rels", None)
        if node.key.kind != "fit" or rels is None:
            return False
        base, rec = (paths.hot(r) for r in rels())
        return base.is_file() and bool(json.loads(rec.read_text()).get("digest"))
    except Exception:  # noqa: BLE001 - absent, unreadable or unplannable: the stats run
        return False


class Runner:
    """Ticks the DAG to completion; ``command`` builds a step's argv, ``io`` is the I/O thread (None: no pushes)."""

    def __init__(self, dag: Dag, *, pipeline: PipelineConfig, rules: RunnerRules, ledger: Ledger,
                 scheduler: Scheduler, command: Command, ctx: PlanContext | None = None, io: IoWorker | None = None,
                 clock: Callable[[], float] = time.time, tick_s: float = TICK_S, cwd: Path | None = None,
                 env: Mapping[str, str] | None = None, members: Sequence[Member] = (),
                 gpu_probe: Callable[[int, str | None], dict[int, float]] | None = None,
                 served_probe: Callable[[], dict[int, float]] | None = None, lease: Lease | None = None,
                 server_probe: Callable[[str], bool] | None = None,
                 server_ctl: Callable[[str, str], tuple[subprocess.Popen[bytes], Path | None]] | None = None,
                 servers: Mapping[str, VllmServer] | None = None) -> None:
        self.dag, self.rules, self.ledger, self.sched = dag, rules, ledger, scheduler
        self.io, self.clock, self.tick_s = io, clock, tick_s
        self.members = list(members) or [Member(pipeline, ctx, dag, command)]
        self.owner: dict[StepKey, Member] = {}   # a step shared by several pipelines runs as the first one's
        for m in self.members:
            for k in m.dag.steps:
                self.owner.setdefault(k, m)
        self.gpu_probe = gpu_probe   # None: no busy-GPU check
        self.served_probe = served_probe   # GB per GPU a live vLLM server holds (None: none)
        self.server_probe = server_probe   # whether vLLM server <name> runs here (None: no server is switched)
        self.server_ctl = server_ctl or self._server_cmd   # launches scripts/vllm_serve.sh <verb> <name>
        self.servers = dict(servers or {})
        for m in self.members:
            self.servers.update(getattr(m.ctx, "servers", None) or {})
        self.managed = self._managed()      # servers the runner starts / stops (named by export steps)
        if self.managed - set(self.servers):
            from kvt.config.load import load_vllm_servers

            self.servers = {**load_vllm_servers(), **self.servers}
        self.switching: dict[str, _Switch] = {}
        self.server_failed: dict[str, str] = {}
        self.server_waits: dict[StepKey, str] = {}   # ready steps held for a server state, and why
        self.cwd = paths.repo_root() if cwd is None else cwd
        self.env = dict(env or {})
        self.pod = paths.pod_id()
        self.children: dict[StepKey, _Child] = {}
        self.not_before: dict[StepKey, float] = {}
        self.monitor = Monitor()
        self.wide: dict[StepKey, tuple[int, int]] = {}   # runtime layouts (picked at launch, or widened after OOMs)
        self._events_lock = threading.Lock()
        self.last_error: dict[StepKey, str] = {}
        self.term_requested = False
        self._term_at: float | None = None
        self.lease = lease
        self._alerted: dict[str, set[str]] = {}

    # -- events / status
    def event(self, key: StepKey | str | None, name: str, detail: Mapping[str, object] | None = None,
              members: Sequence[Member] | None = None) -> None:
        line = self.ledger.event(key, name, detail)
        own = self.owner.get(key) if isinstance(key, StepKey) else None
        for m in members if members is not None else [own] if own is not None else self.members:
            with self._events_lock, contextlib.suppress(OSError):
                path = paths.hot(paths.run_events_rel(m.pipeline.name, self.pod))
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(line, sort_keys=True) + "\n")

    def write_status(self, force: bool = False, final: bool = False) -> None:
        """status.json per pipeline; new alerts become ``alert`` events; the lease gets the counts and ETA."""
        snaps = self.monitor.write(self, force=force, final=final)
        if not snaps:
            return
        try:
            self._feed(snaps)
        except Exception as e:  # noqa: BLE001 - like the status write: alert events / the lease never stop the runner
            log.warning("alert events / lease not updated: %r", e)

    def _feed(self, snaps: Mapping[str, Mapping[str, object]]) -> None:
        """New alerts of each written snapshot as ``alert`` events; the first pipeline's counts + ETA to the lease."""
        for m in self.members:
            snap = snaps.get(m.pipeline.name)
            if snap is None:
                continue
            keys = {re.sub(r"\d+(\.\d+)?", "#", a): a for a in snap.get("alerts") or ()}   # type: ignore[attr-defined]
            for k in sorted(set(keys) - self._alerted.get(m.pipeline.name, set())):
                self.event(None, "alert", {"text": keys[k]}, members=[m])
            self._alerted[m.pipeline.name] = set(keys)
        if self.lease is not None:
            first = snaps.get(self.members[0].pipeline.name) or {}
            etas = [s["eta_s"] for s in first.get("steps") or () if isinstance(s.get("eta_s"), int | float)]   # type: ignore[attr-defined]
            self.lease.update(counts=first.get("counts") or {}, eta_s=max(etas) if etas else None)

    # -- start
    def _done(self, node: Node) -> bool:
        try:
            return bool(node.done())
        except Exception as e:  # noqa: BLE001 - a broken predicate means "not done", and is reported
            self.event(node.key, "done_check_failed", {"error": repr(e)})
            return False

    def start(self) -> None:
        """Reconcile the ledger with the DAG and the durable outputs."""
        led = self.ledger
        for k, n in self.dag.steps.items():
            led.ensure(k, n.phase)
        widened = led.layouts()
        self.wide = {k: widened[str(k)] for k in self.dag.steps
                     if str(k) in widened and widened[str(k)][0] <= self.sched.gpus}
        rows = {r["step_key"]: r for r in led.rows()}
        for k, n in self.dag.steps.items():   # a decode of exported files that died with its process: files go
            r = rows.get(str(k), {})
            if r.get("status") == "running" and n.spec.args.get("prefixes") == "exported" \
                    and not (isinstance(r.get("pid"), int) and pid_alive(r["pid"])):
                self._drop_export(n)
        done = {k for k, n in self.dag.steps.items() if self._done(n)}
        done -= {k for k in done if k.kind == "plot" and not set(self.dag.steps[k].deps) <= done}   # redraw over them
        restorable = {k for k, n in self.dag.steps.items() if k.kind == "fit" and k not in done
                      and any(d.kind == "stats" and d not in done for d in n.deps) and stage1_restorable(n)}
        unneeded = unneeded_steps(self.dag, done, restorable)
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
            if k in unneeded:   # an input of finished outputs only: not rebuilt
                led.mark(k, "done", finished=self.clock())
                self.event(k, "skipped", {"reason": "every step that needs it is done or restores stage 1"})
                continue
            led.clear_stop(k)
            fresh = st in ("failed", "blocked", "paused")
            if fresh:   # fresh retries restart from the planned layout
                led.clear_oom(k)
                self.wide.pop(k, None)
            led.mark(k, "pending", pid=None, pgid=None, gpus=None, **({"attempt": 0} if fresh else {}))
        led.set_meta(RUNNER_STOP, None)
        self.event(None, "runner_start", {"pid": os.getpid(), "pipelines": [m.pipeline.name for m in self.members]})
        self.write_status(force=True)

    def _adopt(self, node: Node, row: Mapping[str, object]) -> bool:
        pid = row.get("pid")
        hb = row.get("heartbeat")
        if not isinstance(pid, int) or not pid_alive(pid):
            return False
        starts = [e for e in self.ledger.events(node.key) if e["event"] == "start"]
        owner_key = (starts[-1]["detail"].get("with") if starts else None) or str(node.key)   # type: ignore[union-attr]
        if f" step {owner_key} " not in cmdline_of(pid) + " ":   # not the process running this node (pid reused?):
            stale = not isinstance(hb, int | float) or self.clock() - hb > self.rules.stale_after_s
            if stale:
                return False
        owner = next((c for c in self.children.values() if c.pid == pid), None)
        if owner is not None:                 # another node of an adopted process
            owner.batch.append(node.key)
            self.event(node.key, "adopt", {"pid": pid, "with": str(owner.key)})
            return True
        gpus = tuple(row.get("gpus") or ())  # type: ignore[arg-type]
        res = self._res(node.key)
        held = next((a for a in res.layouts if a.gpus == len(gpus)), None)   # a moldable fit: the layout it holds
        if held is not None:
            self._hold(node.key, held)
        self.sched.adopt(node.key, gpus, held or res)
        self.children[node.key] = _Child(node.key, None, pid, gpus, None, self.clock())
        self.event(node.key, "adopt", {"pid": pid, "gpus": list(gpus)})
        return True

    # -- tick
    def statuses(self) -> dict[StepKey, str]:
        rows = {r["step_key"]: r["status"] for r in self.ledger.rows()}
        return {k: str(rows.get(str(k), "pending")) for k in self.dag.steps}

    def stopping(self) -> bool:
        return self.ledger.meta(RUNNER_STOP) is not None or (self.io is not None and self.io.lost is not None)

    def on_signal(self) -> None:
        """SIGTERM / SIGINT: the first pauses every step at the next tick, a second kills them."""
        if self._term_at is not None:
            self._term_at = -float("inf")
        self.term_requested = True

    def terminate(self) -> None:
        """Stop launching and pause every running step."""
        if self._term_at is not None:
            return
        self._term_at = self.clock()
        self.ledger.set_meta(RUNNER_STOP, "pause")
        self.event(None, "runner_stop", {"running": [str(k) for k in self.children]})
        for c in self.children.values():
            for k in (c.key, *c.batch):
                self.ledger.request_stop(k, "pause")
            if c.key.kind not in POLLING_KINDS:
                signal_tree(c.pid, signal.SIGTERM)

    def _reap(self, now: float) -> None:
        """After :meth:`terminate`: SIGTERM training steps after :data:`TERM_AFTER_S`, SIGKILL every process tree
        after :data:`KILL_AFTER_S`."""
        if self._term_at is None:
            return
        waited = now - self._term_at
        for c in self.children.values():
            if waited >= KILL_AFTER_S:
                signal_tree(c.pid, signal.SIGKILL)
            elif waited >= TERM_AFTER_S and c.key.kind in POLLING_KINDS:
                signal_tree(c.pid, signal.SIGTERM)

    def tick(self) -> bool:
        """One scheduling round; False once nothing is running and nothing more can start."""
        if self.term_requested or (self._term_at is None and self.ledger.meta(RUNNER_STOP) == "pause"):
            self.terminate()
        now = self.clock()
        self._reap(now)
        for child in list(self.children.values()):
            self._poll(child, now)
        st = self.statuses()
        done = frozenset(k for k, s in st.items() if s == "done")
        needed = self._needed(done)
        ready = [k for k in self._ready(done, st) if k in needed
                 and st[k] in ("pending", "ready") and k not in self.children and self.not_before.get(k, 0) <= now]
        if self.switching:
            self._poll_switches(now)
        if not self.stopping():
            ordered = self.dag.order(self._server_ready(ready, now))
            own = {g for p in self.sched.placed.values() for g in p.gpus}   # foreign marks are re-probed every tick
            if self.gpu_probe is not None and len(own) < self.sched.gpus and any(self._res(k).gpus for k in ordered):
                self._foreign_busy()
            ch = self.dag.children()   # a GPU step feeding a moldable fit claims a share for it (stats -> fit)
            claims = {k for k in ordered if self._res(k).gpus and any(self.dag.steps[c].res.layouts for c in ch[k])}
            placed = self._one_stream(self.sched.pick([(k, self._offer(k)) for k in ordered], claims))
            for a in placed:   # a moldable fit keeps the layout it launched with (retries, OOM widening, resume)
                if self.dag.steps[a.key].res.layouts and a.key not in self.wide:
                    self._hold(a.key, a.res)
            batches = self._batches(placed, [k for k in ordered if k not in {a.key for a in placed}])
            for a in placed:
                self._launch(self.dag.steps[a.key], a.gpus, batches[a.key])
        self.write_status()
        if self.children or self.switching:
            return True
        if self.stopping():
            return False
        waiting = [k for k in self._ready(done, st)
                   if k in needed and st[k] in ("pending", "ready") and k not in self.children]
        return bool(waiting)

    def _ready(self, done: frozenset[StepKey], st: Mapping[StepKey, str]) -> list[StepKey]:
        """Steps whose deps are done; a plot also once each dep is done, failed or blocked."""
        settled = done | {k for k, s in st.items() if s in ("failed", "blocked")}
        return [k for k, n in self.dag.steps.items() if k not in done
                and all(d in (settled if k.kind == "plot" else done) for d in n.deps)]

    def _needed(self, done: frozenset[StepKey]) -> set[StepKey]:
        """Not-done steps that are results (:data:`RESULT_KINDS`), sinks, or deps of a needed step; inputs whose
        consumers are all done are skipped."""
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

    def _served(self, k: StepKey) -> bool:
        """Whether node ``k`` decodes on a vLLM server (its process holds only the source + map beside it)."""
        return served(self.dag.steps[k])

    # -- vLLM servers of exported prefixes
    def _managed(self) -> set[str]:
        """The vLLM servers export steps name (their receiver's, and a ``source_backend`` server's), and those capture
        steps read and training steps take down (``train_rows = "vllm"``)."""
        out: set[str] = set()
        for n in self.dag.steps.values():
            a = n.spec.args
            if n.key.kind == "export":
                out.add(str(a["server_down"]))
                if str(a.get("source_backend") or "").startswith("vllm:"):
                    out.add(str(a["source_backend"]).removeprefix("vllm:"))
            if n.key.kind == "capture":
                out.add(str(a["server_up"]))
            out.update(str(x) for x in a.get("servers_down") or ())   # type: ignore[attr-defined]
        return out

    def _server_needs(self, k: StepKey) -> dict[str, bool]:
        """Managed server name -> the state node ``k`` needs (True: up, it decodes, prefills or captures there; False:
        down: an export loads on the GPUs its receiver's server holds, a ``servers_down`` step on theirs, and a server
        sharing GPUs with one ``k`` needs up)."""
        a = self.dag.steps[k].spec.args
        up = {str(b).removeprefix("vllm:") for b in (a.get("source_backend"),) if str(b or "").startswith("vllm:")
              and a.get("prefixes") != "exported"}   # a decode of exported files never asks its source
        if k.kind != "export":
            up |= {str(b).removeprefix("vllm:") for b in (a.get("backend"),) if str(b or "").startswith("vllm:")}
        if k.kind == "capture":
            up.add(str(a["server_up"]))
        need = {name: True for name in up if name in self.managed}
        if k.kind == "export":
            need[str(a["server_down"])] = False
        for name in a.get("servers_down") or ():   # type: ignore[attr-defined]  # a training step on their GPUs
            need[str(name)] = False
        for name in self.managed - set(need):   # two servers on one GPU never run together
            if any(set(self._devices(name)) & set(self._devices(u)) for u in need if need[u]):
                need[name] = False
        return need

    def _devices(self, name: str) -> tuple[int, ...]:
        srv = self.servers.get(name)
        return () if srv is None else tuple(srv.devices)

    def _server_ready(self, ready: list[StepKey], now: float) -> list[StepKey]:
        """``ready`` less the steps whose managed vLLM servers are in the other state. The first such step in DAG
        order gets its servers switched (stops before starts) once no running step and no other ready step needs
        their current state; the rest wait (``server_wait`` events, status alerts)."""
        if self.server_probe is None or not self.managed:
            return ready
        self._poll_switches(now)
        state = {name: self.server_probe(name) for name in self.managed}
        needs = {k: self._server_needs(k) for k in ready}
        busy = {(name, up) for c in self.children.values() for k in (c.key, *c.batch)
                for name, up in self._server_needs(k).items()}
        fits = [k for k in ready if not self.switching and all(state[n] == up for n, up in needs[k].items())]
        busy |= {(n, up) for k in fits for n, up in needs[k].items()}
        waits: dict[StepKey, str] = {}
        for k in self.dag.order([k for k in ready if k not in fits]):
            change = {n: up for n, up in needs[k].items() if state[n] != up}
            if (bad := next((n for n in change if n in self.server_failed), None)) is not None:
                self._server_failure(k, bad)
                continue
            if self.switching:
                sw = next(iter(self.switching.values()))
                waits[k] = f"vLLM server {sw.name}: {sw.verb} in progress (exported prefixes)"
                continue
            held = [n for n, up in change.items() if (n, not up) in busy]
            if held:
                waits[k] = (f"vLLM server {held[0]}: ready steps need it {'UP' if change[held[0]] else 'DOWN'}; "
                            f"running or ready steps still use it {'DOWN' if change[held[0]] else 'UP'}")
                continue
            stops = [n for n, up in change.items() if not up]
            for n in stops or [n for n, up in change.items() if up]:
                self._switch(n, "stop" if stops else "start", now)
            sw = next(iter(self.switching.values()))
            waits[k] = f"vLLM server {sw.name}: {sw.verb} in progress (exported prefixes)"
        for k, why in waits.items():
            if self.server_waits.get(k) != why:
                self.event(k, "server_wait", {"why": why})
        self.server_waits = waits
        return [k for k in ready if k not in waits and k in fits]

    def _switch(self, name: str, verb: Literal["start", "stop"], now: float) -> None:
        """Launch ``scripts/vllm_serve.sh <verb> <name>`` in the background."""
        proc, log_path = self.server_ctl(verb, name)
        self.switching[name] = _Switch(name, verb, proc, now, log_path)
        self.event(None, "server_switch", {"server": name, "verb": verb, "pid": proc.pid})
        log.warning("vLLM server %s: %s (exported prefixes)", name, verb)

    def _poll_switches(self, now: float) -> None:
        """Record finished starts / stops with their cost; a failed one fails the steps needing that state."""
        for name, sw in list(self.switching.items()):
            rc = sw.proc.poll()
            if rc is None:
                continue
            del self.switching[name]
            dt = now - sw.started
            if rc == 0:
                self.event(None, "server_switched", {"server": name, "verb": sw.verb, "seconds": round(dt, 1)})
                log.warning("vLLM server %s: %s took %.0f s", name, sw.verb, dt)
                continue
            tail = log_tail(sw.log_path, LOG_TAIL_BYTES).strip().splitlines()[-5:] if sw.log_path else []
            self.server_failed[name] = (f"scripts/vllm_serve.sh {sw.verb} {name} failed after {dt:.0f} s (rc {rc}): "
                                        + " | ".join(tail))
            self.event(None, "server_failed", {"server": name, "verb": sw.verb, "rc": rc, "error":
                                               self.server_failed[name]})

    def _server_failure(self, k: StepKey, name: str) -> None:
        why = f"vLLM server {name} could not be switched: {self.server_failed[name]}"
        self.ledger.mark(k, "failed", finished=self.clock(), error=why, pid=None)
        self.event(k, "fail", {"error": why})
        self._block(k)

    def _server_cmd(self, verb: str, name: str) -> tuple[subprocess.Popen[bytes], Path | None]:
        log_path = paths.hot_only() / "vllm_switch" / f"{name}-{verb}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "ab") as f:
            proc = subprocess.Popen(["bash", "scripts/vllm_serve.sh", verb, name], stdout=f, stderr=subprocess.STDOUT,
                                    cwd=self.cwd, env={**os.environ, **self.env}, start_new_session=True)
        return proc, log_path

    def _drop_export(self, node: Node) -> None:
        """Delete what an exported decode left (its process ended); its export steps the files fed are pending
        again."""
        from kvt.pipeline.steps import EvalBody

        body = node.body()
        if isinstance(body, EvalBody):
            try:
                body.drop_export(lambda m: log.warning("%s", m))
            except Exception as e:  # noqa: BLE001 - reported; the export check below decides what reruns
                self.event(node.key, "export_drop_failed", {"error": repr(e)})

    def _stream_sig(self, k: StepKey) -> tuple[object, ...] | None:
        """What a process shares with the nodes joining it (own pipeline, arm, layout); a served arm's nodes share
        one server stream whatever their layouts. None: ``k`` runs alone."""
        s = arm_signature(self.dag.steps[k])
        if s is None or self.ledger.ooms(k) or k in self.wide:   # an OOMed node runs alone, at its own layout
            return None
        res = self._res(k)
        gpus, tp = (0, 0) if self._served(k) else (res.gpus, res.tp)
        return (self.owner[k].pipeline.name, *s[:-2], gpus, tp)

    def _one_stream(self, placed: list[Assignment]) -> list[Assignment]:
        """Of the served nodes of one arm placed at once, only the widest launches (the rest join it): one source
        copy per arm beside the server."""
        best: dict[object, Assignment] = {}
        for a in placed:
            if self._served(a.key) and (s := self._stream_sig(a.key)) is not None:
                if s not in best or a.res.gpus > best[s].res.gpus:
                    best[s] = a
        keep = {a.key for a in best.values()}
        out = []
        for a in placed:
            if self._served(a.key) and self._stream_sig(a.key) is not None and a.key not in keep:
                self.sched.release(a.key)
            else:
                out.append(a)
        return out

    def _batches(self, placed: Sequence[Assignment], left: Sequence[StepKey]) -> dict[StepKey, list[StepKey]]:
        """Give each ready node no GPU takes now to the least loaded process launched now on the same arm."""
        out: dict[StepKey, list[StepKey]] = {a.key: [] for a in placed}
        owners: dict[object, list[StepKey]] = defaultdict(list)

        sig = self._stream_sig

        def fits(k: StepKey, o: StepKey) -> bool:   # a served process holds the source on its owner's GPUs
            return not self._served(k) or self._res(k).gpus <= self._res(o).gpus

        def shard_of(k: StepKey) -> tuple[object, ...] | None:
            n = self.dag.steps[k]
            return (n.spec.args.get("eval"), n.phase) if n.spec.args.get("shard") else None

        for a in placed:
            if (s := sig(a.key)) is not None:
                owners[s].append(a.key)
        total = Counter(s for s in map(sig, (*(a.key for a in placed), *left)) if s is not None)

        def cap(s: tuple[object, ...]) -> int:   # spread an arm over the pod: a busy GPU now may free next tick
            need = int(s[-2])  # type: ignore[call-overload]
            return total[s] if need == 0 else -(-total[s] // max(1, self.sched.gpus // need))

        for k in left:
            s = sig(k)
            same = [o for o in owners.get(s, ()) if (shard_of(k) is None   # sibling shards run in parallel
                    or shard_of(k) not in {shard_of(x) for x in (o, *out[o])})
                    and 1 + len(out[o]) < cap(s) and fits(k, o)]  # type: ignore[arg-type]
            if same:
                out[min(same, key=lambda o: len(out[o]))].append(k)
        return out

    def _launch(self, node: Node, gpus: tuple[int, ...], batch: Sequence[StepKey] = ()) -> None:
        k = node.key
        row = self.ledger.row(k) or {}
        attempt = int(row.get("attempt") or 0) + 1   # type: ignore[call-overload]
        own = self.owner[k]
        rel = paths.run_log_rel(own.pipeline.name, node.step_id, self.pod, attempt)
        log_path = paths.hot(rel)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, **self.env, "PYTHONUNBUFFERED": "1"}
        env["CUDA_VISIBLE_DEVICES"] = visible_devices(gpus, os.environ.get("CUDA_VISIBLE_DEVICES"))
        res = self._res(k)
        ranks = max(1, res.tp)
        env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = str(max(1, res.cpu_threads // ranks))
        env[paths.ENV_MEM_SCALE] = str(0.5 ** self.ledger.ooms(k))
        served = self.served_probe() if self.served_probe else {}
        if any(served.get(g, 0.0) > 0 for g in gpus):   # beside a live vLLM server: leave it its headroom
            heads = [s.headroom_gb for s in getattr(own.ctx, "servers", {}).values()] if own.ctx is not None else []
            default = VllmServer.__dataclass_fields__["headroom_gb"].default
            env[paths.ENV_FREE_RESERVE] = str(max(heads, default=default))
        env[paths.ENV_SLOW_LOG] = str(paths.hot(paths.run_slow_rel(rel)))
        env[paths.ENV_ALLOW_SLOW] = ",".join(node_speed(own.ctx, node, own.pipeline).allow_slow)
        argv = list(own.command(k))
        env[paths.ENV_TWO_PHASE] = "1" if res.two_phase else "0"   # the plan's two-phase choice, not re-derived
        if ranks > 1:   # tensor parallel: one rank process per GPU under torchrun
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
        batch, reset = node.spec.args.get("prefixes") == "exported", []
        if batch:   # its exported files never outlive the process; the exports they came from rerun
            self._drop_export(node)
            reset = [d for d in node.deps if d.kind == "export" and self.statuses().get(d) == "done"
                     and not self._done(self.dag.steps[d])]
            for d in reset:
                led.mark(d, "pending", pid=None)
                self.event(d, "replan", {"reason": f"{k} decoded its batch of exported prefixes"})
        stop = led.stop_request(k)
        if stop == "pause":
            led.clear_stop(k)
            led.mark(k, "paused", finished=now, rc=rc, pid=None)
            self.event(k, "pause", {"attempt": attempt, "rc": rc})
            if self.io is not None:
                self.io.request_push(resume=True)
            return
        if (rc in (0, None) or row.get("status") == "done") and self._done(node):   # done: the process marked it
            led.clear_stop(k)
            led.clear_oom(k)
            self.wide.pop(k, None)
            led.mark(k, "done", finished=now, rc=rc, error=None, pid=None)
            self.event(k, "done", {"attempt": attempt, "rc": rc})
            release_hot(self.dag, k, self.statuses())
            if self.io is not None:
                self.io.request_push()
            return
        if batch and rc == 0 and reset:   # one export batch decoded: the next one exports
            led.mark(k, "pending", finished=now, rc=rc, error=None, pid=None, attempt=0)
            self.event(k, "requeue", {"reason": "next batch of exported prefixes"})
            return
        if self._replan_stats(node):
            led.mark(k, "pending", finished=now, rc=rc, error=None, pid=None, attempt=0)
            self.event(k, "requeue", {"reason": "no usable stage-1 base: its skipped stats re-planned", "rc": rc})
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
        log_path = child.log_path or (paths.hot(str(row["log"])) if row.get("log") else None)
        line = "" if rc == 0 else error_line(log_tail(log_path, LOG_TAIL_BYTES), k)
        self._failure(node, attempt, rc, why, oom=oom, line=line)

    def _replan_stats(self, node: Node) -> bool:
        """A fit that ended without a stage-1 base: set its done-marked stats deps whose outputs are gone pending."""
        if node.key.kind != "fit":
            return False
        st = self.statuses()
        gone = [d for d in node.deps if d.kind == "stats" and st.get(d) == "done" and not self._done(self.dag.steps[d])]
        if not gone or stage1_restorable(node):
            return False
        for d in gone:
            self.ledger.mark(d, "pending", pid=None)
            self.event(d, "replan", {"reason": f"{node.key} has no usable stage-1 base"})
        return True

    def _failure(self, node: Node, attempt: int, rc: int | None, why: str, *, oom: bool, line: str = "") -> None:
        k, led, now, own = node.key, self.ledger, self.clock(), self.owner[node.key]
        if oom and self._oom_retry(node, attempt, rc, why):
            return
        why = f"{why}: {line}" if line else why
        kind = failure_kind(rc, line)
        repeat = kind == "unknown" and self.last_error.get(k) == why
        self.last_error[k] = why
        if oom:
            why = f"out of memory at every layout and memory scale tried ({why}): needs a bigger pod"
        elif kind == "deterministic" or repeat:
            why = f"{why} ({'deterministic error' if kind == 'deterministic' else 'same error twice'}: not retried)"
        elif attempt <= own.pipeline.retries:
            wait = own.pipeline.retry_backoff_s[attempt - 1]
            self.not_before[k] = now + wait
            led.mark(k, "pending", finished=now, rc=rc, error=why, pid=None)
            self.event(k, "retry", {"attempt": attempt, "rc": rc, "error": why, "backoff_s": wait})
            return
        led.mark(k, "failed", finished=now, rc=rc, error=why, pid=None)
        self.event(k, "fail", {"attempt": attempt, "rc": rc, "error": why})
        self._block(k)

    def _block(self, k: StepKey) -> None:
        for d in sorted(self.dag.descendants(k), key=str):
            if d.kind != "plot":           # a plot is drawn anyway (Runner._ready)
                self.ledger.mark(d, "blocked", error=f"blocked by failed {k}")

    def _oom_retry(self, node: Node, attempt: int, rc: int | None, why: str) -> bool:
        """Requeue ``node`` after a GPU OOM at half memory scale, then on a wider layout; False when neither is left."""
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
        """Whether ``node``'s receiver may run tensor parallel over ``n`` GPUs (never beside a vLLM server: its
        idle ranks would spin on the server's GPUs; such a node widens as a layer split)."""
        a, own = node.spec.args, self.owner[node.key]
        if served(node):
            return False
        ctx = own.ctx
        if ctx is None or node.key.kind == "control" or str(a.get("arm", "")).startswith("control") \
                or node_speed(ctx, node, own.pipeline).tensor_parallel == "off":
            return False
        pair = ctx.pairs.get(str(a.get("pair")))
        name = a.get("model") or (pair.receiver if pair is not None else None)
        if name not in ctx.models:
            return False
        from kvt.models.placement import tp_dims
        from kvt.models.registry import hf_config

        spec = ctx.models[str(name)]
        try:
            mode = tp_dims(hf_config(spec), spec.weights).mode(n)
        except (OSError, ValueError):
            return False
        return mode is not None and not (node.key.kind == "fit" and mode == "experts")

    def _res(self, k: StepKey) -> Resources:
        """``k``'s resources at its runtime layout."""
        return runtime_res(self.dag.steps[k].res, self.wide.get(k))

    def _offer(self, k: StepKey) -> Resources:
        """What ``k`` is placed with (:func:`launch_res`)."""
        return launch_res(self.dag.steps[k], self.wide.get(k))

    def _hold(self, k: StepKey, res: Resources) -> None:
        """Keep moldable ``k`` at layout ``res`` (retries, OOM widening and resume start from it)."""
        self.ledger.set_layout(k, res.gpus, res.tp)
        self.wide[k] = (res.gpus, res.tp)
        self.event(k, "mold", {"gpus": res.gpus, "tp": res.tp})

    def _foreign_busy(self) -> None:
        """Mark GPUs holding more than :data:`FOREIGN_GB` without a step of ours as busy."""
        assert self.gpu_probe is not None
        used = self.gpu_probe(self.sched.gpus, os.environ.get("CUDA_VISIBLE_DEVICES"))
        served = self.served_probe() if self.served_probe else {}   # a live vLLM server's share: steps run beside it
        mine = {g for c in self.children.values() for g in c.gpus}
        busy = {g for g, gb in used.items() if gb - served.get(g, 0.0) > FOREIGN_GB and g not in mine}
        if busy != self.sched.foreign:
            self.event(None, "gpus_busy", {"gpus": sorted(busy), "used_gb": {str(g): round(used[g], 1) for g in busy}})
        self.sched.foreign = busy

    # -- loop
    def _wait(self) -> None:
        """Sleep until the next tick or until one of our children exits."""
        end = time.monotonic() + self.tick_s
        while (left := end - time.monotonic()) > 0:
            if self.term_requested and self._term_at is None:
                return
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
        if not self._needed(done):              # all done, or only unneeded steps left
            return EXIT_OK
        return EXIT_STOPPED

    def loop(self, *, final_push: bool = True) -> int:
        try:
            while self.tick():
                self._wait()
        finally:
            self.write_status(force=True, final=True)
            if self.io is not None:
                self.io.close(final_push=final_push)
            self.ledger.set_meta(RUNNER_STOP, None)
        rc = self.exit_code()
        self.event(None, "runner_exit", {"rc": rc})
        return rc


def wider(res: Resources, pod: int, tp_ok: Callable[[int], bool] = lambda n: False) -> Resources | None:
    """Next layout after repeated OOMs within ``pod``: double TP degree if possible, else double the layer split."""
    gpus = min(pod, 2 * max(1, res.gpus))
    pow2 = 1 << (gpus.bit_length() - 1)
    if res.tp > 1 or (res.gpus == 1 and pow2 > 1 and tp_ok(pow2)):
        return _with_layout(res, pow2, pow2) if pow2 > res.gpus and tp_ok(pow2) else None
    return _with_layout(res, gpus, 1) if gpus > res.gpus else None


def runtime_res(res: Resources, wide: tuple[int, int] | None) -> Resources:
    """``res`` at runtime layout ``wide`` (picked at launch or widened after OOMs; None = as planned)."""
    if wide is None:
        return res
    return next((a for a in res.layouts if (a.gpus, a.tp) == wide), _with_layout(res, *wide))


def served(node: Node) -> bool:
    """Whether ``node``'s arm decodes on a vLLM server (its step refuses tensor parallelism; an export step loads its
    source with the server down)."""
    kind = getattr(getattr(node, "key", None), "kind", None)
    return kind != "export" and str(node.spec.args.get("backend", "")).startswith("vllm:")


def launch_res(node: Node, wide: tuple[int, int] | None) -> Resources:
    """``node``'s runtime layout; a moldable fit with stage-2 state only at the degree that wrote it."""
    if wide is not None and wide[1] > 1 and served(node):   # a served step runs TP-free on whatever it recorded
        wide = (wide[0], 1)
    res = runtime_res(node.res, wide)
    if not res.layouts:
        return res
    from kvt.store.checkpoint import saved_world

    try:
        world = saved_world((paths.hot(r) for r in node.resume_rels()), unmarked=(paths.STAGE2_CKPT,))
    except (OSError, ValueError, LookupError):
        return res
    return next((a for a in res.layouts if a.tp == world), res)


def _with_layout(res: Resources, gpus: int, tp: int) -> Resources:
    return Resources(gpus=gpus, cpu_threads=8 * gpus, host_ram_gb=float(32 * gpus), tokens=res.tokens, tp=tp,
                     source_tp=res.source_tp and tp > 1, two_phase=res.two_phase)


def server_up(name: str) -> bool:
    """Whether vLLM server ``name`` runs on this host (:func:`kvt.gen.vllm.server_up`)."""
    from kvt.gen.vllm import server_up as up

    return up(name)


def served_gb() -> dict[int, float]:
    """GB per GPU id the processes of this host's live vLLM servers use (``nvidia-smi``; the server's process group,
    so CUDA contexts and NCCL buffers count too); {} when none."""
    from kvt.gen.vllm import served_pgids

    groups = served_pgids()
    if not groups:
        return {}
    index = {uuid: int(i) for i, uuid in smi("index,uuid") if i.strip().isdigit()}
    out: dict[int, float] = {}
    for uuid, pid, mib in smi("gpu_uuid,pid,used_memory", what="compute-apps"):
        with contextlib.suppress(ValueError, OSError):
            if os.getpgid(int(pid)) in groups and uuid in index:
                out[index[uuid]] = out.get(index[uuid], 0.0) + float(mib) / 1024
    return out


def gpu_used_gb(count: int, parent: str | None) -> dict[int, float]:
    """GB in use on each of ``count`` GPUs (``nvidia-smi``, no CUDA context); {} when unreadable."""
    used: dict[str, float] = {}
    for index, uuid, mib in smi("index,uuid,memory.used"):
        with contextlib.suppress(ValueError):
            used[index] = used[uuid] = float(mib) / 1024
    entries = visible_devices(range(count), parent).split(",")
    return {g: used[e] for g, e in enumerate(entries) if e in used}


def error_line(tail: str, key: StepKey | None = None) -> str:
    """The last exception line of a step log tail, skipping torchrun's ``ChildFailedError``; "" when none."""
    marker = None if key is None else f"{key}: failed"
    if marker and marker in tail:
        tail = tail[tail.rindex(marker):]
    found = ""
    for line in tail.splitlines():
        m = _EXC_LINE.match(line.strip())
        if m and m.group(2) != "ChildFailedError":
            found = line.strip()
    return found[:500]


def failure_kind(rc: int | None, line: str) -> Literal["transient", "deterministic", "unknown"]:
    """How a non-OOM failure is handled: retried with backoff, failed at once, or retried unless it repeats."""
    if rc == 0:            # exited cleanly with rows still pending (e.g. a rate-limited endpoint): back off, retry
        return "transient"
    if rc is not None and (rc < 0 or rc > 128):           # killed by a signal
        return "transient"
    if any(p in line for p in TRANSIENT_PATTERNS):
        return "transient"
    m = _EXC_LINE.match(line)
    if m and m.group(2) in DETERMINISTIC:
        return "deterministic"
    return "unknown"


def process_tree(pid: int) -> list[int]:
    """``pid`` and every live descendant (from ``/proc``)."""
    kids: dict[int, list[int]] = defaultdict(list)
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                kids[int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])].append(int(d.name))
            except (OSError, ValueError, IndexError):
                continue
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        todo += kids.get(p, [])
    return out


def signal_tree(pid: int, sig: int) -> None:
    """Send ``sig`` to ``pid``'s process groups and every process of its tree."""
    tree = process_tree(pid)
    own = os.getpgid(0)
    groups = set()
    for p in tree:
        with contextlib.suppress(OSError):
            groups.add(os.getpgid(p))
    for g in groups - {own}:
        with contextlib.suppress(OSError):
            os.killpg(g, sig)
    for p in tree:
        with contextlib.suppress(OSError):
            os.kill(p, sig)


# -- entry points
def restrict(dag: Dag, kinds: Iterable[str], match: str = "*") -> Dag:
    """The sub-DAG of the given kinds (all when empty) whose id matches ``match``, plus their dependencies."""
    kinds = set(kinds)
    want = {k for k in dag.steps if (not kinds or k.kind in kinds) and fnmatch.fnmatchcase(k.name, match)}
    todo = list(want)
    while todo:
        for d in dag.steps[todo.pop()].deps:
            if d not in want:
                want.add(d)
                todo.append(d)
    return dataclasses.replace(dag, steps={k: n for k, n in dag.steps.items() if k in want})


def _take_ledger(ledger: Ledger, names: Sequence[str], pod: str, dag: Dag) -> None:
    for k, v in (("pipeline", ",".join(names)), ("runner_pid", str(os.getpid())), ("pod", pod),
                 ("plan_sha", dag.sha())):
        ledger.set_meta(k, v)


TEACHER_KINDS = frozenset({"fit", "control"})


def _receiver(node: Node) -> str | None:
    pair = node.spec.args.get("pair")
    if node.key.kind not in TEACHER_KINDS or node.ctx is None or pair not in node.ctx.pairs:
        return None
    return node.ctx.pairs[str(pair)].receiver


def _own_units(node: Node) -> tuple[str, ...]:
    """The resume units a done node owns: a stats node only its moments unit, a fit / control all."""
    if node.key.kind == "stats":
        fi = getattr(node.body(), "fi", None)
        job = None if fi is None else fi.resume_jobs.get("moments")
        return () if job is None else (paths.resume_rel(*job),)
    return node.resume_rels() if node.key.kind in TEACHER_KINDS else ()


def release_hot(dag: Dag, key: StepKey, statuses: Mapping[StepKey, str]) -> list[Path]:
    """Delete a done node's hot resume units and teacher memo unless a not-done node uses them; returns the paths."""
    import shutil

    node = dag.steps[key]
    rest = [n for k, n in dag.steps.items() if k != key and statuses.get(k) != "done"]
    try:
        keep = {r for n in rest for r in n.resume_rels()}
        drop = [paths.hot(r) for r in _own_units(node) if r not in keep]
        recv = _receiver(node)
        if recv is not None and not any(_receiver(n) == recv for n in rest):
            drop.append(paths.teacher_path(recv, "x").parent)
    except Exception as e:  # noqa: BLE001 - a cache cleanup never fails the run
        log.warning("release_hot %s: %r", key, e)
        return []
    gone = [d for d in drop if d.is_dir()]
    for d in gone:   # a unit's stage-1 base stays (durable; the next push copies it)
        try:
            for c in d.iterdir():
                if c.is_dir():
                    shutil.rmtree(c, ignore_errors=True)
                elif c.name not in paths.STAGE1_BASE:
                    c.unlink(missing_ok=True)
            if not any(d.iterdir()):
                d.rmdir()
        except OSError as e:
            log.warning("release_hot %s: %s: %r", key, d, e)
    return gone


def _runtime_pins() -> set[str]:
    """Data pins benches and scorers read by constant name."""
    from kvt.evals.benches.deveval_build import EVAL_PIN
    from kvt.evals.benches.locomo import LOCOMO_PIN
    from kvt.evals.benches.longctx import LONGCTX_PIN
    from kvt.evals.benches.sources import HF_PIN, RAW_PIN
    from kvt.scoring.harness import BCB_ENV_PIN
    from kvt.scoring.qmsum_judge import KEYFACTS_PIN

    return {EVAL_PIN, LOCOMO_PIN, LONGCTX_PIN, HF_PIN, RAW_PIN, BCB_ENV_PIN, KEYFACTS_PIN}


def plan_data_rels(dag: Dag) -> list[str]:
    """``data/<pin>`` of the durable pins the plan's configs name, plus :func:`_runtime_pins`."""
    try:
        have = sorted(os.listdir(paths.durable("data")))
    except OSError:
        return []
    ctxs = {id(n.ctx): n.ctx for n in dag.steps.values() if n.ctx is not None}
    text = "\n".join([*map(repr, ctxs.values()), *(repr(n.spec) for n in dag.steps.values())])
    want = _runtime_pins()
    return [paths.data_rel(p) for p in have if p in want or f"'{p}'" in text]


def runner_lock_path() -> Path:
    """The pod's runner lock file (one runner per ledger)."""
    return paths.ledger_path().with_name("runner.lock")


@contextlib.contextmanager
def runner_lock() -> Iterator[bool]:
    """Hold the runner lock (True), or yield False when another live runner holds it."""
    import fcntl

    path = runner_lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
        yield True
    finally:
        os.close(fd)


def lock_holder() -> str | None:
    """The pid of the live runner holding the lock ("?" when unreadable), None when none runs."""
    with runner_lock() as got:
        if got:
            return None
    try:
        return runner_lock_path().read_text().strip() or "?"
    except OSError:
        return "?"


def restore_token_tables() -> None:
    """Restore the durable eval token tables before planning (best effort)."""
    try:
        rep = sync.restore_report([paths.TOKEN_TABLES])
    except (sync.DurableUnavailable, paths.RootNotSet, OSError, ValueError) as e:
        print(f"restore: token tables skipped ({e})", file=sys.stderr)
        return
    if rep.copied:
        print(f"restore: {len(rep.copied)} token tables")


def restore_pipeline(dag: Dag) -> sync.SyncReport:
    """Fresh-pod restore (durable -> hot): data pins, ``runs/<p>/``, training then result node rels and big
    files, then resume state of nodes not done."""
    sync.probe()
    rep = sync.restore_report([*plan_data_rels(dag), paths.run_rel(dag.pipeline), paths.TOKEN_TABLES],
                              probe_first=False)
    late = RESULT_KINDS | {"traces"}
    whole_data = [False]

    def rels(first: bool) -> list[str]:
        nodes_ = [n for n in dag.steps.values() if (n.key.kind not in late) == first]
        try:
            return list(dict.fromkeys(r for n in nodes_ for r in (*n.inputs(), *n.outputs())))
        except FileNotFoundError as e:
            if whole_data[0]:
                raise
            log.warning("restore: %s; restoring all of data/", e)
            whole_data[0] = True
            rep.merge(sync.restore_report(["data"], probe_first=False))
            return rels(first)

    rep.merge(sync.restore_report(rels(True), probe_first=False, defer_over=sync.BIG))
    rep.merge(sync.restore_report(rels(False), probe_first=False, defer_over=sync.BIG))
    deferred, rep.deferred = rep.deferred, []
    rep.merge(sync.restore_report(deferred, probe_first=False))
    resume = list(dict.fromkeys(r for n in dag.steps.values() if not n.done() for r in n.resume_rels()))
    return rep.merge(sync.restore_report(resume, probe_first=False)) if resume else rep


def frozen_plan(pipeline: str) -> dict[str, object] | None:
    """The last run's ``runs/<p>/plan.json`` on hot, or None."""
    try:
        path = paths.hot(paths.run_plan_rel(pipeline))
    except paths.RootNotSet:
        return None
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def snapshot_configs(ctxs: Sequence[PlanContext]) -> Path:
    """Copy the configs tree and pipeline files to content-addressed ``<hot>/_hot/configs/<sha>/``; returns it."""
    roots = {configs_root(c.path) or paths.configs_dir() for c in ctxs}
    if len(roots) != 1:
        raise ValueError(f"the pipelines of one runner must share one configs tree, got {sorted(map(str, roots))}")
    root = roots.pop()
    files = sorted(f for f in root.rglob("*") if f.is_file())
    extra = {f"pipelines/{c.path.name}": Path(c.path) for c in ctxs}
    import hashlib

    h = hashlib.sha256()
    for rel, f in [*((str(f.relative_to(root)), f) for f in files), *sorted(extra.items())]:
        h.update(rel.encode() + b"\0" + f.read_bytes() + b"\0")
    dst = paths.hot_only() / "configs" / h.hexdigest()[:16]
    if not dst.is_dir():
        tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(root, tmp)
        (tmp / "pipelines").mkdir(exist_ok=True)
        for rel, f in extra.items():
            shutil.copy2(f, tmp / rel)
        try:
            tmp.rename(dst)
        except OSError:          # another runner made the same snapshot first
            shutil.rmtree(tmp, ignore_errors=True)
    return dst


@dataclass
class Planned:
    """The DAG ``kvt step`` runs nodes of (rebuilt via :func:`kvt.pipeline.dag.nodes`)."""

    dag: Dag
    ctx: PlanContext

    def node(self, key: str) -> Node:
        """The node ``key``; LookupError when it is not in the plan."""
        k = StepKey.parse(key)
        if k not in self.dag.steps:
            raise LookupError(f"{key} is not a step of {self.ctx.path}")
        return self.dag.steps[k]


def planned(pipeline: Path, gpus: Gpus | None = None) -> Planned:
    """The pipeline's DAG for ``kvt step`` (on the runner's GPUs when given; eval sizes from the last plan.json)."""
    ctx = load_context(Path(pipeline), gpus=gpus)
    return Planned(nodes(ctx, frozen_plan(ctx.pipeline.name)), ctx)


def step_context(node: Node, ctx: PlanContext, ledger: Ledger, log_fn: Callable[[str], None] = print) -> StepContext:
    """The ``StepContext`` a step body runs with: devices, speed knobs, roots and attempt number."""
    row = ledger.row(node.key) or {}
    wide = ledger.layout(node.key)
    gpus = node.res.gpus if wide is None else wide[0]
    return StepContext(gpus=tuple(range(gpus)), speed=node_speed(ctx, node, ctx.pipeline), hot=paths.hot_root(),
                       durable=paths.durable_root(), attempt=int(row.get("attempt") or 1),  # type: ignore[call-overload]
                       log=log_fn)


def _members(pipelines: Sequence[Path], gpus: str | None, kinds: tuple[str, ...], match: str
             ) -> tuple[list[tuple[PlanContext, Dag, Dag]], Dag] | None:
    """(ctx, full plan, restricted plan) per pipeline and their union DAG; None after printing plan errors."""
    from kvt.models.placement import Gpus

    out, issues = [], []
    for p in pipelines:
        ctx = load_context(Path(p), gpus=None if gpus is None else Gpus.parse(gpus))
        full = plan(ctx)
        dag = restrict(full, kinds, match) if kinds or match != "*" else full
        print("\n".join(plan_lines(dag)))
        issues += [f"{ctx.pipeline.name}: {e}" for e in dag.errors()]
        out.append((ctx, full, dag))
    names = [c.pipeline.name for c, _, _ in out]
    if len(set(names)) != len(names):
        issues.append(f"pipeline names repeat: {names}")
    steps: dict[StepKey, Node] = {}
    rank: dict[StepKey, int] = {}
    for i, (ctx, _, dag) in enumerate(out):
        for k, n in dag.steps.items():
            rank.setdefault(k, i)
            if k in steps and k.kind == "plot":   # its outputs are under runs/<p>/: one per pipeline
                issues.append(f"{k}: two pipelines have this plot; give one of them another name")
            elif k in steps and steps[k].digest != n.digest:
                issues.append(f"{k}: {ctx.pipeline.name} plans it with another content key than an earlier pipeline")
            steps.setdefault(k, n)
    if issues:
        print(f"kvt run: {len(issues)} plan error(s); nothing ran\n  " + "\n  ".join(map(str, issues)),
              file=sys.stderr)
        return None
    first = out[0][2]
    if len(out) == 1:
        return out, first
    order = tuple(dict.fromkeys(e for _, _, d in out for e in d.eval_order))
    union = Dag(steps=steps, pipeline=first.pipeline, devices=first.devices, layouts=first.layouts, eval_order=order,
                rank=rank)
    return out, union


def run(pipelines: Sequence[Path], *, plan_only: bool, takeover: bool, kinds: Iterable[str] = (),
        restore: bool = True, gpus: str | None = None, match: str = "*") -> int:
    """``kvt run P [P2 ...]``: plan, then (unless ``plan_only``) lock, claim, restore, snapshot and run as one DAG.
    ``kinds`` / ``match`` restrict the run; ``gpus`` plans for another pod (``plan_only``)."""
    from kvt.store import atomic, writer

    pipelines = [Path(p) for p in pipelines]
    if gpus is not None and not plan_only:
        print("kvt run: --gpus describes another pod; it needs --plan", file=sys.stderr)
        return EXIT_PLAN
    if restore:
        restore_token_tables()
    got = _members(pipelines, gpus, tuple(kinds), match)
    if got is None:
        return EXIT_PLAN
    members, dag = got
    names = [c.pipeline.name for c, _, _ in members]

    def show_diff() -> None:
        for ctx, full, _ in members:
            last = frozen_plan(ctx.pipeline.name)
            if last is not None:
                diff = plan_diff(last, full)
                print("\n".join([f"{ctx.pipeline.name}: changes since the last plan.json:", *diff] if diff
                                else [f"{ctx.pipeline.name}: plan unchanged since the last run"]))

    if plan_only:
        show_diff()
        return EXIT_OK
    pod = paths.pod_id()
    rules = members[0][0].rules.runner
    runner: Runner | None = None

    def on_term(signum: int, frame: object) -> None:
        if runner is None:
            raise KeyboardInterrupt   # before the loop: abort (the claims are released below)
        runner.on_signal()

    with runner_lock() as locked:
        if not locked:
            print(f"kvt run: another runner (pid {runner_lock_path().read_text().strip()}) runs on this pod; "
                  "one runner per pod: kvt stop it, or add pipelines to it with kvt run P1 P2", file=sys.stderr)
            return EXIT_PLAN
        lease = Lease(names).start()
        claimed: list[str] = []

        def beat(p: str) -> None:
            for n in claimed:
                writer.heartbeat(n, p)

        handlers = {s: signal.signal(s, on_term) for s in (signal.SIGTERM, signal.SIGINT)}
        halt = threading.Event()
        try:
            sync.probe()
            for ctx, _, d in members:
                prev = writer.claim(ctx.pipeline.name, pod, takeover=takeover, outputs=d.output_keys(),
                                    stale_after_s=rules.stale_after_s, siblings=names)
                claimed.append(ctx.pipeline.name)
                if prev and not prev.get("released") and prev.get("pod") != pod:
                    print(f"claim: took over {ctx.pipeline.name} from pod {prev.get('pod')!r} "
                          f"(heartbeat {prev.get('heartbeat')})")
            ledger = Ledger()
            _take_ledger(ledger, names, pod, dag)
            if restore:
                rep = restore_pipeline(dag)
                more = [paths.run_rel(n) for n in names if n != dag.pipeline]
                if more:
                    r2 = sync.restore_report(more, probe_first=False)
                    rep = sync.SyncReport(copied=[*rep.copied, *r2.copied], skipped=rep.skipped + r2.skipped,
                                          refused=[*rep.refused, *r2.refused])
                print(f"restore: {len(rep.copied)} copied, {rep.skipped} up to date, {len(rep.refused)} skipped")
                if any(full.unsized() for _, full, _ in members):
                    print("kvt run: eval steps were sized without their item lengths; planning again after the restore")
                    got = _members(pipelines, gpus, tuple(kinds), match)
                    if got is None:
                        return EXIT_PLAN
                    members, dag = got
                    _take_ledger(ledger, names, pod, dag)
            show_diff()
            for ctx, full, _ in members:
                atomic.write_json_atomic(paths.hot(paths.run_plan_rel(ctx.pipeline.name)), full.to_json())
            snap = snapshot_configs([c for c, _, _ in members])
            devices = members[0][0].devices()
            team = [Member(c.pipeline, c, d, step_command(snap / "pipelines" / c.path.name, devices))
                    for c, _, d in members]
            threading.Thread(target=_beat_claims, args=(claimed, pod, rules.heartbeat_s, halt), name="kvt-claims",
                             daemon=True).start()
            io = IoWorker(rules, pod, events=lambda e, d: runner.event(None, e, d) if runner else None,
                          heartbeat_fn=beat)
            first = team[0]
            r = Runner(dag, pipeline=first.pipeline, rules=rules, ledger=ledger, scheduler=Scheduler(devices.count),
                       command=first.command, ctx=first.ctx, io=io, env={paths.ENV_CONFIGS: str(snap)},
                       members=team, gpu_probe=gpu_used_gb if devices.mem is not None else None,
                       served_probe=served_gb if devices.mem is not None else None, lease=lease,
                       server_probe=server_up)
            r.start()
            runner = r
            io.start()
            return r.loop()
        except KeyboardInterrupt:
            print("kvt run: interrupted before the runner started", file=sys.stderr)
            return EXIT_STOPPED
        except (writer.WriterHeld, writer.ClaimTimeout) as e:
            print(f"kvt run: {e}", file=sys.stderr)
            return EXIT_WRITER
        finally:
            halt.set()
            lease.release()
            for sig, h in handlers.items():
                signal.signal(sig, h)
            for name in claimed:
                with contextlib.suppress(OSError):
                    writer.release(name, pod)


def _beat_claims(names: Sequence[str], pod: str, every_s: float, halt: threading.Event) -> None:
    """Heartbeat the claims every ``every_s`` on their own thread."""
    from kvt.store import writer

    while not halt.wait(every_s):
        for n in names:
            with contextlib.suppress(Exception):
                writer.heartbeat(n, pod)


def up(pipelines: Sequence[Path], *, takeover: bool = False, wait_s: float = UP_WAIT_S) -> int:
    """``kvt up P [P2 ...]``: run ``kvt run`` detached; return once it holds the pod or exits (refused if one runs)."""
    pid = lock_holder()
    if pid is not None:
        print(f"a runner is already alive on this pod: pid {pid}, pipelines {Ledger().meta('pipeline')!r} "
              "(kvt stop it first; one runner per pod)", file=sys.stderr)
        return EXIT_PLAN
    ps = [Path(p).resolve() for p in pipelines]
    log_path = paths.hot_only() / f"runner-{'+'.join(p.stem for p in ps)}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-m", "kvt", "run", *map(str, ps), *(["--takeover"] if takeover else [])]
    with open(log_path, "ab") as logf:
        proc = subprocess.Popen(argv, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                cwd=paths.repo_root(), start_new_session=True,
                                env={**os.environ, "PYTHONUNBUFFERED": "1"})
    print(f"runner pid {proc.pid}: planning and claiming (log {log_path})", flush=True)
    Lease([p.stem for p in ps], pid=proc.pid).write()   # holds the pod while it plans; the runner takes it over
    end = time.monotonic() + wait_s
    while time.monotonic() < end:
        rc = proc.poll()
        if rc is not None:
            lease_remove(proc.pid)
            print(f"runner exited with {rc} before starting:\n" + "\n".join(log_tail(log_path, LOG_TAIL_BYTES).splitlines()[-30:]),
                  file=sys.stderr)
            return rc or EXIT_FAILED
        if Ledger().meta("runner_pid") == str(proc.pid):
            break
        time.sleep(1.0)
    else:
        print(f"runner pid {proc.pid} still planning after {wait_s:.0f} s; follow {log_path}")
    print(f"runner started: pid {proc.pid}, log {log_path}\nwatch: kvt status {ps[0]}   stop: kvt stop {ps[0]}")
    return EXIT_OK


def stop(pattern: str, *, mode: Literal["finalize", "pause"]) -> int:
    """``kvt stop <glob> --finalize|--pause``: glob over step keys or kinds; ``*`` or the pipeline stops the runner.
    Returns 0, or 1 when nothing matched."""
    ledger = Ledger()
    if pattern != "*" and Path(pattern).stem in (ledger.meta("pipeline") or "").split(","):
        pattern = "*"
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
        print(f"runner (pid {ledger.meta('runner_pid')}): no new steps will start"
              + ("; it pauses its steps and exits within ~1 min" if mode == "pause" else ""))
        return 0
    return 0 if hits else 1
