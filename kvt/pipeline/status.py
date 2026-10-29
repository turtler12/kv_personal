"""``runs/<p>/status.json``: the runner's view of every step (:class:`Monitor`), read by ``kvt status``
(:func:`show`).

Written every :data:`STATUS_EVERY_S` from what the runner already holds (ledger rows, DAG nodes): step states,
progress + ETA, GPU use, free disk, the eval x arm table and alerts. Readers (``kvt status``, ``scripts/board.py``)
only read the file, stdlib only."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from kvt import paths

if TYPE_CHECKING:
    from kvt.config.schema import RunnerRules
    from kvt.pipeline.base import StepKey
    from kvt.pipeline.dag import Dag, Node
    from kvt.pipeline.runner import Member, Runner

log = logging.getLogger(__name__)

STATUS_EVERY_S = 10.0
STATUS_COST_X = 20.0
"""The write period is at least this many times the last snapshot's cost (status <= 5% of the runner's time)."""
STALE_S = 120.0
"""A status file older than this (and not final) means its runner is gone or stuck."""
SMI_HUNG_S = 60.0
STARTUP_GRACE_S = 60.0   # no idle alerts before the runner's first launches
LOG_SILENT_S = 1800.0    # a running step whose log is older than this is reported (steps print progress every 60 s)
DISK_ALERT_FREE = 0.10
TAIL_BYTES = 8192
ROW_KINDS = frozenset({"eval", "native"})
_STAGE2 = re.compile(r"stage 2 step (\d+)/(\d+): .*?held-out KL ([0-9.]+) \(best ([0-9.]+) @ \d+\), ([0-9.]+)s/step")
_BEAT = re.compile(r"engine heartbeat (\S+): rows (\d+) \(([0-9.]+)/min, ([0-9.]+)/min overall\), "
                   r"decode ([0-9.]+) tok/s, mean width ([0-9.]+) of (\d+) slots, queued (\d+), up (\d+)s")
_ERROR_LINE = re.compile(r"(Error|Exception|error:|Killed|out of memory)")
_SHARD = re.compile(r"\.shard\d+\.jsonl$")


# ------------------------------------------------------------------------------------------------- step progress
class Progress:
    """Prints ``progress <label>: done/total items, rows/min, tok/s, eta`` every ``every_s`` while open (``total``
    may grow)."""

    def __init__(self, label: str, total: int, *, every_s: float = 60.0, enabled: bool = True) -> None:
        self.label, self.total, self.every_s, self.enabled = label, total, every_s, enabled
        self.rows = self.tokens = 0
        self.t0 = time.monotonic()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def add(self, rows: int = 1, tokens: int = 0) -> None:
        self.rows += rows
        self.tokens += tokens

    def line(self) -> str:
        dt = max(time.monotonic() - self.t0, 1e-9)
        rate = self.rows / dt
        eta = f", eta {_dur((self.total - self.rows) / rate)}" if rate > 0 and self.rows < self.total else ""
        return (f"progress {self.label}: {self.rows}/{self.total} items here in {_dur(dt)}, {60 * rate:.1f}/min, "
                f"{self.tokens / dt:.0f} tok/s{eta}")

    def _beat(self) -> None:
        while not self._stop.wait(self.every_s):
            print(self.line(), flush=True)

    def __enter__(self) -> Progress:
        if self.enabled:
            self._thread = threading.Thread(target=self._beat, name="kvt-progress", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            if self.rows:
                print(self.line(), flush=True)


def _dur(s: object) -> str:
    if not isinstance(s, int | float):
        return "-"
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


# ------------------------------------------------------------------------------------------------- incremental reads
class _Tail:
    """One RowLog read incrementally: first-pass item ids, each item's value (retry over first), ``too_long`` items."""

    def __init__(self, path: Path, rid_parts: int) -> None:
        self.path, self.rid_parts = path, rid_parts
        self.reset(None)

    def reset(self, ino: int | None) -> None:
        self.ino, self.off = ino, 0
        self.ids: set[str] = set()
        self.vals: dict[str, tuple[bool, float]] = {}
        self.long: set[str] = set()

    def update(self) -> None:
        try:
            st = os.stat(self.path)
        except OSError:
            return
        if st.st_ino != self.ino or st.st_size < self.off:
            self.reset(st.st_ino)
        if st.st_size == self.off:
            return
        with open(self.path, "rb") as f:
            f.seek(self.off)
            data = f.read()
        end = data.rfind(b"\n") + 1
        self.off += end
        for raw in data[:end].splitlines():
            with contextlib.suppress(ValueError, AttributeError, TypeError):
                self._row(json.loads(raw))

    def _row(self, r: Mapping[str, object]) -> None:
        rid = r.get("rid")
        if not isinstance(rid, str):
            return
        segs = rid.rsplit("|", self.rid_parts) if self.rid_parts else [rid]
        item, pass_ = segs[0], (segs[1] if len(segs) > 1 else "first")
        if pass_ == "first":
            self.ids.add(item)
        if r.get("finish") == "too_long":
            self.long.add(item)
        v = r.get("score") if r.get("score") is not None else r.get("correct")
        if v is not None and (pass_ == "retry" or item not in self.vals):
            self.vals[item] = (pass_ == "retry", float(v))   # type: ignore[arg-type]


def log_tail(path: Path | None, nbytes: int = TAIL_BYTES) -> str:
    """The last ``nbytes`` of a log ("" when unreadable)."""
    if path is None:
        return ""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - nbytes))
            return f.read().decode(errors="replace")
    except OSError:
        return ""


def _last_line(tail: str, *, error: bool = False) -> str | None:
    lines = [ln.split("\r")[-1].strip() for ln in tail.splitlines()]
    lines = [ln for ln in lines if ln]
    if error:
        lines = [ln for ln in lines if _ERROR_LINE.search(ln)] or lines
    return lines[-1][:240] if lines else None


def smi(fields: str, timeout: float = 10, what: str = "gpu") -> list[list[str]]:
    """``nvidia-smi --query-<what>=<fields>`` rows split on commas (no CUDA context); [] when unreadable."""
    try:
        out = subprocess.run(["nvidia-smi", f"--query-{what}={fields}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=timeout, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    n = fields.count(",") + 1
    return [parts for line in out.splitlines() if len(parts := [p.strip() for p in line.split(",")]) == n]


def gpu_use() -> list[dict[str, object]]:
    """Per-GPU memory and utilisation from ``nvidia-smi`` ([] without it)."""
    gpus = []
    for i, used, total, util in smi("index,memory.used,memory.total,utilization.gpu"):
        with contextlib.suppress(ValueError):
            gpus.append({"index": int(i), "mem_used_gb": round(float(used) / 1024, 1),
                         "mem_total_gb": round(float(total) / 1024, 1), "util": int(float(util))})
    return gpus


class _Smi:
    """:func:`gpu_use` on a daemon thread, at most one in flight: a hung ``nvidia-smi`` never blocks the runner."""

    def __init__(self) -> None:
        self.gpus: list[dict[str, object]] = []
        self.at: float | None = None
        self.started: float | None = None

    def poll(self, now: float) -> None:
        if self.started is None and (self.at is None or now - self.at >= STATUS_EVERY_S):
            self.started = now
            threading.Thread(target=self._run, name="kvt-smi", daemon=True).start()

    def _run(self) -> None:
        try:
            self.gpus = gpu_use()
            self.at = time.time()
        finally:
            self.started = None

    def hung_s(self, now: float) -> float | None:
        return None if self.started is None or now - self.started < SMI_HUNG_S else now - self.started


def disk_free(path: str | Path) -> dict[str, object] | None:
    try:
        u = shutil.disk_usage(path)
    except OSError:
        return None
    return {"path": str(path), "free_gb": round(u.free / 2**30, 1), "free_frac": round(u.free / max(u.total, 1), 3)}


def pid_alive(pid: object) -> bool:
    with contextlib.suppress(TypeError, ValueError):
        pid = int(pid)   # type: ignore[call-overload]  # old status files hold it as a string
    if not isinstance(pid, int) or pid <= 0:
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


def _group(args: Mapping[str, object]) -> tuple[str, str, str]:
    """(eval, model or pair, arm) of an eval / native / score node."""
    arm = str(args.get("arm"))
    if arm in ("native", "qonly"):
        backend = str(args.get("backend") or "hf")
        return str(args["eval"]), str(args.get("model")), arm + ("" if backend == "hf" else f"@{backend}")
    return str(args["eval"]), str(args.get("pair")), arm


def _family(rel: str) -> list[str]:
    """A result RowLog rel and every existing shard of it (readers union them)."""
    base = _SHARD.sub(".jsonl", rel)
    stem = Path(base).name.removesuffix(".jsonl")
    parent = Path(base).parent
    try:
        names = os.listdir(paths.hot(str(parent)))
    except (OSError, ValueError):
        return [base]
    return [base, *sorted(str(parent / n) for n in names if n.startswith(f"{stem}.shard") and _SHARD.search(n))]


# ------------------------------------------------------------------------------------------------- the runner side
class Monitor:
    """Builds and writes the runner's status (module doc); holds the incremental readers and rate observations."""

    def __init__(self) -> None:
        self.at = -float("inf")
        self.born: float | None = None
        self.every = STATUS_EVERY_S
        self.cost_s = 0.0
        self.smi = _Smi()
        self.tails: dict[str, _Tail] = {}
        self.rels: dict[str, tuple[str, ...]] = {}
        self.wanted: dict[str, frozenset[str] | None] = {}
        self.first: dict[tuple[str, int], tuple[float, float]] = {}
        self.slow: dict[str, tuple[float, list[dict[str, object]]]] = {}   # slow-path file -> (mtime, reports)
        self.backends: dict[int, dict[StepKey, list[tuple[str, str | None]]]] = {}   # id(dag) -> backend_notes

    def write(self, runner: Runner, *, force: bool = False, final: bool = False) -> dict[str, dict[str, object]]:
        """One ``status.json`` per pipeline of the runner (each its own DAG), at most every :attr:`every` s; returns
        the snapshots written (by pipeline; empty when not due)."""
        now = runner.clock()
        if not force and now - self.at < self.every:
            return {}
        self.at = now
        exc = sys.exc_info()[1] if final else None
        t0 = time.monotonic()
        from kvt.store import atomic

        out: dict[str, dict[str, object]] = {}
        for m in runner.members:
            try:
                snap = self.snapshot(runner, m, final=final, exc=exc)
                atomic.write_json_atomic(paths.hot(paths.run_status_rel(m.pipeline.name)), snap)
                out[m.pipeline.name] = snap
            except Exception as e:  # noqa: BLE001 - a status problem must never stop the runner
                log.warning("status.json of %s not written: %r", m.pipeline.name, e)
        self.cost_s = time.monotonic() - t0
        self.every = max(STATUS_EVERY_S, STATUS_COST_X * self.cost_s)
        return out

    # -- reads ----------------------------------------------------------------------------------------------------
    def tail(self, rel: str, rid_parts: int) -> _Tail:
        t = self.tails.get(rel)
        if t is None:
            t = self.tails[rel] = _Tail(paths.hot(rel), rid_parts)
        t.update()
        return t

    def ids(self, rels: Sequence[str]) -> set[str]:
        """First-pass item ids in ``rels`` and their shards."""
        return set().union(*(self.tail(f, 1).ids for r in rels for f in _family(r)))

    def outputs(self, node: Node, worth: bool) -> tuple[str, ...]:
        """The node's output rels, cached once known; ``worth`` = its inputs exist (else not resolved yet)."""
        k = str(node.key)
        if k not in self.rels and worth:
            try:
                got = tuple(node.outputs())
            except Exception:  # noqa: BLE001 - an unresolvable node shows no rows
                got = ()
            if got:
                self.rels[k] = got
        return self.rels.get(k, ())

    def node_wanted(self, node: Node) -> frozenset[str] | None:
        k = str(node.key)
        if k not in self.wanted:
            try:
                self.wanted[k] = frozenset(it.id for it in node.body().wanted())   # type: ignore[attr-defined]
            except Exception:  # noqa: BLE001 - no item list: the target n stands in
                self.wanted[k] = None
        return self.wanted[k]

    def rate(self, key: str, attempt: int, now: float, done: float, total: float | None) -> dict[str, object]:
        t0, d0 = self.first.setdefault((key, attempt), (now, done))
        if done <= d0 or now <= t0:
            return {}
        r = (done - d0) / (now - t0)
        out: dict[str, object] = {"rate_per_min": round(60 * r, 2)}
        if total is not None and total > done:
            out["eta_s"] = round((total - done) / r)
        return out

    # -- the snapshot ---------------------------------------------------------------------------------------------
    def snapshot(self, runner: Runner, member: Member | None = None, *, final: bool = False,
                 exc: BaseException | None = None) -> dict[str, object]:
        """The status of one pipeline of the runner (default: its first)."""
        now = time.time()
        self.smi.poll(now)
        m = runner.members[0] if member is None else member
        dag, led = m.dag, runner.ledger
        rows = {r["step_key"]: r for r in led.rows()}
        st = {k: str(rows.get(str(k), {}).get("status", "pending")) for k in dag.steps}
        counts: dict[str, int] = {}
        for s in st.values():
            counts[s] = counts.get(s, 0) + 1
        steps, busy = [], set()
        for k, n in dag.steps.items():
            r = rows.get(str(k), {})
            s = st[k]
            item: dict[str, object] = {"key": str(k), "kind": k.kind, "phase": n.phase, "label": n.label, "status": s,
                                       "attempt": r.get("attempt")}
            if s != "pending" or r.get("error"):
                started, fin, hb = r.get("started"), r.get("finished"), r.get("heartbeat")
                end = now if s == "running" else fin
                item.update({
                    "gpus": list(r.get("gpus") or ()), "pid": r.get("pid"), "error": r.get("error"),   # type: ignore[call-overload]
                    "log": r.get("log"),
                    "elapsed_s": round(end - started) if isinstance(started, float | int) and
                    isinstance(end, float | int) else None,
                    "heartbeat_age_s": round(now - hb, 1) if isinstance(hb, float | int) and s == "running" else None})
            if s == "running":
                busy.update(item["gpus"])   # type: ignore[arg-type]
                item.update(self.progress(n, r, now))
            elif s == "failed" and r.get("log"):
                item["last"] = _last_line(log_tail(paths.hot(str(r["log"]))), error=True)
            steps.append(item)
        snap: dict[str, object] = {
            "pipeline": m.pipeline.name, "pod": runner.pod, "time": now, "final": final,
            "runner_pid": os.getpid(), "runner_alive": not final, "stopping": runner.stopping(),
            "runner_exit": None if not final else {"error": None if exc is None else repr(exc)[:400]},
            "stale_after_s": runner.rules.stale_after_s, "total": len(dag.steps), "counts": counts,
            "gpus": {"total": runner.sched.gpus,
                     "busy": sorted(busy | {g for c in getattr(runner, "children", {}).values() for g in c.gpus}), "devices": dag.devices, "smi": self.smi.gpus,
                     "smi_age_s": None if self.smi.at is None else round(now - self.smi.at, 1)},
            "disk": {"hot": disk_free(paths.hot_root()), "shm": disk_free("/dev/shm")},
            "status_cost_s": round(self.cost_s, 3), "steps": steps, "table": self.table(dag, st)}
        done = frozenset(k for k, v in st.items() if v == "done")
        snap["needed_left"] = sorted(str(k) for k in runner._needed(done) if k in dag.steps)
        snap["alerts"] = self.alerts(runner, snap, st, now) + self.backend_alerts(dag, st)
        return snap

    def progress(self, node: Node, row: Mapping[str, object], now: float) -> dict[str, object]:
        """Rows done / total (eval, native, answers) or the stage-2 step (fit), a rate and ETA, the last log line."""
        k, attempt = str(node.key), int(row.get("attempt") or 0)   # type: ignore[call-overload]
        tail = log_tail(paths.hot(str(row["log"]))) if row.get("log") else ""
        out: dict[str, object] = {"last": _last_line(tail)}
        beats = list(_BEAT.finditer(tail))
        if beats:   # kvt.gen.base.Heartbeat
            b = beats[-1]
            out["decode"] = {"engine": b[1], "rows": int(b[2]), "rows_per_min": float(b[3]),
                             "overall_per_min": float(b[4]), "tok_s": float(b[5]), "width": float(b[6]),
                             "slots": int(b[7]), "queued": int(b[8]), "up_s": int(b[9])}
        with contextlib.suppress(Exception):
            if node.key.kind in ROW_KINDS:
                ids = self.ids(self.outputs(node, True))
                want = self.node_wanted(node)
                total = len(want) if want is not None else int(node.spec.args.get("n") or 0)   # type: ignore[call-overload]
                done = len(ids & want) if want is not None else len(ids)
                out.update({"rows_done": done, "rows_total": total, **self.rate(k, attempt, now, done, total)})
            elif node.key.kind == "answers":
                body = node.body()
                rel = paths.answers_rows_rel(body.recv.name, body.header.answers_key)   # type: ignore[attr-defined]
                done, total = len(self.tail(rel, 0).ids), len(body.rows)   # type: ignore[attr-defined]
                out.update({"rows_done": done, "rows_total": total, **self.rate(k, attempt, now, done, total)})
            elif node.key.kind == "fit":
                m = list(_STAGE2.finditer(tail))
                if m:
                    step, steps, kl, best, s_step = (int(m[-1][1]), int(m[-1][2]), float(m[-1][3]), float(m[-1][4]),
                                                     float(m[-1][5]))
                    out.update({"stage2_step": step, "stage2_steps": steps, "heldout_kl": kl, "best_kl": best,
                                "eta_s": round((steps - step) * s_step)})
        return out

    @staticmethod
    def _worth(dag: object, node: Node, st: Mapping[object, str]) -> bool:
        return st.get(node.key) != "pending" or all(st.get(d) == "done" for d in node.deps)

    def table(self, dag: object, st: Mapping[object, str]) -> list[dict[str, object]]:
        """One row per (eval, model or pair, arm): rows answered / n, mean score, per-phase state."""
        groups: dict[tuple[str, str, str], dict[str, object]] = {}
        for k, n in dag.steps.items():   # type: ignore[attr-defined]
            if k.kind not in ROW_KINDS and k.kind != "score":
                continue
            with contextlib.suppress(KeyError):
                g = groups.setdefault(_group(n.spec.args), {"n": 0, "rels": set(), "scores": set(), "phases": {}})
                rels = self.outputs(n, self._worth(dag, n, st))
                if k.kind == "score":
                    g["scores"].update(rels)   # type: ignore[attr-defined]
                else:
                    g["rels"].update(rels)   # type: ignore[attr-defined]
                    g["n"] = max(int(g["n"]), int(n.spec.args.get("n") or 0))   # type: ignore[call-overload]
                g["phases"].setdefault(n.phase or "-", []).append(st[k])   # type: ignore[attr-defined]
        out = []
        for (ev, who, arm), g in groups.items():
            fam = sorted({f for r in g["rels"] for f in _family(r)})   # type: ignore[attr-defined]
            ids: set[str] = set()
            long: set[str] = set()
            vals: dict[str, tuple[bool, float]] = {}
            for rel in fam:
                t = self.tail(rel, 1)
                ids |= t.ids
                long |= t.long
                if not g["scores"]:
                    vals.update({i: v for i, v in t.vals.items() if i not in vals or v[0]})
            for rel in sorted(g["scores"]):   # type: ignore[call-overload]
                vals.update(self.tail(rel, 2).vals)
            mean = sum(v for _, v in vals.values()) / len(vals) if vals else None
            out.append({"eval": ev, "who": who, "arm": arm, "rows": len(ids), "n": g["n"],
                        "mean": None if mean is None else round(mean, 4), "scored": len(vals),
                        "too_long": len(long),
                        "state": " ".join(f"{p}:{_agg(s)}" for p, s in g["phases"].items())})   # type: ignore[attr-defined]
        return out

    def alerts(self, runner: Runner, snap: Mapping[str, object], st: Mapping[object, str], now: float) -> list[str]:
        out = []
        steps = snap["steps"]
        for s in steps:   # type: ignore[attr-defined]
            if s["status"] == "failed":
                out.append(f"failed {s['key']} (attempt {s['attempt']}): {s.get('last') or s.get('error')}")
            hb = s.get("heartbeat_age_s")
            if s["status"] == "running" and hb is not None and hb > runner.rules.stale_after_s:
                out.append(f"stale heartbeat {hb:.0f}s: {s['key']}")
            if s["status"] == "running" and s.get("log"):   # a hung step keeps its heartbeat thread alive
                with contextlib.suppress(OSError):
                    silent = time.time() - paths.hot(str(s["log"])).stat().st_mtime
                    if silent > LOG_SILENT_S:
                        out.append(f"log silent {silent / 60:.0f} min (hung?): {s['key']}")
        done = frozenset(k for k, s in st.items() if s == "done")
        needed = runner._needed(done)
        pending = [k for k, s in st.items() if s in ("pending", "ready") and k in needed]
        self.born = now if self.born is None else self.born
        young = now - self.born < STARTUP_GRACE_S   # the first ticks run before the first launches
        if snap["final"] and pending:
            err = snap["runner_exit"]["error"]   # type: ignore[index]
            out.append(f"runner exited with {len(pending)} steps not done" + (f": {err}" if err else ""))
        elif snap["stopping"] and pending:
            out.append(f"runner stopping (no new launches) with {len(pending)} steps pending")
        elif pending and not runner.children and not getattr(runner, "switching", None) and not young:
            out.append(f"runner idle: nothing running, {len(pending)} steps pending")
        free = runner.sched.gpus - len({g for c in runner.children.values() for g in c.gpus})

        def narrowest(k: StepKey) -> int:   # a moldable fit can start at its narrowest layout
            res = runner._res(k)
            return min((x.gpus for x in res.layouts), default=res.gpus)

        waiting = [k for k in pending if all(st.get(d) == "done" for d in runner.dag.steps[k].deps)   # type: ignore[index]
                   and runner.not_before.get(k, 0) <= runner.clock() and 0 < narrowest(k) <= free]   # type: ignore[arg-type]
        if waiting and not young and not snap["final"] and not snap["stopping"]:
            out.append(f"{free} GPUs idle while {len(waiting)} ready steps wait (e.g. {waiting[0]})")
        out += sorted(set(getattr(runner, "server_waits", {}).values()))   # managed vLLM servers switching
        out += self.slow_alerts(steps)   # type: ignore[arg-type]
        out += decode_alerts(steps, runner.rules)   # type: ignore[arg-type]
        hung = self.smi.hung_s(now)
        if hung is not None:
            out.append(f"nvidia-smi has not answered for {_dur(hung)}")
        for name, d in snap["disk"].items():   # type: ignore[attr-defined]
            if d is not None and d["free_frac"] < DISK_ALERT_FREE:
                out.append(f"disk {name} {d['path']}: {d['free_gb']} GB free ({100 * d['free_frac']:.0f}%)")
        return out

    def backend_alerts(self, dag: Dag, st: Mapping[object, str]) -> list[str]:
        """One alert per hf backend that ``"fastest"`` would run on a vLLM server, over the steps not done."""
        from kvt.pipeline.dag import backend_notes

        if id(dag) not in self.backends:
            try:
                self.backends[id(dag)] = backend_notes(dag)
            except Exception as e:  # noqa: BLE001 - a status problem must never stop the runner
                log.warning("backend notes of %s: %r", dag.pipeline, e)
                self.backends[id(dag)] = {}
        left: dict[str, int] = {}
        for k, notes in self.backends[id(dag)].items():
            if st.get(k) != "done":
                for _, note in notes:
                    if note is not None:
                        left[note] = left.get(note, 0) + 1
        return [f"slower backend: {x} ({c} steps not done)" for x, c in sorted(left.items())]

    def slow_alerts(self, steps: Sequence[Mapping[str, object]]) -> list[str]:
        """One alert per slow path (``kvt.slow``) any step of this pipeline took, with how many steps took it; marks
        each such step ``slow`` (the SLOW badge)."""
        from kvt import slow

        seen: dict[tuple[str, str], list[str]] = {}
        tag: dict[tuple[str, str], str] = {}
        for s in steps:
            if not s.get("log"):
                continue
            path = paths.hot(paths.run_slow_rel(str(s["log"])))
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            if self.slow.get(str(path), (None,))[0] != mtime:
                self.slow[str(path)] = (mtime, slow.read(path))
            reports = self.slow[str(path)][1]
            if reports:
                s["slow"] = len(reports)   # type: ignore[index]
            for r in reports:
                k = (str(r.get("what")), str(r.get("why")))
                seen.setdefault(k, []).append(str(s["key"]))
                tag[k] = "refused" if r.get("allowed") is False else "allowed" if r.get("hot") else "cold"
        return [f"slow path {what}: {why} [{tag[(what, why)]}] "
                f"({len(keys)} step{'s' if len(keys) > 1 else ''}, e.g. {keys[0]})"
                for (what, why), keys in sorted(seen.items())]


def decode_alerts(steps: Sequence[Mapping[str, object]], rules: RunnerRules) -> list[str]:
    """Running steps whose last engine heartbeat decodes one row at a time while rows wait, or whose rows/min since
    its start stays below ``rules.decode_floor_rows_per_min``."""
    out = []
    for s in steps:
        d = s.get("decode")
        if s.get("status") != "running" or not isinstance(d, Mapping) or not d.get("queued"):
            continue
        if float(d["width"]) < 1.5:
            out.append(f"decode width {d['width']} of {d['slots']} slots while {d['queued']} rows queued: {s['key']}")
        floor = rules.decode_floor_rows_per_min
        if floor > 0 and int(d["up_s"]) >= rules.decode_floor_after_s and float(d["overall_per_min"]) < floor:
            out.append(f"decode {d['overall_per_min']} rows/min < floor {floor} after {_dur(int(d['up_s']))} "
                       f"({d['queued']} queued, {d['tok_s']} tok/s, {d['engine']}): {s['key']}")
    return out


def _agg(states: Sequence[str]) -> str:
    for s in ("failed", "running", "paused", "blocked"):
        if s in states:
            return s
    return "done" if all(s == "done" for s in states) else "pending"


# ------------------------------------------------------------------------------------------------- readers
def read(pipeline: str) -> tuple[dict[str, object] | None, str]:
    """(status.json of ``pipeline`` from hot, else durable; where it came from)."""
    rel = paths.run_status_rel(pipeline)
    for where, root in (("hot", paths.hot), ("durable", paths.durable)):
        with contextlib.suppress(paths.RootNotSet, OSError, ValueError):
            return json.loads(root(rel).read_text(encoding="utf-8")), where
    return None, ""


def checked(snap: dict[str, object], where: str, now: float | None = None,
            pid_ok: bool | None = None) -> dict[str, object]:
    """``snap`` with the reader's view: its age, whether the runner is alive (``pid_ok``: checked on its pod) and the
    alerts that follow."""
    now = time.time() if now is None else now
    age = now - float(snap.get("time") or 0)   # type: ignore[arg-type]
    alerts = list(snap.get("alerts") or [])   # type: ignore[call-overload]
    final = bool(snap.get("final"))
    alive = bool(snap.get("runner_alive")) and not final
    if pid_ok is None and snap.get("pod") == paths.pod_id():
        pid_ok = pid_alive(snap.get("runner_pid"))
    if alive and pid_ok is False:
        alive = False
        alerts.insert(0, f"runner pid {snap.get('runner_pid')} is gone (no exit recorded)")
    elif alive and age > STALE_S:
        alive = bool(pid_ok)
        alerts.insert(0, f"status is {_dur(age)} old: runner {'stuck' if pid_ok else 'gone'}?")
    counts = snap.get("counts") or {}
    if not alive and not final and any(counts.get(s) for s in ("pending", "running")):   # type: ignore[attr-defined]
        alerts.append("runner not running with steps not done")
    return {**snap, "runner_alive": alive, "age_s": round(age, 1), "source": where, "alerts": alerts}


# ------------------------------------------------------------------------------------------------- the human view
_MARK = {"running": "*", "failed": "!", "paused": "!", "blocked": "!", "pending": "~", "done": ""}


def _column(who: str, arm: str, pairs: int) -> str:
    """Grid column of a table row: ``map:x`` (``pair map:x`` with several pairs) or ``native <model>``."""
    kind = arm.split("@")[0]
    if kind in ("native", "qonly"):
        return f"{kind} {who}"
    return arm if pairs <= 1 else f"{who} {arm}"


def _table_of_steps(steps: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """A state-only table from step labels (for status files without a table)."""
    out = []
    for s in steps:
        bits = str(s.get("label") or "").split()
        if s.get("kind") not in ROW_KINDS or len(bits) < 3:
            continue
        arm, ev = bits[1], bits[2]
        n = next((int(b[2:]) for b in bits if b.startswith("n=") and b[2:].isdigit()), 0)
        kind, _, who = arm.partition(":")
        if kind in ("native", "qonly"):
            arm, who = kind, who.split("@")[0]
        out.append({"eval": ev, "who": who if kind in ("native", "qonly") else "", "arm": arm, "rows": None, "n": n,
                    "mean": None, "scored": 0, "state": f"{s.get('phase')}:{s.get('status')}"})
    return out


def _cell_state(state: str) -> str:
    phases = [p.rpartition(":")[2] for p in state.split()]
    return _agg(phases) if phases else "pending"


def grid(table: Sequence[Mapping[str, object]]) -> list[str]:
    """The eval x arm grid: rows = evals, columns = arms, cells ``n/N mean`` + a state mark."""
    if not table:
        return []
    pairs = len({str(r["who"]) for r in table if str(r["arm"]).split("@")[0] not in ("native", "qonly")})
    cells: dict[tuple[str, str], str] = {}
    cols: list[str] = []
    for r in sorted(table, key=lambda r: (str(r["arm"]).split("@")[0] in ("native", "qonly"), str(r["who"]),
                                          str(r["arm"]))):
        col = _column(str(r["who"]), str(r["arm"]), pairs)
        if col not in cols:
            cols.append(col)
        state = _cell_state(str(r.get("state") or ""))
        mean = "" if r.get("mean") is None else f" {float(r['mean']):.3f}"   # type: ignore[arg-type]
        long = f" ({r['too_long']} too long)" if r.get("too_long") else ""   # rows, never scored
        cell = state if r.get("rows") is None else f"{r['rows']}/{r['n']}{mean}{_MARK.get(state, '?')}{long}"
        key = (str(r["eval"]), col)
        if key not in cells or (r.get("rows") or 0) > 0:
            cells[key] = cell
    evals = sorted({e for e, _ in cells})
    w0 = max(len("eval"), *(len(e) for e in evals))
    ws = [max(len(c), *(len(cells.get((e, c), "")) for e in evals)) for c in cols]
    out = ["  " + "eval".ljust(w0) + "".join(f"  {c:>{w}}" for c, w in zip(cols, ws, strict=True))]
    for e in evals:
        out.append("  " + e.ljust(w0) + "".join(f"  {cells.get((e, c), '.'):>{w}}"
                                                for c, w in zip(cols, ws, strict=True)))
    return out


def _bar(done: float, total: float, width: int = 12) -> str:
    k = 0 if total <= 0 else min(width, round(width * done / total))
    return "[" + "#" * k + "." * (width - k) + "]"


def _step_line(s: Mapping[str, object], label_w: int) -> str:
    label = ("SLOW " if s.get("slow") else "") + str(s.get("label") or s["key"])
    gpus = ",".join(str(g) for g in s.get("gpus") or []) or "-"   # type: ignore[attr-defined]
    tail = ("" if s.get("elapsed_s") is None else f"{_dur(s['elapsed_s'])}, ") + f"gpu {gpus}"
    if int(s.get("attempt") or 0) > 1:   # type: ignore[call-overload]
        tail += f", attempt {s['attempt']}"
    if s.get("rows_total"):
        d, t = int(s["rows_done"]), int(s["rows_total"])   # type: ignore[call-overload]
        rate = f"  {s['rate_per_min']}/min" if s.get("rate_per_min") is not None else ""
        prog = f"{_bar(d, t)} {d:>4}/{t:<4}{rate}  eta {_dur(s.get('eta_s'))}"
    elif s.get("stage2_step") is not None:
        d, t = int(s["stage2_step"]), int(s["stage2_steps"])   # type: ignore[call-overload]
        prog = (f"{_bar(d, t)} step {d}/{t}  KL {s['heldout_kl']:.4f} (best {s.get('best_kl', '-')})  "
                f"eta {_dur(s.get('eta_s'))}")
    else:
        prog = "| " + str(s.get("last") or "-")[:100]
    return f"  {label[:label_w]:<{label_w}}  {prog}  ({tail})"


LEGEND = "* running  ! failed  ~ not done"


def lines(snap: Mapping[str, object], *, title: str | None = None, table: bool = True,
          legend: bool = True) -> list[str]:
    """The human view of a checked status: header, running steps, failures, the eval x arm grid (its mark legend
    unless ``legend`` is False), alerts."""
    counts: Mapping[str, int] = snap.get("counts") or {}   # type: ignore[assignment]
    total = snap.get("total") or sum(counts.values())
    runner = f"runner alive (pid {snap.get('runner_pid')})" if snap.get("runner_alive") else \
        "runner exited" if snap.get("final") else "runner NOT running"
    rest = ", ".join(f"{v} {k}" for k, v in sorted(counts.items()) if k != "done" and v)
    head = f"{title or snap.get('pipeline')} on {snap.get('pod')}: {counts.get('done', 0)}/{total} done"
    out = [f"{head}{', ' + rest if rest else ''} | {runner} | updated {_dur(snap.get('age_s'))} ago"]
    gpus: Mapping[str, object] = snap.get("gpus") or {}   # type: ignore[assignment]
    smi: Sequence[Mapping[str, object]] = gpus.get("smi") or []   # type: ignore[assignment]
    disk: Mapping[str, Mapping[str, object] | None] = snap.get("disk") or {}   # type: ignore[assignment]
    res = []
    if smi:
        res.append("GPU " + "  ".join(f"{g['index']}:{g['util']:>3}% {float(g['mem_used_gb']):.0f}/"   # type: ignore[arg-type]
                                      f"{float(g['mem_total_gb']):.0f}G" for g in smi))   # type: ignore[arg-type]
    elif gpus.get("busy") is not None:
        res.append(f"GPUs busy {','.join(str(g) for g in gpus['busy']) or 'none'} of {gpus.get('total')}")   # type: ignore[attr-defined]
    if disk:
        res.append("disk " + ", ".join(f"{k} {d['free_gb']}G free ({100 * float(d['free_frac']):.0f}%)"   # type: ignore[arg-type]
                                       for k, d in disk.items() if d))
    if res:
        out.append("  " + " | ".join(res))
    steps: Sequence[Mapping[str, object]] = snap.get("steps") or []   # type: ignore[assignment]
    running = [s for s in steps if s["status"] == "running"]
    if running:
        w = min(60, max(len(str(s.get("label") or s["key"])) for s in running))
        out.append("running")
        out += [_step_line(s, w) for s in running]
    bad = [s for s in steps if s["status"] in ("failed", "paused", "blocked")]
    if bad:
        out.append("failed / paused")
        out += [f"  {s['status']:<7} {s.get('label') or s['key']} (attempt {s.get('attempt')}): "
                f"{str(s.get('last') or s.get('error') or '')[:160]}" for s in bad]
    rows: Sequence[Mapping[str, object]] | None = snap.get("table")   # type: ignore[assignment]
    if table:
        g = grid(rows if rows is not None else _table_of_steps(steps))
        if g:
            key = f"; {LEGEND}" if legend else ""
            out.append(f"evals  (rows/n mean{key})" if rows is not None else f"evals  (state only: old status file{key})")
            out += g
    alerts: Sequence[str] = snap.get("alerts") or []   # type: ignore[assignment]
    out += [f"ALERT {a}" for a in alerts]
    return out


def plot_anchors(pipeline: str, where: str) -> list[str]:
    """The sanity-anchor lines of ``pipeline``'s drawn plots (their JSON ``anchors``; ``where`` = hot / durable)."""
    root = {"hot": paths.hot, "durable": paths.durable}.get(where)
    out: list[str] = []
    with contextlib.suppress(paths.RootNotSet, OSError):
        for f in sorted(root(paths.run_rel(pipeline)).joinpath("plots").glob("*.json")) if root else ():
            with contextlib.suppress(OSError, ValueError):
                out += [f"plot {f.stem}: {a}" for a in json.loads(f.read_text(encoding="utf-8")).get("anchors") or ()]
    return out


def show(pipeline: Path | str, *, as_json: bool) -> int:
    """``kvt status P [--json]``: print ``runs/<p>/status.json`` (pipeline = the TOML's stem); 1 when there is none."""
    name = Path(pipeline).stem
    snap, where = read(name)
    if snap is None:
        print(f"kvt status: no runs/{name}/status.json on hot or durable (no runner has written one)",
              file=sys.stderr)
        return 1
    snap = checked(snap, where)
    snap["alerts"] = [*snap["alerts"], *plot_anchors(name, where)]   # type: ignore[misc]
    if as_json:
        print(json.dumps(snap, sort_keys=True))
        return 0
    print("\n".join(lines(snap, legend=False)))
    print(f"(marks: {LEGEND})", file=sys.stderr)   # on stderr: a grep for "failed" on stdout sees real failures only
    return 0
