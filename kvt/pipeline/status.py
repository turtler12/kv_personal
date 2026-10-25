"""``runs/<p>/status.json``: the runner's view of every step (:class:`Monitor`), read by ``kvt status`` (:func:`show`).

The runner writes it every :data:`STATUS_EVERY_S` from what it already holds (ledger rows, its DAG's nodes): every
planned step with state, attempt, elapsed time, GPUs, error and log; for running steps progress (eval / native /
answers: rows of the step's RowLog; fit: the last stage-2 line of its log) with a rate-based ETA; per-GPU memory and
utilisation (``nvidia-smi``, no CUDA context); free disk; an eval x arm table; and alerts. RowLogs are read
incrementally (each byte parsed once per runner). ``kvt status`` only reads the file: no DAG build, no config load.
"""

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
    from kvt.pipeline.dag import Node
    from kvt.pipeline.runner import Runner

log = logging.getLogger(__name__)

STATUS_EVERY_S = 10.0
STALE_S = 120.0
"""A status file older than this (and not final) means its runner is gone."""
DISK_ALERT_FREE = 0.10
TAIL_BYTES = 8192
ROW_KINDS = frozenset({"eval", "native"})
_STAGE2 = re.compile(r"stage 2 step (\d+)/(\d+).*?held-out KL ([0-9.]+)")
_ERROR_LINE = re.compile(r"(Error|Exception|error:|Killed|out of memory)")


# ------------------------------------------------------------------------------------------------- step progress
class Progress:
    """Prints ``progress <label>: done/total rows, rows/min, tok/s, eta`` every ``every_s`` while open (``total``
    may grow while open)."""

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
        return (f"progress {self.label}: {self.rows}/{self.total} rows in {_dur(dt)}, {60 * rate:.1f} rows/min, "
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


def _dur(s: float | None) -> str:
    if s is None:
        return "-"
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


# ------------------------------------------------------------------------------------------------- incremental reads
class _Tail:
    """One RowLog read incrementally: first-pass item ids and each item's value (retry over first)."""

    def __init__(self, path: Path, rid_parts: int) -> None:
        self.path, self.rid_parts = path, rid_parts
        self.reset(None)

    def reset(self, ino: int | None) -> None:
        self.ino, self.off = ino, 0
        self.ids: set[str] = set()
        self.vals: dict[str, tuple[bool, float]] = {}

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
        v = r.get("score") if r.get("score") is not None else r.get("correct")
        if v is not None and (pass_ == "retry" or item not in self.vals):
            self.vals[item] = (pass_ == "retry", float(v))   # type: ignore[arg-type]


def _log_tail(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - TAIL_BYTES))
            return f.read().decode(errors="replace")
    except OSError:
        return ""


def _last_line(tail: str, *, error: bool = False) -> str | None:
    lines = [ln.split("\r")[-1].strip() for ln in tail.splitlines()]
    lines = [ln for ln in lines if ln]
    if error:
        lines = [ln for ln in lines if _ERROR_LINE.search(ln)] or lines
    return lines[-1][:240] if lines else None


def gpu_use() -> list[dict[str, object]]:
    """Per-GPU memory and utilisation from ``nvidia-smi`` ([] without it)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                             check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.splitlines():
        with contextlib.suppress(ValueError):
            i, used, total, util = (x.strip() for x in line.split(","))
            gpus.append({"index": int(i), "mem_used_gb": round(float(used) / 1024, 1),
                         "mem_total_gb": round(float(total) / 1024, 1), "util": int(float(util))})
    return gpus


def disk_free(path: str | Path) -> dict[str, object] | None:
    try:
        u = shutil.disk_usage(path)
    except OSError:
        return None
    return {"path": str(path), "free_gb": round(u.free / 2**30, 1), "free_frac": round(u.free / max(u.total, 1), 3)}


def pid_alive(pid: object) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _group(args: Mapping[str, object]) -> tuple[str, str, str]:
    """(eval, model or pair, arm) of an eval / native / score node."""
    arm = str(args.get("arm"))
    if arm in ("native", "qonly"):
        backend = str(args.get("backend") or "hf")
        return str(args["eval"]), str(args.get("model")), arm + ("" if backend == "hf" else f"@{backend}")
    return str(args["eval"]), str(args.get("pair")), arm


# ------------------------------------------------------------------------------------------------- the runner side
class Monitor:
    """Builds and writes the runner's status (module doc); holds the incremental readers and rate observations."""

    def __init__(self) -> None:
        self.at = -float("inf")
        self.tails: dict[str, _Tail] = {}
        self.rels: dict[str, tuple[str, ...]] = {}
        self.wanted: dict[str, frozenset[str] | None] = {}
        self.first: dict[tuple[str, int], tuple[float, float]] = {}

    def write(self, runner: Runner, *, force: bool = False, final: bool = False) -> None:
        now = runner.clock()
        if not force and now - self.at < STATUS_EVERY_S:
            return
        self.at = now
        exc = sys.exc_info()[1] if final else None
        try:
            from kvt.store import atomic

            atomic.write_json_atomic(paths.hot(paths.run_status_rel(runner.pipeline.name)),
                                     self.snapshot(runner, final=final, exc=exc))
        except Exception as e:  # noqa: BLE001 - a status problem must never stop the runner
            log.warning("status.json not written: %r", e)

    # -- reads ----------------------------------------------------------------------------------------------------
    def tail(self, rel: str, rid_parts: int) -> _Tail:
        t = self.tails.get(rel)
        if t is None:
            t = self.tails[rel] = _Tail(paths.hot(rel), rid_parts)
        t.update()
        return t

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
    def snapshot(self, runner: Runner, *, final: bool = False, exc: BaseException | None = None) -> dict[str, object]:
        now = time.time()
        dag, led = runner.dag, runner.ledger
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
                item.update(self.progress(runner, n, r, now, st))
            elif s == "failed" and r.get("log"):
                item["last"] = _last_line(_log_tail(paths.hot(str(r["log"]))), error=True)
            steps.append(item)
        snap: dict[str, object] = {
            "pipeline": runner.pipeline.name, "pod": runner.pod, "time": now, "final": final,
            "runner_pid": os.getpid(), "runner_alive": not final, "stopping": runner.stopping(),
            "runner_exit": None if not final else {"error": None if exc is None else repr(exc)[:400]},
            "stale_after_s": runner.rules.stale_after_s, "total": len(dag.steps), "counts": counts,
            "gpus": {"total": runner.sched.gpus, "busy": sorted(busy), "devices": dag.devices, "smi": gpu_use()},
            "disk": {"hot": disk_free(paths.hot_root()), "shm": disk_free("/dev/shm")},
            "steps": steps, "table": self.table(dag, st)}
        snap["alerts"] = self.alerts(runner, snap, st, now)
        return snap

    def progress(self, runner: Runner, node: Node, row: Mapping[str, object], now: float,
                 st: Mapping[object, str]) -> dict[str, object]:
        """Rows done / total (eval, native, answers) or the stage-2 step (fit), a rate and ETA, the last log line."""
        k, attempt = str(node.key), int(row.get("attempt") or 0)   # type: ignore[call-overload]
        tail = _log_tail(paths.hot(str(row["log"]))) if row.get("log") else ""
        out: dict[str, object] = {"last": _last_line(tail)}
        with contextlib.suppress(Exception):
            if node.key.kind in ROW_KINDS:
                rels = self.group_rels(runner.dag, node, st)
                ids = set().union(*(self.tail(r, 1).ids for r in rels)) if rels else set()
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
                    step, steps, kl = int(m[-1][1]), int(m[-1][2]), float(m[-1][3])
                    out.update({"stage2_step": step, "stage2_steps": steps, "heldout_kl": kl,
                                **self.rate(k, attempt, now, step, steps)})
        return out

    def group_rels(self, dag: object, node: Node, st: Mapping[object, str]) -> list[str]:
        """Result rels of every eval / native node writing the same result file as ``node`` (base + shards)."""
        want = (node.key.kind, node.spec.out)
        return [r for k, n in dag.steps.items()   # type: ignore[attr-defined]
                if (k.kind, n.spec.out) == want for r in self.outputs(n, self._worth(dag, n, st))]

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
            ids: set[str] = set()
            vals: dict[str, tuple[bool, float]] = {}
            for rel in sorted(g["rels"]):   # type: ignore[call-overload]
                t = self.tail(rel, 1)
                ids |= t.ids
                if not g["scores"]:
                    vals.update({i: v for i, v in t.vals.items() if i not in vals or v[0]})
            for rel in sorted(g["scores"]):   # type: ignore[call-overload]
                vals.update(self.tail(rel, 2).vals)
            mean = sum(v for _, v in vals.values()) / len(vals) if vals else None
            out.append({"eval": ev, "who": who, "arm": arm, "rows": len(ids), "n": g["n"],
                        "mean": None if mean is None else round(mean, 4), "scored": len(vals),
                        "state": " ".join(f"{p}:{_agg(s)}" for p, s in g["phases"].items())})   # type: ignore[attr-defined]
        return out

    @staticmethod
    def alerts(runner: Runner, snap: Mapping[str, object], st: Mapping[object, str], now: float) -> list[str]:
        out = []
        steps = snap["steps"]
        for s in steps:   # type: ignore[attr-defined]
            if s["status"] == "failed":
                out.append(f"failed {s['key']} (attempt {s['attempt']}): {s.get('last') or s.get('error')}")
            hb = s.get("heartbeat_age_s")
            if s["status"] == "running" and hb is not None and hb > runner.rules.stale_after_s:
                out.append(f"stale heartbeat {hb:.0f}s: {s['key']}")
        pending = [k for k, s in st.items() if s in ("pending", "ready")]
        if snap["final"] and pending:
            err = snap["runner_exit"]["error"]   # type: ignore[index]
            out.append(f"runner exited with {len(pending)} steps not done" + (f": {err}" if err else ""))
        elif snap["stopping"] and pending:
            out.append(f"runner stopping (no new launches) with {len(pending)} steps pending")
        elif pending and not runner.children:
            out.append(f"runner idle: nothing running, {len(pending)} steps pending")
        free = runner.sched.gpus - len(snap["gpus"]["busy"])   # type: ignore[index]
        waiting = [k for k in pending if all(st.get(d) == "done" for d in runner.dag.steps[k].deps)   # type: ignore[index]
                   and runner.not_before.get(k, 0) <= runner.clock()
                   and 0 < runner.dag.steps[k].res.gpus <= free]   # type: ignore[index]
        if waiting and not snap["final"] and not snap["stopping"]:
            out.append(f"{free} GPUs idle while {len(waiting)} ready steps wait (e.g. {waiting[0]})")
        for name, d in snap["disk"].items():   # type: ignore[attr-defined]
            if d is not None and d["free_frac"] < DISK_ALERT_FREE:
                out.append(f"disk {name} {d['path']}: {d['free_gb']} GB free ({100 * d['free_frac']:.0f}%)")
        return out


def _agg(states: Sequence[str]) -> str:
    for s in ("failed", "running", "paused", "blocked"):
        if s in states:
            return s
    return "done" if all(s == "done" for s in states) else "pending"


# ------------------------------------------------------------------------------------------------- kvt status
def read(pipeline: str) -> tuple[dict[str, object] | None, str]:
    """(status.json of ``pipeline`` from hot, else durable; where it came from)."""
    rel = paths.run_status_rel(pipeline)
    for where, root in (("hot", paths.hot), ("durable", paths.durable)):
        with contextlib.suppress(paths.RootNotSet, OSError, ValueError):
            return json.loads(root(rel).read_text(encoding="utf-8")), where
    return None, ""


def checked(snap: dict[str, object], where: str, now: float | None = None) -> dict[str, object]:
    """``snap`` with the reader's view: its age, whether the runner is still alive, and the alerts that follow."""
    now = time.time() if now is None else now
    age = now - float(snap.get("time") or 0)   # type: ignore[arg-type]
    alerts = list(snap.get("alerts") or [])   # type: ignore[call-overload]
    alive = bool(snap.get("runner_alive"))
    if alive and snap.get("pod") == paths.pod_id() and not pid_alive(snap.get("runner_pid")):
        alive = False
        alerts.insert(0, f"runner pid {snap.get('runner_pid')} is gone (no exit recorded)")
    elif alive and age > STALE_S:
        alive = False
        alerts.insert(0, f"status is {_dur(age)} old: runner gone?")
    counts = snap.get("counts") or {}
    if not alive and not snap.get("final") and any(counts.get(s) for s in ("pending", "running")):   # type: ignore[attr-defined]
        alerts.append("runner not running with steps not done")
    return {**snap, "runner_alive": alive, "age_s": round(age, 1), "source": where, "alerts": alerts}


def lines(snap: Mapping[str, object]) -> list[str]:
    """The human view of a checked status."""
    counts: Mapping[str, int] = snap.get("counts") or {}   # type: ignore[assignment]
    total = snap.get("total") or sum(counts.values())
    runner = f"runner alive (pid {snap.get('runner_pid')})" if snap.get("runner_alive") else \
        "runner exited" if snap.get("final") else "runner NOT running"
    out = [f"{snap.get('pipeline')} on {snap.get('pod')}: {counts.get('done', 0)}/{total} done, {runner}, "
           f"status {_dur(float(snap.get('age_s') or 0))} old ({snap.get('source')})",   # type: ignore[arg-type]
           "  " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items()))]
    gpus = snap.get("gpus") or {}
    smi = gpus.get("smi") or []   # type: ignore[attr-defined]
    disk = snap.get("disk") or {}
    if smi:
        out.append("  GPU " + "  ".join(f"{g['index']}:{g['util']}% {g['mem_used_gb']:.0f}/{g['mem_total_gb']:.0f}G"
                                        for g in smi))
    out.append("  disk " + "  ".join(f"{k} {d['free_gb']}G free ({100 * d['free_frac']:.0f}%)"
                                     for k, d in disk.items() if d))   # type: ignore[attr-defined]
    steps: Sequence[Mapping[str, object]] = snap.get("steps") or []   # type: ignore[assignment]
    running = [s for s in steps if s["status"] == "running"]
    if running:
        out.append("running:")
        out += [f"  {_step_line(s)}" for s in running]
    bad = [s for s in steps if s["status"] in ("failed", "paused")]
    if bad:
        out.append("failed / paused:")
        out += [f"  {s['status']} {s['key']} attempt {s['attempt']}: {s.get('last') or s.get('error')}  log "
                f"{s.get('log')}" for s in bad]
    table: Sequence[Mapping[str, object]] = snap.get("table") or []   # type: ignore[assignment]
    if table:
        w = [max(len(str(r[c])) for r in table) for c in ("eval", "who", "arm")]
        out.append("evals:")
        for r in sorted(table, key=lambda r: (str(r["eval"]), str(r["who"]), str(r["arm"]))):
            mean = "-" if r["mean"] is None else f"{r['mean']:.3f} ({r['scored']})"
            out.append(f"  {r['eval']:{w[0]}}  {r['who']:{w[1]}}  {r['arm']:{w[2]}}  {r['rows']:>4}/{r['n']:<4}  "
                       f"{mean:>12}  {r['state']}")
    alerts: Sequence[str] = snap.get("alerts") or []   # type: ignore[assignment]
    out += [f"ALERT {a}" for a in alerts]
    return out


def _step_line(s: Mapping[str, object]) -> str:
    bits = [str(s["key"]), f"gpus={s.get('gpus')}", _dur(s.get("elapsed_s"))]   # type: ignore[arg-type]
    if s.get("rows_total") is not None:
        bits.append(f"rows {s['rows_done']}/{s['rows_total']}")
    if s.get("stage2_step") is not None:
        bits.append(f"stage-2 {s['stage2_step']}/{s['stage2_steps']} KL {s['heldout_kl']}")
    if s.get("rate_per_min") is not None:
        bits.append(f"{s['rate_per_min']}/min eta {_dur(s.get('eta_s'))}")   # type: ignore[arg-type]
    if s.get("attempt") and int(s["attempt"]) > 1:   # type: ignore[call-overload]
        bits.append(f"attempt {s['attempt']}")
    line = "  ".join(bits)
    return line if not s.get("last") else f"{line}\n      | {s['last']}"


def show(pipeline: Path | str, *, as_json: bool) -> int:
    """``kvt status P [--json]``: print ``runs/<p>/status.json`` (pipeline = the TOML's stem); 1 when there is none."""
    name = Path(pipeline).stem
    snap, where = read(name)
    if snap is None:
        print(f"kvt status: no runs/{name}/status.json on hot or durable (no runner has written one)",
              file=sys.stderr)
        return 1
    snap = checked(snap, where)
    print(json.dumps(snap, sort_keys=True) if as_json else "\n".join(lines(snap)))
    return 0
