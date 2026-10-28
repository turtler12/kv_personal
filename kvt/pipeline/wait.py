"""``kvt wait P [--until done|<step glob>]``: block until the pipeline (or the matching steps) is done; exit non-zero
at once when a step fails, the runner is dead or exited, or nothing progressed for ``--stall`` minutes.

Reads ``runs/<p>/status.json`` and follows ``runs/<p>/events.<pod>.jsonl`` (printing step events as they land); on a
failure prints the failing step's log tail. Exit codes: :data:`EXIT_DONE` ... :data:`EXIT_TIMEOUT`."""

from __future__ import annotations

import fnmatch
import json
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from kvt import paths
from kvt.pipeline import status as S

EXIT_DONE, EXIT_FAILED, EXIT_USAGE, EXIT_DEAD, EXIT_STALL, EXIT_TIMEOUT = 0, 1, 2, 3, 4, 124
POLL_S = 5.0
STALL_S = 1200.0
REPORT_S = 300.0
TAIL_LINES = 40
SHOWN = frozenset({"start", "done", "fail", "retry", "pause", "oom_widen", "requeue", "runner_start", "runner_stop",
                   "runner_exit", "writer_lost"})
"""Events printed as they land (pushes, molds, alerts etc. are not; alerts print from the status)."""
QUIET = frozenset({"alert"})
"""Events that do not count as progress."""
FAILED = ("failed",)


def runner_pid() -> int | None:
    """The live runner's pid: the runner lock file's (read only, never takes the lock), else the lease's (``kvt up``
    writes it while the runner still plans); None when neither is a live kvt process."""
    from kvt.pipeline import lease

    held = lease.read() or {}
    for read in (lambda: paths.ledger_path().with_name("runner.lock").read_text().strip(), lambda: held.get("pid")):
        try:
            pid = int(read())   # type: ignore[call-overload]
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
        except (OSError, ValueError, TypeError):
            continue
        if S.pid_alive(pid) and b"kvt" in cmd:
            return pid
    return None


def runs_it(pid: int, stem: str) -> bool:
    """Whether the live runner ``pid`` runs pipeline ``stem``, by the lease's pipelines (True when the lease is not
    that runner's: it may still be planning ``stem``)."""
    from kvt.pipeline import lease

    held = lease.read() or {}
    return held.get("pid") != pid or stem in (held.get("pipelines") or ())   # type: ignore[operator]


def runner_log(stem: str) -> Path | None:
    """The newest ``<hot>/_hot/runner-*.log`` naming the pipeline."""
    logs = [p for p in paths.hot_only().glob("runner-*.log") if stem in p.stem[len("runner-"):].split("+")]
    return max(logs, key=lambda p: p.stat().st_mtime, default=None)


def tail_lines(path: Path | None, n: int = TAIL_LINES) -> list[str]:
    return [ln.split("\r")[-1] for ln in S.log_tail(path, 65536).splitlines()][-n:]


def mtime(path: Path | None) -> float | None:
    try:
        return None if path is None else path.stat().st_mtime
    except OSError:
        return None


def matches(step: Mapping[str, object], glob: str) -> bool:
    return any(fnmatch.fnmatchcase(str(step.get(f) or ""), glob) for f in ("key", "label"))


class Events:
    """Incremental reader of one events file (lines appended since the last read)."""

    def __init__(self, path: Path) -> None:
        self.path, self.pos, self.buf = path, 0, b""
        self.last_ts: float | None = None

    def skip_existing(self) -> None:
        self.pos = mtime(self.path) is not None and self.path.stat().st_size or 0

    def read(self) -> list[dict[str, object]]:
        try:
            with open(self.path, "rb") as f:
                f.seek(self.pos)
                data = f.read()
        except OSError:
            return []
        self.pos += len(data)
        *lines, self.buf = (self.buf + data).split(b"\n")
        out = []
        for ln in lines:
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            if isinstance(e, dict):
                out.append(e)
                if e.get("event") not in QUIET and isinstance(e.get("ts"), int | float):
                    self.last_ts = max(self.last_ts or 0.0, float(e["ts"]))
        return out


def event_line(e: Mapping[str, object]) -> str:
    d: Mapping[str, object] = e.get("detail") or {}   # type: ignore[assignment]
    bits = [time.strftime("%H:%M:%S", time.localtime(float(e.get("ts") or 0))), str(e.get("event"))]   # type: ignore[arg-type]
    if e.get("step_id"):
        bits.append(str(e["step_id"]))
    for k in ("attempt", "rc", "gpus", "error", "reason"):
        if d.get(k) not in (None, ""):
            bits.append(f"{k}={str(d[k])[:200]}")
    return "  ".join(bits)


def wait(pipeline: Path | str, *, until: str = "done", timeout_s: float | None = None, stall_s: float = STALL_S,
         poll_s: float = POLL_S, report_s: float = REPORT_S, out: Callable[[str], None] = print,
         clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep) -> int:
    """Block on ``pipeline`` (module doc); returns the exit code."""
    stem = Path(pipeline).stem
    glob = None if until == "done" else until
    ev = Events(paths.hot(paths.run_events_rel(stem, paths.pod_id())))
    ev.skip_existing()
    t0 = last_report = clock()
    seen_alerts: set[str] = set()
    noted: set[str] = set()

    def fail(code: int, head: str, logs: Sequence[tuple[str, Path | None]] = ()) -> int:
        out(head)
        for what, p in logs:
            lines = tail_lines(p)
            out(f"== {what}: {p if p is not None else '(no log)'}" + ("" if lines else " (empty)"))
            for ln in lines:
                out(f"  {ln}")
        return code

    while True:
        now = clock()
        for e in ev.read():
            if e.get("event") in SHOWN:
                out(event_line(e))
        raw, where = S.read(stem)
        live = runner_pid()
        rlog = runner_log(stem)
        activity = [t for t in (ev.last_ts, t0) if t is not None]
        mine = live is not None and runs_it(live, stem)
        if raw is None and live is not None and not mine:
            return fail(EXIT_DEAD, f"RUNNER DEAD: no status.json for {stem}; the pod's runner (pid {live}) runs "
                                   "other pipelines", [("runner log", rlog)])
        if raw is None or (mine and raw.get("runner_pid") != live):   # no status yet: the runner plans
            if live is None:
                return fail(EXIT_DEAD, f"RUNNER DEAD: no runner on this pod and no status.json for {stem}",
                            [("runner log", rlog)])
            activity.append(mtime(rlog) or 0.0)
            snap = None
        else:   # the live runner's status, or an earlier runner's (pid_ok False: that one is gone)
            snap = S.checked(raw, where, now=now, pid_ok=None if live is None else raw.get("runner_pid") == live)
        if snap is not None:
            steps: Sequence[Mapping[str, object]] = snap.get("steps") or []   # type: ignore[assignment]
            for a in snap.get("alerts") or ():   # type: ignore[attr-defined]
                if a not in seen_alerts:
                    out(f"ALERT {a}")
            seen_alerts = set(snap.get("alerts") or ())   # type: ignore[arg-type]
            want = [s for s in steps if glob is None or matches(s, glob)]
            left = snap.get("needed_left")   # None: an older runner (every step must be done)
            ok = [s for s in want if s["status"] == "done" or (isinstance(left, list) and s["key"] not in left
                                                                and s["status"] in ("pending", "ready"))]
            if glob is not None and not want:
                return fail(EXIT_USAGE, f"kvt wait: no step of {stem} matches {glob!r} (keys / labels: kvt status "
                                        f"{stem} --json)")
            bad = [s for s in want if s["status"] in FAILED]
            if glob is not None:
                blocked = [s for s in want if s["status"] == "blocked"]
                if blocked and not bad:   # name the failed ancestor (its log)
                    bad = [s for s in steps if s["status"] in FAILED][:1] or blocked[:1]
                for s in steps:
                    if s["status"] in FAILED and s not in want and s not in bad and s["key"] not in noted:
                        noted.add(str(s["key"]))
                        out(f"note: {s['key']} failed (not waited on): {s.get('error') or s.get('last')}")
            if bad:
                s = bad[0]
                log = paths.hot(str(s["log"])) if s.get("log") else None
                more = f" (+{len(bad) - 1} more failed)" if len(bad) > 1 else ""
                return fail(EXIT_FAILED, f"FAILED {s['key']} (attempt {s.get('attempt')}): "
                                         f"{s.get('error') or s.get('last')}{more}", [(str(s.get('label') or s['key']),
                                                                                       log)])
            if len(ok) == len(want):
                out(f"DONE {stem}" + (f" {glob}" if glob else "") + f": {len(want)} steps done")
                return EXIT_DONE
            if not snap.get("runner_alive"):
                n = len(want) - len(ok)
                if snap.get("final"):
                    return fail(EXIT_DEAD, f"RUNNER EXITED with {n} steps not done (stopped or paused; "
                                           f"kvt up resumes)", [("runner log", rlog)])
                stale = mtime(rlog)
                age = "" if stale is None else f", log stale {S._dur(now - stale)}"
                return fail(EXIT_DEAD, f"RUNNER DEAD (pid {snap.get('runner_pid')} gone{age}; status "
                                       f"{S._dur(snap.get('age_s'))} old) with {n} steps not done",
                            [("runner log", rlog)])
            running = [s for s in steps if s["status"] == "running"]
            logs = [paths.hot(str(s["log"])) for s in running if s.get("log")]
            activity += [t for t in map(mtime, logs) if t is not None]
            if now - last_report >= report_s:
                last_report = now
                counts: Mapping[str, int] = snap.get("counts") or {}   # type: ignore[assignment]
                etas = [float(s["eta_s"]) for s in running if isinstance(s.get("eta_s"), int | float)]   # type: ignore[arg-type]
                out(f"{time.strftime('%H:%M:%S')} {stem}: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items()))
                    + (f"; longest running ETA {S._dur(max(etas))}" if etas else ""))
        idle = now - max(activity)
        if idle > stall_s:
            running = [s for s in (snap or {}).get("steps") or () if s["status"] == "running"]   # type: ignore[attr-defined]
            logs = [(str(s.get("label") or s["key"]), paths.hot(str(s["log"])) if s.get("log") else None)
                    for s in running] or [("runner log", rlog)]
            return fail(EXIT_STALL, f"STALLED: no event and no log output for {S._dur(idle)} "
                                    f"(--stall {stall_s / 60:.0f} min); {len(running)} running", logs)
        if timeout_s is not None and now - t0 >= timeout_s:
            out(f"TIMEOUT after {S._dur(now - t0)}: {stem} not done (still waiting is safe: kvt wait again)")
            return EXIT_TIMEOUT
        sleep(poll_s)
