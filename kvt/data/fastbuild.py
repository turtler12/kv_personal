"""Fast data builds (docs/DATA.md "Fast data builds"): the helpers every builder shares.

* :func:`default_jobs` = ``min(cores, 32)``, the default ``--jobs`` of every builder.
* :func:`pmap` = ``[fn(x) for x in items]`` in forked workers, results in item order. ``fn`` and ``items`` reach the
  workers by fork (never pickled: a loaded tokenizer, closures and big rows are fine); only the results are pickled.
  Serial when ``jobs <= 1`` or there are few items, so a build gives the same result at any ``jobs``.
* ``python -m kvt.data.fastbuild run <plan.toml>`` (:func:`run_plan`): the build steps of a mix (one ``[[step]]``
  each: ``makes`` = its output pin, ``needs`` = the pins it reads, ``cmd``), every step started as soon as the pins it
  needs exist on hot disk, all others concurrently (pools of different models together; a model's stage-2 set when
  ITS pool is done). A step whose pin already exists is skipped: existing pins are never rebuilt in place.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

__all__ = ["default_jobs", "pmap", "run_plan"]

T = TypeVar("T")
R = TypeVar("R")
MAX_JOBS = 32


def default_jobs() -> int:
    """``min(cores, 32)``: every builder's default ``--jobs``."""
    return max(1, min(os.cpu_count() or 1, MAX_JOBS))


_WORK: tuple[Callable[[Any], Any], Sequence[Any]] | None = None


def _one(i: int) -> Any:
    assert _WORK is not None
    fn, items = _WORK
    return fn(items[i])


def pmap(fn: Callable[[T], R], items: Sequence[T], jobs: int | None = None, *, min_per_job: int = 4) -> list[R]:
    """``[fn(x) for x in items]`` over ``jobs`` forked workers (default :func:`default_jobs`), in item order."""
    global _WORK
    jobs = default_jobs() if jobs is None else jobs
    jobs = min(jobs, len(items) // max(1, min_per_job))
    if jobs <= 1:
        return [fn(x) for x in items]
    if _WORK is not None:                     # nested call inside a worker: stay serial
        return [fn(x) for x in items]
    _WORK = (fn, items)
    try:
        with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("fork")) as pool:
            return list(pool.map(_one, range(len(items)), chunksize=max(1, len(items) // (8 * jobs))))
    finally:
        _WORK = None


def run_plan(plan: Path, *, logs: Path | None = None, poll: float = 2.0,
             log: Callable[[str], None] = print) -> dict[str, int | str]:
    """Run the ``[[step]]`` table of ``plan`` (module doc): a step starts when every pin of its ``needs`` has a
    manifest on hot disk, steps run concurrently, each step's output goes to ``<logs>/<makes>.log`` (default
    ``<plan dir>/logs``). Returns ``{makes: exit code | "exists" | "blocked"}`` ("blocked": a step it needs failed
    or its pins never appeared)."""
    from kvt import paths
    from kvt.config.load import read_toml

    steps = [dict(s) for s in read_toml(plan).get("step", [])]   # type: ignore[union-attr]
    if not steps or any(set(s) - {"makes", "needs", "cmd"} or not s.get("makes") or not s.get("cmd") for s in steps):
        raise ValueError(f"{plan}: every [[step]] has makes + cmd (+ needs), nothing else")
    logs = logs or plan.parent / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def have(pin: str) -> bool:
        return paths.hot(paths.data_manifest_rel(pin)).is_file()

    out: dict[str, int | str] = {}
    running: dict[str, tuple[subprocess.Popen[bytes], float]] = {}
    todo = []
    for s in steps:
        if have(str(s["makes"])):
            out[str(s["makes"])] = "exists"
            log(f"[mix] {s['makes']}: exists on hot disk, not rebuilt")
        else:
            todo.append(s)
    while todo or running:
        for s in list(todo):
            needs = [str(x) for x in s.get("needs", [])]
            if any(out.get(n) not in (None, 0, "exists") for n in needs):
                out[str(s["makes"])] = "blocked"
                todo.remove(s)
                log(f"[mix] {s['makes']}: blocked (a step it needs failed)")
            elif all(have(n) for n in needs):
                f = (logs / f"{s['makes']}.log").open("wb")
                running[str(s["makes"])] = (subprocess.Popen(shlex.split(str(s["cmd"])), stdout=f,
                                                             stderr=subprocess.STDOUT), time.time())
                todo.remove(s)
                log(f"[mix] {s['makes']}: started ({len(running)} running)")
        for pin, (p, t0) in list(running.items()):
            if p.poll() is not None:
                out[pin] = p.returncode
                del running[pin]
                log(f"[mix] {pin}: exit {p.returncode} ({time.time() - t0:.0f}s)")
        if todo and not running:          # nothing runs and nothing can start: the needed pins never appear
            for s in todo:
                out[str(s["makes"])] = "blocked"
                log(f"[mix] {s['makes']}: blocked (needs {s.get('needs')} not on hot disk)")
            todo = []
        if running:
            time.sleep(poll)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kvt.data.fastbuild", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a mix's build steps, each as soon as the pins it needs exist (module doc)")
    r.add_argument("plan", type=Path)
    a = ap.parse_args(argv)
    out = run_plan(a.plan)
    print(out)
    return 0 if all(v in (0, "exists") for v in out.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
