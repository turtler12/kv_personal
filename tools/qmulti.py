#!/usr/bin/env python3
"""Multi-GPU job queue: one worker per GPU, same jobs.txt / done.txt format as the retired archive/tools/q1006_runner.sh.

    python tools/qmulti.py run [--gpus 0,1,2,3]      # start workers (foreground; use nohup)
    python tools/qmulti.py status                     # running / pending summary

Queue dir = $KVT_QUEUE_DIR (LOCAL disk: appends/locks/mkdir-claims are atomic there, unlike geesefs/NFS).
  jobs.txt   "<id>\\t<timeout_s>\\t<shell cmd>" lines ('#' = comment); re-read before every claim.
  done.txt   "<id>\\t<rc|cancelled-...|skipped-...>\\t<utc>" appended by workers (flock).
  claims/    one dir per claimed job (mkdir = atomic claim); removed only by `reset`.
  logs/<id>.log, current.<gpu> (job id + start), STOP (workers exit after their current job).
Rules:
  - each worker pins CUDA_VISIBLE_DEVICES=<gpu>; `--gpus all` inside a job then means that one GPU;
  - an eval job `<cfg>__<kind>__<pair>` waits until `<cfg>__fit__<pair>` (if that fit id is in jobs.txt) is done
    with rc 0; a failed / cancelled fit marks its evals `skipped-dep`;
  - an eval whose fit is NOT in this queue, or whose fit finished before $KVT_QUEUE_DIR/SEEDED_AT (UTC, i.e. on
    another machine, e.g. Lambda), waits for $KVT_QUEUE_DIR/ARTIFACTS_READY (created once the artifact copy finished);
  - KVT_SHARED_LOCK is set for every job, so concurrent cache/manifest merges serialise (kvt/artifacts.py).
Optional 4th column (2026-10-14), space-separated options, e.g. "<id>\t<timeout>\t<cmd>\tafter=a,b mem=180":
  - after=<id,...>  explicit dependencies: the job waits until every listed job is done with rc 0 (a dependency that
                    failed / was cancelled / skipped marks this job skipped-dep); natives -> mapped evals, traces ->
                    task fits, fits -> evals. Works together with the implicit <cfg>__fit__<pair> rule.
  - mem=<GB>        host-RAM budget of the job: a job starts only while the budgets of the running jobs plus its own
                    stay within `run --mem-gb` (default 90% of MemTotal), so large first-stage fits never run
                    concurrently past the RAM limit. Jobs without mem= count 0. Later jobs that fit may start first.
  The 4th column is recognised only if every token is key=value with a known key; 3-column lines are unchanged.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

Q = Path(os.environ.get("KVT_QUEUE_DIR", "/root/q1006"))
CODE = Path(__file__).resolve().parents[1]


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def safe(job_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._@+-]", "_", job_id)


OPTION_KEYS = ("after", "mem")


def parse_options(field: str) -> dict[str, str] | None:
    """{key: value} of a 4th-column option field, or None if it is not one (then it belongs to the command)."""
    toks = field.split()
    if not toks or not all("=" in t and t.split("=", 1)[0] in OPTION_KEYS for t in toks):
        return None
    return dict(t.split("=", 1) for t in toks)


def job_options(job_id: str) -> dict[str, str]:
    return OPTIONS.get(job_id, {})


OPTIONS: dict[str, dict[str, str]] = {}


def read_jobs() -> list[tuple[str, int, str]]:
    out = []
    OPTIONS.clear()
    for line in (Q / "jobs.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split("\t", 2)
        if len(p) == 3:
            cmd = p[2]
            head, sep, tail = cmd.rpartition("\t")
            opts = parse_options(tail) if sep else None
            if opts is not None:
                cmd = head
                OPTIONS[p[0]] = opts
            out.append((p[0], int(p[1]), cmd))
    return out


def deps_of(job_id: str) -> list[str]:
    return [d for d in job_options(job_id).get("after", "").split(",") if d]


def mem_of(job_id: str) -> float:
    return float(job_options(job_id).get("mem", 0) or 0)


def mem_in_use() -> float:
    """Sum of the mem= budgets of running jobs (from current.<gpu>: id, start, mem)."""
    total = 0.0
    for f in Q.glob("current.*"):
        p = f.read_text().strip().split("\t")
        if len(p) >= 3 and p[0]:
            total += float(p[2] or 0)
    return total


def mem_limit() -> float:
    return float(os.environ.get("KVT_QUEUE_MEM_GB", "0") or 0)


def read_done() -> dict[str, str]:
    path = Q / "done.txt"
    done: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            p = line.split("\t")
            if p and p[0]:
                done[p[0]] = p[1] if len(p) > 1 else "?"
    return done


def append_done(job_id: str, status: str) -> None:
    with open(Q / "done.txt", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(f"{job_id}\t{status}\t{utc()}\n")
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def log(msg: str) -> None:
    with open(Q / "runner.log", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(f"{utc()} {msg}\n")
        fcntl.flock(f, fcntl.LOCK_UN)


def fit_of(job_id: str) -> str | None:
    parts = job_id.split("__")
    if len(parts) == 3 and parts[1] != "fit":
        return f"{parts[0]}__fit__{parts[2]}"
    return None


def read_done_at() -> dict[str, str]:
    path = Q / "done.txt"
    out: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            p = line.split("\t")
            if len(p) > 2:
                out[p[0]] = p[2]
    return out


def pick(jobs: list[tuple[str, int, str]], done: dict[str, str]) -> tuple[str, int, str] | None:
    """First eligible job in file order; marks dependents of failed fits as skipped."""
    done_at = read_done_at()
    ids = {j[0] for j in jobs}
    artifacts_ready = (Q / "ARTIFACTS_READY").exists()
    seeded = (Q / "SEEDED_AT").read_text().strip() if (Q / "SEEDED_AT").exists() else ""
    in_use, limit = mem_in_use(), mem_limit()
    for job_id, timeout, cmd in jobs:
        if job_id in done or (Q / "claims" / safe(job_id)).exists():
            continue
        deps = deps_of(job_id)
        failed = [d for d in deps if d in done and done[d] != "0"]
        if failed:
            try:
                (Q / "claims" / safe(job_id)).mkdir()
                append_done(job_id, f"skipped-dep({failed[0]}:{done[failed[0]]})")
            except FileExistsError:
                pass
            continue
        if any(done.get(d) != "0" for d in deps):
            continue  # a dependency is pending / running / not queued yet
        if limit and mem_of(job_id) and in_use > 0 and in_use + mem_of(job_id) > limit:
            continue  # host-RAM budget: wait for running jobs to finish (alone, a job may exceed it)
        fit = fit_of(job_id)
        if fit and fit in ids and seeded and done_at.get(fit, "") < seeded and done.get(fit) == "0" \
                and not artifacts_ready:
            continue  # fit finished before this queue was seeded (other machine): wait for the artifact copy
        if fit and fit in ids:
            st = done.get(fit)
            if st is None:
                continue  # fit pending / running
            if st != "0":
                if not (Q / "claims" / safe(job_id)).exists():
                    try:
                        (Q / "claims" / safe(job_id)).mkdir()
                        append_done(job_id, f"skipped-dep({st})")
                    except FileExistsError:
                        pass
                continue
        elif fit and not artifacts_ready:
            continue  # mapper fitted elsewhere: wait for the artifact copy
        try:
            (Q / "claims" / safe(job_id)).mkdir()
        except FileExistsError:
            continue
        return job_id, timeout, cmd
    return None


def worker(gpu: str) -> None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, KVT_SHARED_LOCK=str(Q / "shared.lock"), PYTHONUNBUFFERED="1")
    log(f"worker gpu{gpu} up")
    idle_logged = False
    while not (Q / "STOP").exists():
        with open(Q / "pick.lock", "w") as lk:  # claims + RAM accounting are atomic across workers
            fcntl.flock(lk, fcntl.LOCK_EX)
            job = pick(read_jobs(), read_done())
            if job is not None:
                (Q / f"current.{gpu}").write_text(f"{job[0]}\t{utc()}\t{mem_of(job[0]):g}\n")
            fcntl.flock(lk, fcntl.LOCK_UN)
        if job is None:
            if not idle_logged:
                log(f"worker gpu{gpu} idle (nothing eligible)")
                idle_logged = True
            time.sleep(30)
            continue
        idle_logged = False
        job_id, timeout, cmd = job
        log(f"START gpu{gpu} {job_id}" + (f" mem={mem_of(job_id):g}GB" if mem_of(job_id) else ""))
        job_env = dict(env, KVT_JOB_MEM_GB=f"{mem_of(job_id):g}") if mem_of(job_id) else env
        with open(Q / "logs" / f"{safe(job_id)}.log", "w") as lf:
            try:
                rc = subprocess.run(["bash", "-c", cmd], cwd=CODE, env=job_env, stdout=lf, stderr=subprocess.STDOUT,
                                    timeout=timeout, start_new_session=True).returncode
            except subprocess.TimeoutExpired:
                rc = 124
        append_done(job_id, str(rc))
        log(f"END gpu{gpu} {job_id} rc={rc}")
        (Q / f"current.{gpu}").write_text("")
    log(f"worker gpu{gpu} STOPPED")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--gpus", default=None, help="comma-separated GPU indices (default: all visible)")
    ap.add_argument("--mem-gb", type=float, default=None,
                    help="host-RAM budget for jobs with mem= (default: 90%% of MemTotal)")
    args = ap.parse_args()
    if args.mem_gb is None:
        try:
            kb = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemTotal:"))
            args.mem_gb = 0.9 * kb / 1e6
        except (OSError, StopIteration, ValueError):
            args.mem_gb = 0.0
    os.environ["KVT_QUEUE_MEM_GB"] = str(args.mem_gb)  # read by every forked worker's pick()
    for d in ("claims", "logs"):
        (Q / d).mkdir(parents=True, exist_ok=True)
    (Q / "done.txt").touch()
    if args.cmd == "status":
        done, jobs = read_done(), read_jobs()
        for f in sorted(Q.glob("current.*")):
            print(f.name, f.read_text().strip() or "-")
        pend = [j[0] for j in jobs if j[0] not in done]
        print(f"pending {len(pend)} (incl. running); artifacts_ready={(Q / 'ARTIFACTS_READY').exists()}; "
              f"mem in use {mem_in_use():g} GB")
        for j in pend[:15]:
            waits = [d for d in deps_of(j) if done.get(d) != "0"]
            print("  ", j, f"(after {','.join(waits)})" if waits else "", f"mem={mem_of(j):g}" if mem_of(j) else "")
        return
    gpus = args.gpus.split(",") if args.gpus else [
        l.split(",")[0].strip() for l in subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True).stdout.split("\n")
        if l.strip()]
    procs = []
    for g in gpus:
        pid = os.fork()
        if pid == 0:
            worker(g)
            os._exit(0)
        procs.append(pid)
        time.sleep(20)  # stagger model loads
    for pid in procs:
        os.waitpid(pid, 0)
    sys.exit(0)


if __name__ == "__main__":
    main()
