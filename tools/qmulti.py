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


def read_jobs() -> list[tuple[str, int, str]]:
    out = []
    for line in (Q / "jobs.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split("\t", 2)
        if len(p) == 3:
            out.append((p[0], int(p[1]), p[2]))
    return out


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
    for job_id, timeout, cmd in jobs:
        if job_id in done or (Q / "claims" / safe(job_id)).exists():
            continue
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
        job = pick(read_jobs(), read_done())
        if job is None:
            if not idle_logged:
                log(f"worker gpu{gpu} idle (nothing eligible)")
                idle_logged = True
            time.sleep(30)
            continue
        idle_logged = False
        job_id, timeout, cmd = job
        (Q / f"current.{gpu}").write_text(f"{job_id}\t{utc()}\n")
        log(f"START gpu{gpu} {job_id}")
        with open(Q / "logs" / f"{safe(job_id)}.log", "w") as lf:
            try:
                rc = subprocess.run(["bash", "-c", cmd], cwd=CODE, env=env, stdout=lf, stderr=subprocess.STDOUT,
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
    args = ap.parse_args()
    for d in ("claims", "logs"):
        (Q / d).mkdir(parents=True, exist_ok=True)
    (Q / "done.txt").touch()
    if args.cmd == "status":
        done, jobs = read_done(), read_jobs()
        for f in sorted(Q.glob("current.*")):
            print(f.name, f.read_text().strip() or "-")
        pend = [j[0] for j in jobs if j[0] not in done]
        print(f"pending {len(pend)} (incl. running); artifacts_ready={(Q / 'ARTIFACTS_READY').exists()}")
        for j in pend[:15]:
            print("  ", j)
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
