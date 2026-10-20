"""BigCodeBench scorer (old ``kvt.gen_bcb`` score path): the reply (:meth:`Reply.text`) goes to the benchmark's own
``sanitize`` + ``untrusted_check`` in the BCB environment (``kvt/scoring/workers/bcb_worker.py`` under
``<env>/venv/bin/python``: calibrated program ``code_prompt + "\\n    pass\\n" + solution``, the benchmark's default
limits, every task in its own SIGKILLed process group).

Kinds: ``looped`` / ``out_of_budget`` (fail, not run), ``no_code`` (an unclosed think block under
``score_after_think``, or nothing left after sanitize), ``ok`` (run: status ``pass`` / ``fail`` / ``timeout``). Task
data (``code_prompt``, ``test``, ``entry_point``) = the pinned ``bigcode/bigcodebench`` parquet of the ``eval-raw``
pin. Rows are run in chunks so a killed step keeps every finished chunk.

Documented constants (DECISIONS #33 (d); recorded on every score row as ``detail.workers`` / ``detail.chunk``):
:data:`WORKERS` = 48 test processes at most (old ``gen_bcb``; there is no timeout re-run, so CPU load can turn a
pass into a timeout), :data:`CHUNK` = 240 rows per worker run, :data:`STATE_DIR` = ``/nonexistent_path`` must exist
(BigCodeBench/536 test_case_7 depends on the old pods' file system), :data:`N_TASKS` = 1140 rows of the pinned
parquet. Test processes run with single-threaded BLAS, ``MPLBACKEND=Agg`` and no GPUs (numerics only).
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from functools import lru_cache
from pathlib import Path

from kvt.evals.base import BenchItem, ResultRow, ScoreRow
from kvt.scoring.base import SCORERS, register_scorer, score_file_name
from kvt.scoring.common import Reply, gen_outcome, score_row
from kvt.scoring.harness import lock, python_of

NAME = "bcb"
VERSION = SCORERS[NAME].version
WORKERS = 48                      # old cap: the pod's DevEval scorers share the CPUs
CHUNK = 240
WORKER = Path(__file__).resolve().parent / "workers" / "bcb_worker.py"
DATA_FILE = "reason/bigcode__bigcodebench/b74c0d0bf70d/data/v0.1.4-00000-of-00001.parquet"   # rev b74c0d0bf70d...
N_TASKS = 1140
STATE_DIR = Path("/nonexistent_path")   # old pods' state: BigCodeBench/536 test_case_7 depends on it existing


def harness_lock(harness: Path | None) -> str:
    if harness is None:
        raise ValueError("bcb needs its scorer environment (kvt.scoring.harness.default_env('bcb'))")
    return lock(NAME, harness)


@lru_cache(maxsize=1)
def tasks() -> dict[str, dict[str, object]]:
    """task_id -> the pinned BigCodeBench row."""
    from kvt.evals.benches.sources import parquet_rows

    rows = parquet_rows(DATA_FILE)
    if len(rows) != N_TASKS or len({r["task_id"] for r in rows}) != N_TASKS:
        raise RuntimeError(f"bigcodebench: {len(rows)} tasks, expected {N_TASKS} unique")
    return {str(r["task_id"]): r for r in rows}


def _reap(run_dir: Path) -> int:
    """SIGKILL leftover processes of one worker run: every process whose command line names ``run_dir``."""
    n, me = 0, os.getpid()
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if str(run_dir) in cmd:
            try:
                os.kill(int(pid), signal.SIGKILL)
                n += 1
            except OSError:
                pass
    return n


def run_worker(jobs: Sequence[Mapping[str, object]], env: Path, *, workers: int = WORKERS) -> list[dict[str, object]]:
    """[{"mode": "gold"|"gen", "task_id", "program"|"text"}] -> [{"status", "details"}] via the worker in ``env``
    (TMPDIR = a fresh directory under ``env/tmp``, removed afterwards; single-threaded BLAS; no GPUs)."""
    if not jobs:
        return []
    if workers > WORKERS:
        raise ValueError(f"bcb scorer: at most {WORKERS} workers")
    try:
        STATE_DIR.mkdir(exist_ok=True)
    except PermissionError as e:
        raise RuntimeError(f"bcb scoring needs {STATE_DIR} to exist (create it as root once per pod)") from e
    db = tasks()
    tmp_root = Path(env) / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="run-", dir=tmp_root))
    try:
        inp, out = d / "in.jsonl", d / "out.jsonl"
        with open(inp, "w") as f:
            for i, j in enumerate(jobs):
                r = db[str(j["task_id"])]
                f.write(json.dumps({"i": i, "mode": j["mode"], "task_id": j["task_id"], "program": j.get("program"),
                                    "text": j.get("text"), "code_prompt": r["code_prompt"], "test": r["test"],
                                    "entry_point": r["entry_point"]}) + "\n")
        (d / "t").mkdir()
        sub_env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV", "CUDA"))}
        sub_env.update({"TMPDIR": str(d / "t"), "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1", "TF_CPP_MIN_LOG_LEVEL": "3", "CUDA_VISIBLE_DEVICES": ""})
        subprocess.run([str(python_of(env)), "-I", str(WORKER), str(inp), str(out), "--workers", str(workers)],
                       check=True, cwd=d / "t", env=sub_env)
        res = {r["i"]: r for r in map(json.loads, out.read_text().splitlines())}
    finally:
        _reap(d)
        shutil.rmtree(d, ignore_errors=True)
    if len(res) != len(jobs):
        raise RuntimeError(f"bcb worker returned {len(res)} of {len(jobs)} results")
    return [res[i] for i in range(len(jobs))]


@register_scorer(NAME)
def score(rows: Sequence[ResultRow], items: Mapping[str, BenchItem], *, harness: Path | None, reply: Reply,
          workers: int | None = None) -> Iterator[ScoreRow]:
    lk = harness_lock(harness)
    assert harness is not None
    name = score_file_name(NAME)
    n_workers = min(workers or WORKERS, WORKERS)
    run = {"workers": n_workers, "chunk": CHUNK}
    todo: list[tuple[ResultRow, str]] = []
    for r in rows:
        if r.id not in items:
            raise KeyError(f"{r.id}: not a BigCodeBench item of this eval")
        kind = gen_outcome(r)
        if kind is not None:
            yield score_row(r, name, correct=False, score=0.0, harness_lock=lk,
                            detail={"kind": kind, "status": None, **run})
            continue
        text = reply.text(r)
        if text is None:
            yield score_row(r, name, correct=False, score=0.0, harness_lock=lk,
                            detail={"kind": "no_code", "status": "no_code", "think_closed": False, **run})
            continue
        todo.append((r, text))
    for k in range(0, len(todo), CHUNK):
        part = todo[k:k + CHUNK]
        res = run_worker([{"mode": "gen", "task_id": r.id, "text": t} for r, t in part], harness,
                         workers=n_workers)
        for (r, _t), out in zip(part, res, strict=True):
            status = str(out["status"])
            yield score_row(r, name, correct=status == "pass", score=float(status == "pass"), harness_lock=lk,
                            detail={"kind": "no_code" if status == "no_code" else "ok", "status": status,
                                    "details": str(out.get("details") or "")[:300], **run})
