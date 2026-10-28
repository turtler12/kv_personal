"""A fake ``kvt step`` for the runner tests: ``python fake_step.py step <step_key> <spec_dir>``.

Reads ``<spec_dir>/<step_key>.json`` = ``{"plan": [action, ...], "sleep": s}``, counts its own
launches in ``<spec_dir>/<step_key>.count`` and does ``plan[min(launch, len - 1)]``:

* ``ok``: append a run record (CUDA_VISIBLE_DEVICES, OMP threads, start / end time, its memory scale ``KVT_MEM_SCALE``, its
  pid) to ``<spec_dir>/runs.jsonl`` and write the done marker ``<spec_dir>/done/<step_key>``;
* ``crash``: exit 1 with a new error line each launch;  ``same``: exit 1 with the same error line;  ``valueerror``: a
  deterministic error;  ``killed``: SIGKILL itself;  ``hang``: ignore SIGTERM for 60 s;  ``oom``: print a CUDA OOM line (and set its ledger error to ``OOM_ERROR``), exit 1;  ``incomplete``: exit 0 without the marker;
* ``wait``: sleep up to 30 s for SIGTERM (the stop tests), exit 0 without the marker;
* ``slow``: a refusable ``kvt.slow`` report (raises under ``KVT_SLOW_PATHS=refuse``), then as ``ok``.

Like ``kvt step`` it then runs every further node the runner gave its process (ledger rows ``running`` with its pid),
marking each ``ok`` one done; a crash / oom of one of them only sets the exit code.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path


def one(key: str, d: Path) -> int | None:
    """Run ``key``'s next action; returns the exit code it asks for (None: ok)."""
    spec = json.loads((d / f"{key}.json").read_text())
    count_file = d / f"{key}.count"
    n = int(count_file.read_text()) if count_file.exists() else 0
    count_file.write_text(str(n + 1))
    plan = spec["plan"]
    action = plan[min(n, len(plan) - 1)]
    t0 = time.time()
    time.sleep(float(spec.get("sleep", 0.0)))
    if action in ("crash", "same", "valueerror"):
        print("Traceback (most recent call last):\n  File x", flush=True)
        print({"crash": f"RuntimeError: boom {n}", "same": "RuntimeError: boom",
               "valueerror": "ValueError: bad config"}[action], flush=True)
        return 1
    if action == "killed":
        os.kill(os.getpid(), signal.SIGKILL)
    if action == "hang":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(60)
        return 0
    if action == "oom":
        print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB", flush=True)
        if spec.get("ledger"):
            from kvt.pipeline.base import StepKey
            from kvt.pipeline.ledger import Ledger
            from kvt.pipeline.runner import OOM_ERROR

            Ledger(Path(spec["ledger"])).mark(StepKey.parse(key), "running", error=OOM_ERROR)
        return 1
    if action == "incomplete":
        return 0
    if action == "wait":
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        time.sleep(30)
        return 0
    if action == "slow":
        from kvt import slow

        slow.report("fake path", "a test reason", refusable=True)
    rec = {"key": key, "gpus": os.environ.get("CUDA_VISIBLE_DEVICES"), "omp": os.environ.get("OMP_NUM_THREADS"),
           "t0": t0, "t1": time.time(), "launch": n + 1, "mem_scale": os.environ.get("KVT_MEM_SCALE"),
           "free_reserve": os.environ.get("KVT_FREE_RESERVE_GB"), "pid": os.getpid()}
    with open(d / "runs.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    (d / "done").mkdir(exist_ok=True)
    (d / "done" / key).write_text("ok")
    return None


def main() -> int:
    _, _, key, spec_dir = sys.argv
    d = Path(spec_dir)
    ledger = json.loads((d / f"{key}.json").read_text()).get("ledger")
    rc, ran = 0, {key}
    while key:
        got = one(key, d)
        rc = rc if got is None else rc or got
        if not ledger:
            break
        from kvt.pipeline.base import StepKey
        from kvt.pipeline.ledger import Ledger

        led = Ledger(Path(ledger))
        if got is None:
            led.mark(StepKey.parse(key), "done", finished=time.time(), rc=0, pid=None)
        mine = sorted(r["step_key"] for r in led.rows()
                      if r["pid"] == os.getpid() and r["status"] == "running" and r["step_key"] not in ran)
        key = mine[0] if mine else ""
        ran.add(key)
    return rc


if __name__ == "__main__":
    sys.exit(main())
