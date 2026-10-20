"""A fake ``kvt step`` for the runner tests: ``python fake_step.py step <step_key> <spec_dir>``.

Reads ``<spec_dir>/<step_key>.json`` = ``{"plan": [action, ...], "sleep": s, "record_knobs": {...}}``, counts its own
launches in ``<spec_dir>/<step_key>.count`` and does ``plan[min(launch, len - 1)]``:

* ``ok``: append a run record (CUDA_VISIBLE_DEVICES, OMP threads, start / end time, the ledger knobs it sees) to
  ``<spec_dir>/runs.jsonl`` and write the done marker ``<spec_dir>/done/<step_key>``;
* ``crash``: exit 1;  ``oom``: print a CUDA OOM line, exit 1;  ``incomplete``: exit 0 without the marker;
* ``wait``: sleep up to 30 s for SIGTERM (the stop tests), exit 0 without the marker.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path


def main() -> int:
    _, _, key, spec_dir = sys.argv
    d = Path(spec_dir)
    spec = json.loads((d / f"{key}.json").read_text())
    count_file = d / f"{key}.count"
    n = int(count_file.read_text()) if count_file.exists() else 0
    count_file.write_text(str(n + 1))
    plan = spec["plan"]
    action = plan[min(n, len(plan) - 1)]
    if spec.get("record_knobs"):
        from kvt.pipeline.ledger import Ledger

        Ledger(Path(spec["ledger"])).record_knobs(key, spec["record_knobs"])
    t0 = time.time()
    time.sleep(float(spec.get("sleep", 0.0)))
    if action == "crash":
        print("Traceback: boom", flush=True)
        return 1
    if action == "oom":
        print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB", flush=True)
        return 1
    if action == "incomplete":
        return 0
    if action == "wait":
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        time.sleep(30)
        return 0
    knobs = {}
    if spec.get("ledger"):
        from kvt.pipeline.ledger import Ledger

        knobs = Ledger(Path(spec["ledger"])).knobs(key)
    rec = {"key": key, "gpus": os.environ.get("CUDA_VISIBLE_DEVICES"), "omp": os.environ.get("OMP_NUM_THREADS"),
           "t0": t0, "t1": time.time(), "launch": n + 1, "knobs": knobs}
    with open(d / "runs.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    (d / "done").mkdir(exist_ok=True)
    (d / "done" / key).write_text("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
