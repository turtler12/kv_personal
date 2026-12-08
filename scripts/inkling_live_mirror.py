"""Nonfatal live metadata backup; atomic tensor temporaries never enter rsync."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path


def mirror(source, destination, status):
    destination.mkdir(parents=True, exist_ok=True)
    began = time.time()
    command = [
        "rsync",
        "-rt",
        "--exclude=*.pt",
        "--exclude=*.tmp",
        "--exclude=*.tmp.*",
        str(source) + "/",
        str(destination) + "/",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=60)
        code = result.returncode
        record = dict(
            stage="complete" if code == 0 else "complete_with_vanished_files" if code == 24 else "failed",
            exit_code=code,
            started_unix=began,
            finished_unix=time.time(),
            stderr=result.stderr[-4096:],
            scope="live non-tensor metadata backup; .pt and atomic temporaries excluded",
            model_work_must_continue=True,
        )
    except Exception as error:
        record = dict(
            stage="failed",
            error=repr(error),
            started_unix=began,
            finished_unix=time.time(),
            model_work_must_continue=True,
        )
    temporary = status.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(status)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "destination", "status"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    record = mirror(a.source, a.destination, a.status)
    if record["stage"] == "failed":
        print(json.dumps(record), flush=True)
    # A backup failure is observable in its receipt; it must never terminate a model.


if __name__ == "__main__":
    main()
