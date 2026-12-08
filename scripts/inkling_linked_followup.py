"""Run the six prespecified longer linked-evidence requests after their native controls."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from scripts.inkling_compact_timing_runner import save
from scripts.inkling_linked_screen import FOLLOWUP_SHA, run, sha


def follow(root, base, baseline):
    original = json.loads((baseline / "config.json").read_text())
    previous = json.loads(base.read_text())
    if sha(root / "long6-freeze.json") != FOLLOWUP_SHA:
        raise ValueError("long6 declaration changed")
    for window in (131072, 262144):
        dest = root / str(window)
        dest.mkdir(exist_ok=True)
        if (dest / "verified.json").exists() and json.loads((dest / "verified.json").read_text())["quality_complete"]:
            continue
        preliminary = Path(previous["preliminary"]).parent / str(window)
        save(root / "status.json", dict(stage="awaiting_native_controls", window=window))
        deadline = time.monotonic() + 86400
        while not (preliminary / "verified.json").exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("native window receipts are still unavailable")
            time.sleep(20)
        receipt = preliminary / "verified.json"
        native_r2 = original["archive"] + "/preliminary/" + str(window) + "/verified.json"
        data = subprocess.check_output(["rclone", "cat", native_r2])
        if hashlib.sha256(data).hexdigest() != sha(receipt):
            raise ValueError("published and local native receipts differ")
        cfg = dict(
            previous,
            output=str(dest),
            code=str(root / "code"),
            preliminary=str(preliminary),
            receipt_sha=sha(receipt),
            shared_directory="/dev/shm/inkling-linked-long6-" + str(window),
            mini_port=18820,
            small_port=18821,
            source_revision=(root / "revision").read_text().strip(),
            archive=previous["archive"].split("/development-diagnostics/")[0]
            + "/development-diagnostics/linked-long6/"
            + str(window),
            profiles=[
                dict(length=window, small_kv_bytes=13 * 2**30, mini_kv_bytes=6 * 2**30, receiver_max_model_len=8192)
            ],
        )
        (dest / "long6-freeze.json").write_bytes((root / "long6-freeze.json").read_bytes())
        save(dest / "config.json", cfg)
        save(root / "status.json", dict(stage="running_window", window=window))
        run(cfg)
    save(root / "status.json", dict(stage="complete"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "base", "baseline"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    try:
        follow(args.root, args.base, args.baseline)
    except Exception as e:
        save(args.root / "status.json", dict(stage="failed", error=repr(e)))
        raise
