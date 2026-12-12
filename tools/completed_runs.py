#!/usr/bin/env python3
"""List newly completed project runs. Also runs over SSH with Python's stdlib."""

import fnmatch
import json
import os
import stat
import sys
import time
from pathlib import Path


def completed(root, patterns, since, quiet_seconds=120):
    root = Path(root)
    if not root.is_dir():
        raise ValueError("Watch directory unavailable: " + str(root))
    before = time.time_ns() - quiet_seconds * 1_000_000_000
    ignored = {".git", ".ssh", ".aws", ".cache", ".venv", "__pycache__", "node_modules"}
    starts = [root]
    if patterns:
        starts = [
            p
            for p in root.iterdir()
            if not p.is_symlink()
            and p.is_dir()
            and any(fnmatch.fnmatchcase(p.name, pattern) for pattern in patterns)
        ]
    found = []

    def on_error(error):
        raise error

    for start in starts:
        for directory, children, names in os.walk(start, onerror=on_error):
            children[:] = [n for n in children if n not in ignored]
            folder = Path(directory)
            if folder == root:
                continue
            stamps = []
            for name in {
                ".kv-backup-ready",
                "complete.json",
                "index.json",
            }.intersection(names):
                marker = folder / name
                try:
                    info = marker.lstat()
                    if (
                        not stat.S_ISREG(info.st_mode)
                        or not since <= info.st_mtime_ns <= before
                    ):
                        continue
                    if name != ".kv-backup-ready":
                        with marker.open() as handle:
                            value = json.load(handle)
                        if not isinstance(value, dict):
                            continue
                        if name == "index.json" and value.get("complete") is not True:
                            continue
                        if value.get("complete") is False or value.get("status") in (
                            "running",
                            "pending",
                        ):
                            continue
                    stamps.append(info.st_mtime_ns)
                except (FileNotFoundError, UnicodeError, json.JSONDecodeError):
                    continue  # A producer can be moving or atomically replacing a marker.
            if stamps:
                found.append((str(folder), max(stamps)))
    return sorted(found)


if __name__ == "__main__":
    print(json.dumps(completed(sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3]))))
