"""Publish completed nonpublic methodology evidence and learned weights, with readback."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess as sp
import time
from pathlib import Path

from scripts.inkling_dense_hidden_run import save, sha


def remote_sha(remote):
    process = sp.Popen(["rclone", "cat", remote], stdout=sp.PIPE)
    h = hashlib.sha256()
    for data in iter(lambda: process.stdout.read(1024 * 1024), b""):
        h.update(data)
    if process.wait():
        raise RuntimeError("R2 readback failed")
    return h.hexdigest()


def publish(config):
    cache = Path(config["cache"])
    cache.mkdir(parents=True, exist_ok=True)
    directory = config.get("export_name", "dense-hidden-local-methodology")
    if Path(directory).name != directory or directory in {"", ".", ".."}:
        raise ValueError("invalid export directory")
    deadline = time.monotonic() + 172800
    while time.monotonic() < deadline:
        pulled = sp.run(
            [
                "rsync",
                "-rt",
                "--partial",
                "--delay-updates",
                "-e",
                config["rsync_ssh"],
                config["primary"] + ":" + directory + "/",
                str(cache) + "/",
            ]
        )
        complete = cache / "complete.json"
        if pulled.returncode == 0 and complete.exists():
            manifest = json.loads(complete.read_text())
            for relative, ref in manifest["files"].items():
                path = Path(relative)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError("invalid archive path")
                local = cache / path
                if local.stat().st_size != ref["bytes"] or sha(local) != ref["sha256"]:
                    raise ValueError("archive source digest differs")
                remote = config["r2"].rstrip("/") + "/" + relative
                sp.run(["rclone", "copyto", "--immutable", "--checksum", str(local), remote], check=True)
                if remote_sha(remote) != ref["sha256"]:
                    raise ValueError("archive readback differs")
            remote = config["r2"].rstrip("/") + "/complete.json"
            sp.run(["rclone", "copyto", "--immutable", "--checksum", str(complete), remote], check=True)
            if remote_sha(remote) != sha(complete):
                raise ValueError("manifest readback differs")
            save(
                Path(config["status"]),
                dict(
                    status="complete",
                    remote=config["r2"],
                    manifest_sha256=sha(complete),
                    full_readback_verified=True,
                    files=len(manifest["files"]),
                ),
            )
            return
        save(Path(config["status"]), dict(status="waiting_for_completed_fit"))
        time.sleep(30)
    raise TimeoutError("bounded archive wait elapsed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    config = json.loads(args.config.read_text())
    try:
        publish(config)
    except BaseException as exc:
        save(Path(config["status"]), dict(status="error", error=repr(exc)))
        raise
