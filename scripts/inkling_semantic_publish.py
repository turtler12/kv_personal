"""Publish the frozen semantic fit, verifying the entire R2 archive before its receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

CHECKPOINT_SHA = "0fc0eae659f9e5f351c478c03cd734b9798a75475e261a77136626d534e5fee2"
REPORT_SHA = "74477dbb84a62067a6655e74430843d72f336be26f062049e248df1d3d238893"

PREFIX = "r2:onetriangle-research/inkling-2/mini-to-small/day2-20261208/adapters/semantic-selector-v1"


def file_digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def atomic_write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    os.replace(temporary, path)


def publish(root: Path):
    import fcntl

    lock = (root / "publisher.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((root / "fit-manifest.json").read_text())
    if manifest["selector_sha256"] != CHECKPOINT_SHA or manifest["report_sha256"] != REPORT_SHA:
        raise ValueError("unfrozen semantic fit")
    archive = root / "semantic-selector.tar.gz"
    if file_digest(archive) != manifest["archive_sha256"]:
        raise ValueError("archive hash mismatch")

    def call(args):
        return subprocess.run(args, check=True, capture_output=True).stdout

    def status(stage, **values):
        atomic_write(root / "publication-status.json", dict(stage=stage, time_unix=time.time(), **values))

    try:
        status("uploading_immutable")
        for name in ("semantic-selector.tar.gz", "fit-manifest.json"):
            call(["rclone", "copyto", str(root / name), PREFIX + "/" + name, "--immutable"])
        status("verifying_full_download")
        readback = root / "archive-readback.tar.gz"
        call(["rclone", "copyto", PREFIX + "/semantic-selector.tar.gz", str(readback), "--immutable"])
        if file_digest(readback) != manifest["archive_sha256"]:
            raise ValueError("R2 archive readback differs")
        if call(["rclone", "cat", PREFIX + "/fit-manifest.json"]) != (root / "fit-manifest.json").read_bytes():
            raise ValueError("R2 manifest readback differs")
        receipt = dict(
            status="verified",
            prefix=PREFIX,
            archive_sha256=manifest["archive_sha256"],
            selector_sha256=CHECKPOINT_SHA,
            report_sha256=REPORT_SHA,
            bytes=archive.stat().st_size,
            full_archive_download_verified=True,
            claim="proxy coverage only; answer diagnostic is separate",
        )
        path = root / "publication.json"
        atomic_write(path, receipt)
        call(["rclone", "copyto", str(path), PREFIX + "/publication.json", "--immutable"])
        if call(["rclone", "cat", PREFIX + "/publication.json"]) != path.read_bytes():
            raise ValueError("R2 receipt readback differs")
        readback.unlink()
        status("complete", **receipt)
        return receipt
    except BaseException as error:
        status("failed", error=repr(error))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(publish(args.directory)))


if __name__ == "__main__":
    main()
