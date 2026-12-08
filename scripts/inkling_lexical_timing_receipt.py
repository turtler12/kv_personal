"""CPU-only full-member readback receipt for an already completed timing archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tarfile
import time
from pathlib import Path

from scripts.inkling_confirmation_release import sha
from scripts.inkling_confirmation_run import publish_file, save


def publish(root):
    status = json.loads((root / "status.json").read_text())
    if status["stage"] != "complete":
        raise ValueError("timing is not complete")
    archive = root / "paired-panel.tar.gz"
    if sha(archive) != status["sha256"]:
        raise ValueError("timing archive/status mismatch")
    downloaded = root / "paired-panel-readback.tar.gz"
    subprocess.run(["rclone", "copyto", status["r2"], str(downloaded), "--immutable"], check=True)
    if sha(downloaded) != sha(archive):
        raise ValueError("remote timing readback differs")
    files = {}
    with tarfile.open(downloaded) as stream:
        for entry in stream.getmembers():
            if (
                not entry.isfile()
                or Path(entry.name).is_absolute()
                or ".." in Path(entry.name).parts
                or entry.name in files
            ):
                raise ValueError("unsafe/duplicate timing archive member")
            files[entry.name] = hashlib.sha256(stream.extractfile(entry).read()).hexdigest()
    receipt = dict(
        readback_verified=True,
        archive_sha256=sha(archive),
        files=files,
        remote_archive=status["r2"],
        full_archive_and_member_readback_verified=True,
        receipt_last=True,
    )
    target = status["r2"].rsplit("/", 1)[0] + "/verified.json"
    if (root / "verified.json").exists():
        if json.loads((root / "verified.json").read_text()) != receipt:
            raise ValueError("existing timing receipt differs")
    else:
        save(root / "verified.json", receipt, exclusive=True)
    publish_file(root / "verified.json", target)
    print(json.dumps(dict(receipt=target, receipt_sha256=sha(root / "verified.json"))), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    while True:
        try:
            status = json.loads((a.root / "status.json").read_text())
            if status["stage"] == "complete":
                break
            if status["stage"] == "failed":
                raise ValueError("timing ended without a complete panel")
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        time.sleep(30)
    publish(a.root)


if __name__ == "__main__":
    main()
