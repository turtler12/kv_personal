"""CPU-only explicit timing export and receipt-last immutable R2 readback.

The secondary uses the existing restricted results-only rsync route. No model
requests, tensor stores, SSH material, or nonselected host files are exported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess as sp
import tarfile
import time
from pathlib import Path


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def export(root, destination):
    status = root / "status.json"
    outcome = root / "profiles/32768/outcome.json"
    if not status.is_file() or json.loads(status.read_text()).get("stage") != "terminal" or not outcome.is_file():
        return False
    destination.mkdir(parents=True, exist_ok=True)
    receipt = destination / "complete.json"
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old["source_outcome_sha256"] != sha(outcome):
            raise ValueError("published source outcome changed")
        return True
    files = {
        str(p.relative_to(root)): p
        for p in [
            root / "config.json",
            status,
            root / "quality-gate.json",
            root / "quality-audit.log",
            *sorted((root / "profiles/32768").glob("*.json")),
            *sorted((root / "profiles/32768").glob("*.log")),
            *sorted((root / "profiles/32768/measurements").glob("*.json")),
        ]
    }
    # The staged immutable git archive supplies exact executable source.
    files["source-code.tar.gz"] = root / "code.tar.gz"
    for path in files.values():
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing/nonregular selected evidence file")
    temporary = destination / "evidence.tar.tmp"
    with tarfile.open(temporary, "w") as archive:
        for name, source in sorted(files.items()):
            archive.add(source, arcname=name, recursive=False)
    temporary.replace(destination / "evidence.tar")
    save(
        receipt,
        dict(
            format="inkling-selective32k-export-v1",
            archive_sha256=sha(destination / "evidence.tar"),
            archive_bytes=(destination / "evidence.tar").stat().st_size,
            source_outcome_sha256=sha(outcome),
            files={name: dict(sha256=sha(p), bytes=p.stat().st_size) for name, p in files.items()},
            scope="three original32K native/changed-selective pairs, separate four-long quality; no sealed release",
            excluded="tensor stores, secrets, SSH keys",
        ),
    )
    return True


def copy_readback(source, remote):
    sp.run(["rclone", "copyto", "--immutable", "--checksum", str(source), remote], check=True)
    value = hashlib.sha256()
    process = sp.Popen(["rclone", "cat", remote], stdout=sp.PIPE)
    for block in iter(lambda: process.stdout.read(1024 * 1024), b""):
        value.update(block)
    if process.wait() != 0 or value.hexdigest() != sha(source):
        raise ValueError("R2 full readback mismatch")


def publish(config):
    root = Path(config["cache"])
    root.mkdir(parents=True, exist_ok=True)
    if (root / "publication.json").exists():
        return True
    sp.run(
        [
            "rsync",
            "-rt",
            "--partial",
            "--delay-updates",
            "-e",
            config["rsync_ssh"],
            config["primary"] + ":selective-timing-export/",
            str(root) + "/",
        ],
        check=True,
    )
    if not (root / "complete.json").is_file():
        return False
    receipt = json.loads((root / "complete.json").read_text())
    archive = root / "evidence.tar"
    if (
        receipt["format"] != "inkling-selective32k-export-v1"
        or sha(archive) != receipt["archive_sha256"]
        or archive.stat().st_size != receipt["archive_bytes"]
    ):
        raise ValueError("transferred archive differs")
    with tarfile.open(archive) as tar:
        entries = tar.getmembers()
        if len(entries) != len(receipt["files"]) or {m.name for m in entries} != set(receipt["files"]):
            raise ValueError("archive members differ")
        for member in entries:
            if not member.isfile() or Path(member.name).is_absolute() or ".." in Path(member.name).parts:
                raise ValueError("unexpected archive path/type")
            item = receipt["files"][member.name]
            value = hashlib.sha256()
            with tar.extractfile(member) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    value.update(block)
            if member.size != item["bytes"] or value.hexdigest() != item["sha256"]:
                raise ValueError("archive member hash mismatch")
    remote = config["r2"].rstrip("/")
    copy_readback(archive, remote + "/evidence.tar")
    copy_readback(root / "complete.json", remote + "/complete.json")
    result = dict(
        remote=remote,
        archive_sha256=sha(archive),
        manifest_sha256=sha(root / "complete.json"),
        full_archive_and_member_readback_verified=True,
        receipt_last=True,
    )
    save(root / "verified.json", result)
    copy_readback(root / "verified.json", remote + "/verified.json")
    save(root / "publication.json", result)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["export", "publish"])
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    status = Path(config["status"])
    status.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + 172800
    while time.monotonic() < deadline:
        try:
            done = export(Path(config["root"]), Path(config["export"])) if args.mode == "export" else publish(config)
            save(status, dict(stage="complete" if done else "waiting", pid=os.getpid()))
            if done:
                return
        except (OSError, ValueError, sp.CalledProcessError) as error:
            save(status, dict(stage="waiting_or_failed", error=repr(error), pid=os.getpid()))
        time.sleep(30)
    save(status, dict(stage="expired", pid=os.getpid()))


if __name__ == "__main__":
    main()
