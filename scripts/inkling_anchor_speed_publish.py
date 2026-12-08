"""Secondary CPU-only restricted pull; immutable archives and verified receipt last."""

import argparse
import hashlib
import json
import subprocess as sp
import tarfile
import time
from pathlib import Path

from scripts.inkling_selective_timing_publish import copy_readback, save, sha


def publish_cell(directory, remote):
    exported = json.loads((directory / "export-complete.json").read_text())
    archive = directory / "evidence.tar.gz"
    if sha(archive) != exported["archive_sha256"]:
        raise ValueError("transferred archive differs")
    with tarfile.open(archive) as stream:
        entries = stream.getmembers()
        if len(entries) != len(exported["files"]) or {e.name for e in entries} != set(exported["files"]):
            raise ValueError("export archive members differ")
        for entry in entries:
            if not entry.isfile() or Path(entry.name).is_absolute() or ".." in Path(entry.name).parts:
                raise ValueError("unsafe exported archive")
            if hashlib.sha256(stream.extractfile(entry).read()).hexdigest() != exported["files"][entry.name]:
                raise ValueError("exported member hash differs")
    copy_readback(archive, remote + "/evidence.tar.gz")
    complete = dict(
        exported,
        readback_verified=True,
        archive=remote + "/evidence.tar.gz",
        archive_file="evidence.tar.gz",
        published_unix=time.time(),
    )
    save(directory / "complete.json", complete)
    copy_readback(directory / "complete.json", remote + "/complete.json")
    save(
        directory / "publication.json",
        dict(readback_verified=True, complete_sha256=sha(directory / "complete.json"), archive_sha256=sha(archive)),
    )
    return complete


def run(config):
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    pending = {"131072", "262144", "service64"}
    while pending:
        for cell in sorted(pending):
            destination = root / cell
            destination.mkdir(exist_ok=True)
            if (destination / "publication.json").exists():
                pending.remove(cell)
                continue
            command = [
                "rsync",
                "-rt",
                "--partial",
                "-e",
                config["ssh"],
                config["source"].rstrip("/") + "/" + cell + "/",
                str(destination) + "/",
            ]
            result = sp.run(command, stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
            (root / "last-pull.log").write_text(result.stdout)
            if result.returncode or not (destination / "export-complete.json").exists():
                continue
            publish_cell(destination, config["archive"].rstrip("/") + "/" + cell)
            pending.remove(cell)
        save(root / "status.json", dict(stage="waiting" if pending else "complete", pending=sorted(pending)))
        if pending:
            time.sleep(30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    run(json.loads(a.config.read_text()))
