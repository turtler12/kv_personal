#!/usr/bin/env python3
"""Stream a finished SSH run into verified release chunks, keeping credentials local.

Usage: python3 tools/remote_backup.py --ssh HOST --root /finished/run --tag TAG
Restore with backup_run.py restore; extract the resulting run-files.tar into a
new directory. A retry rehashes the source and reuses already verified chunks.
Local disk usage is one adaptive chunk (256–1,920 MiB) plus small metadata.
"""

import argparse
import contextlib
import hashlib
import inspect
from functools import cache
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import subprocess
import tarfile
import tempfile

import backup_run as backup

STREAM_THRESHOLD = 8 * 1024**3
DISK_RESERVE = 2 * 1024**3


class TarDigest:
    """A bounded-memory tar sink which records hashes at fixed byte boundaries."""

    def __init__(self, chunk_size):
        self.chunk_size = chunk_size
        self.total = hashlib.sha256()
        self.digest = hashlib.sha256()
        self.size = self.used = 0
        self.chunks = []

    def write(self, data):
        self.total.update(data)
        self.size += len(data)
        view = memoryview(data)
        while view:
            part = view[: self.chunk_size - self.used]
            self.digest.update(part)
            self.used += len(part)
            view = view[len(part) :]
            if self.used == self.chunk_size:
                self.finish_chunk()
        return len(data)

    def finish_chunk(self):
        if self.used:
            self.chunks.append({"sha256": self.digest.hexdigest(), "bytes": self.used})
            self.digest, self.used = hashlib.sha256(), 0


def write_tar(root, snapshot, output):
    # Deterministic ordering and metadata; no timestamps,
    # host ownership, absolute names, or symlink traversal enter the archive.
    if backup.encoded(backup.inventory(root)) != backup.encoded(snapshot):
        raise backup.BackupError("Remote source changed before streaming.")
    with tarfile.open(fileobj=output, mode="w|", format=tarfile.PAX_FORMAT) as archive:
        for entry in snapshot[1]:
            backup.safe_relative(entry["path"])
            item = tarfile.TarInfo(entry["path"])
            item.type, item.mode = tarfile.DIRTYPE, entry["mode"]
            archive.addfile(item)
        for relative, identity in sorted(snapshot[0].items()):
            backup.safe_relative(relative)
            item = tarfile.TarInfo(relative)
            item.size, item.mode = identity[2], stat.S_IMODE(identity[5]) & 0o777
            with backup.source_file(root, relative, tuple(identity)) as source:
                archive.addfile(item, source)
    if backup.encoded(backup.inventory(root)) != backup.encoded(snapshot):
        raise backup.BackupError(
            "Remote source changed while streaming; draft retained."
        )


def remote_worker():
    import sys

    args = json.load(sys.stdin)
    root = Path(args["root"])
    if root.is_symlink() or root.resolve(strict=True) != root or not root.is_dir():
        raise backup.BackupError(
            "Supply the actual absolute remote directory, without symlinks."
        )
    snapshot = backup.inventory(root)
    if args["mode"] == "preflight":
        # Include PAX name records and tar padding in the conservative estimate.
        estimate = sum(
            info[2] + 4096 + len(name.encode()) * 2
            for name, info in snapshot[0].items()
        )
        estimate += (
            sum(4096 + len(entry["path"].encode()) * 2 for entry in snapshot[1]) + 10240
        )
        print(
            json.dumps(
                {
                    "bytes": sum(info[2] for info in snapshot[0].values()),
                    "tar_estimate": estimate,
                }
            )
        )
    elif args["mode"] == "inspect":
        sink = TarDigest(args["chunk_size"])
        write_tar(root, snapshot, sink)
        sink.finish_chunk()
        manifest = {
            "format": backup.FORMAT,
            "repository": backup.REPOSITORY,
            "chunk_bytes": args["chunk_size"],
            "directories": [],
            "excluded_paths": snapshot[2],
            "remote_archive": {
                "format": "pax-tar-v1",
                "files": len(snapshot[0]),
                "restore": "Extract run-files.tar into a new directory.",
            },
            "files": [
                {
                    "path": "run-files.tar",
                    "mode": 0o600,
                    "bytes": sink.size,
                    "sha256": sink.total.hexdigest(),
                    "chunks": sink.chunks,
                }
            ],
        }
        print(json.dumps({"manifest": manifest, "snapshot": snapshot}))
    elif args["mode"] == "verify":
        if backup.encoded(snapshot) != backup.encoded(args["snapshot"]):
            raise backup.BackupError(
                "Remote source changed during upload; draft retained."
            )
        print("verified")
    elif args["mode"] == "stream":
        write_tar(root, args["snapshot"], sys.stdout.buffer)
    else:
        raise backup.BackupError("Unknown remote operation.")


@cache
def remote_program():
    # Send only stdlib inspection code. No installed dependencies, credentials,
    # persistent helper files, or write access are needed on the training host.
    names = (
        "BackupError",
        "encoded",
        "fingerprint",
        "excluded",
        "inventory",
        "source_file",
        "safe_relative",
    )
    source = "import contextlib, hashlib, json, os, stat, tarfile, types\nfrom pathlib import Path, PurePosixPath\n"
    for name in ("FORMAT", "REPOSITORY", "EXCLUDED_DIRECTORIES", "EXCLUDED_FILES"):
        source += name + " = " + repr(getattr(backup, name)) + "\n"
    source += "\n".join(inspect.getsource(getattr(backup, name)) for name in names)
    source += "\nbackup = types.SimpleNamespace(**globals())\n"
    source += "\n".join(
        inspect.getsource(item) for item in (TarDigest, write_tar, remote_worker)
    )
    source += "\nremote_worker()\n"
    compile(source, "<kv-remote-backup>", "exec")
    return source


# A scheduled worker can outlive a simultaneous tooling upgrade. Freeze its remote
# reader while its imported Python functions still match the files on disk.
remote_program()


@contextlib.contextmanager
def remote_pipe(host, root, mode, **parameters):
    if not re.fullmatch(r"[\w][\w.@-]*", host):
        raise backup.BackupError("Use an SSH config alias or user@host.")
    if not root.startswith("/") or root.rstrip("/") == "" or "\n" in root:
        raise backup.BackupError("Supply an absolute finished remote run directory.")
    command = shlex.join(["nice", "-n", "15", "python3", "-c", remote_program()])
    process = subprocess.Popen(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ConnectTimeout=15",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            host,
            command,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        # Even an SSH config with broad SendEnv must not forward GitHub tokens.
        env={
            key: value
            for key, value in os.environ.items()
            if key not in {"GH_TOKEN", "GITHUB_TOKEN"}
        },
    )
    try:
        process.stdin.write(backup.encoded({"root": root, "mode": mode, **parameters}))
        process.stdin.close()
        yield process.stdout
        if process.wait() != 0:
            raise backup.BackupError(
                "Remote source inspection/stream failed; draft retained."
            )
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if not process.stdin.closed:
            process.stdin.close()


def preflight(host, root):
    with remote_pipe(host, root, "preflight") as stream:
        data = stream.read()
    return json.loads(data)


def should_stream(info, free, threshold=STREAM_THRESHOLD, reserve=DISK_RESERVE):
    # Mirroring plus the existing many-file tar packing can require two copies.
    return info["bytes"] >= threshold or 2 * info["tar_estimate"] + reserve > free


def publish(host, root, tag, scratch=None, github=None, chunk_size=None):
    github = github or backup.GitHub()
    if chunk_size is None:
        chunk_size = backup.previous_chunk_size(
            github, tag, scratch, archive_format="pax-tar-v1"
        )
        if chunk_size is None:
            chunk_size = backup.choose_chunk_size(preflight(host, root)["tar_estimate"])
    if type(chunk_size) is not int or not 0 < chunk_size <= backup.MAX_CHUNK_SIZE:
        raise backup.BackupError("Invalid chunk size.")
    if (
        shutil.disk_usage(scratch or tempfile.gettempdir()).free
        < chunk_size + DISK_RESERVE
    ):
        raise backup.BackupError(
            "Insufficient free disk for one chunk plus the 2 GiB safety reserve."
        )
    with remote_pipe(host, root, "inspect", chunk_size=chunk_size) as stream:
        plan_data = stream.read()
    plan = json.loads(plan_data)
    manifest = plan["manifest"]
    backup.validate_manifest(manifest)
    data = backup.encoded(manifest)
    digest = hashlib.sha256(data).hexdigest()
    required = {(c["sha256"], c["bytes"]) for c in manifest["files"][0]["chunks"]}
    if len(required) + 1 > backup.MAX_RELEASE_ASSETS:
        raise backup.BackupError(
            "Packed run exceeds the 1,000-asset release limit; split the source into tagged runs."
        )
    release = github.obtain_release(tag, digest)
    assets = github.assets(release)
    required_assets = [("manifest", digest, len(data))] + [
        ("chunk", sha, size) for sha, size in required
    ]
    if (
        len(assets)
        + sum(github.find_asset(assets, *item) is None for item in required_assets)
        > backup.MAX_RELEASE_ASSETS
    ):
        raise backup.BackupError(
            "Existing draft has insufficient asset capacity; use a new tag."
        )
    with tempfile.TemporaryDirectory(
        prefix="kv-remote-chunk-", dir=scratch
    ) as directory:
        temporary = Path(directory)
        path = temporary / "manifest.json"
        path.write_bytes(data)
        github.upload(release, path, "manifest", digest, len(data), assets)
        path = temporary / "chunk.bin"
        total = hashlib.sha256()
        with remote_pipe(host, root, "stream", snapshot=plan["snapshot"]) as stream:
            chunks = manifest["files"][0]["chunks"]
            for number, chunk in enumerate(chunks, 1):
                missing = (
                    github.find_asset(assets, "chunk", chunk["sha256"], chunk["bytes"])
                    is None
                )
                chunk_digest, remaining = hashlib.sha256(), chunk["bytes"]
                with path.open("wb") as output:
                    while remaining:
                        block = stream.read(min(backup.BLOCK_SIZE, remaining))
                        if not block:
                            raise backup.BackupError(
                                "Remote tar stream was truncated; draft retained."
                            )
                        chunk_digest.update(block)
                        total.update(block)
                        if missing:
                            output.write(block)
                        remaining -= len(block)
                if chunk_digest.hexdigest() != chunk["sha256"]:
                    raise backup.BackupError(
                        "Remote source content changed; draft retained. Use a new tag for a new snapshot."
                    )
                if missing:
                    github.upload(
                        release, path, "chunk", chunk["sha256"], chunk["bytes"], assets
                    )
                path.unlink()
                print("Verified remote chunk %d/%d" % (number, len(chunks)), flush=True)
            if stream.read(1) or total.hexdigest() != manifest["files"][0]["sha256"]:
                raise backup.BackupError(
                    "Remote tar differs from inspected snapshot; draft retained."
                )
        # Exiting the pipe successfully proves the remote post-stream inventory check.
    with remote_pipe(host, root, "verify", snapshot=plan["snapshot"]) as stream:
        if stream.read().strip() != b"verified":
            raise backup.BackupError("Remote final source verification failed.")
    backup.verify_assets(manifest, digest, len(data), github.assets(release), github)
    if release["draft"]:
        github.require_private()
        release = github.request(
            "PATCH", release["url"], json={"draft": False, "make_latest": "false"}
        ).json()
    if release["draft"]:
        raise backup.BackupError("Release remains a draft.")
    github.require_private()
    print("Published verified streamed backup " + release["html_url"], flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument(
        "--scratch", type=Path, help="Existing local scratch directory (one chunk)"
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", args.tag):
        parser.error("Use a simple release tag of at most 128 characters.")
    try:
        publish(args.ssh, args.root, args.tag, args.scratch)
    except (
        backup.BackupError,
        OSError,
        ValueError,
        subprocess.SubprocessError,
    ) as error:
        parser.exit(1, "Backup error: " + str(error) + "\n")


if __name__ == "__main__":
    main()
