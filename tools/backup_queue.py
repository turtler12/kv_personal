#!/usr/bin/env python3
"""Queue completed KV run directories for verified private GitHub backup."""

import argparse
import datetime
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import sqlite3
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import backup_run
import remote_backup
from completed_runs import completed


GIT_URL = "https://github.com/turtler12/kv_personal.git"
STATE = Path(
    os.getenv(
        "KV_BACKUP_STATE",
        Path.home() / "Library/Application Support/KV Personal Backup",
    )
)
SAVER = Path(__file__).with_name("backup_run.py")
SCANNER = Path(__file__).with_name("completed_runs.py")


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def database():
    STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    conn = sqlite3.connect(STATE / "queue.sqlite3", timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE IF NOT EXISTS jobs "
        "(tag TEXT PRIMARY KEY, source TEXT NOT NULL, host TEXT NOT NULL, "
        "status TEXT NOT NULL, updated TEXT NOT NULL, detail TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS branches "
        "(repo TEXT NOT NULL, ref TEXT PRIMARY KEY, verified_sha TEXT, detail TEXT)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS watches "
        "(root TEXT,host TEXT,patterns TEXT,since_ns INTEGER,detail TEXT,"
        "PRIMARY KEY(root,host,patterns))"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS destination (id INTEGER PRIMARY KEY, detail TEXT, checked TEXT)"
    )
    return conn


def watch(conn, args):
    if args.ssh and not re.fullmatch(r"[\w][\w.@-]*", args.ssh):
        raise ValueError("Use an SSH config alias or user@host.")
    if not args.root.startswith("/") or args.root.rstrip("/") == "":
        raise ValueError("Use an absolute project run directory.")
    since = time.time_ns()
    if args.since:
        moment = datetime.datetime.fromisoformat(args.since.replace("Z", "+00:00"))
        if moment.tzinfo is None:
            raise ValueError("Include a timezone in --since.")
        since = int(moment.timestamp() * 1_000_000_000)
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO watches VALUES(?,?,?,?,?)",
            (
                args.root.rstrip("/"),
                args.ssh,
                json.dumps(sorted(args.child)),
                since,
                "registered",
            ),
        )


def discover(conn):
    failures = 0
    for row in conn.execute("SELECT * FROM watches").fetchall():
        key = row["root"], row["host"], row["patterns"]
        try:
            if row["host"]:
                command = shlex.join(
                    [
                        "nice",
                        "-n",
                        "15",
                        "python3",
                        "-",
                        row["root"],
                        row["patterns"],
                        str(row["since_ns"]),
                    ]
                )
                output = subprocess.check_output(
                    [
                        "ssh",
                        "-o",
                        "BatchMode=yes",
                        "-o",
                        "ConnectTimeout=12",
                        "-o",
                        "StrictHostKeyChecking=yes",
                        row["host"],
                        command,
                    ],
                    input=SCANNER.read_bytes(),
                    timeout=150,
                )
                runs = json.loads(output)
            else:
                runs = completed(
                    row["root"], json.loads(row["patterns"]), row["since_ns"]
                )
            with conn:
                for source, stamp in runs:
                    checksum = hashlib.sha256(
                        json.dumps([row["host"], source, stamp]).encode()
                    ).hexdigest()[:18]
                    slug = (
                        re.sub(r"[^a-z0-9]+", "-", Path(source).name.lower()).strip(
                            "-"
                        )[:55]
                        or "run"
                    )
                    tag = "kv-run-" + slug + "-" + checksum
                    conn.execute(
                        "INSERT OR IGNORE INTO jobs VALUES(?,?,?,'queued',?,'')",
                        (tag, source, row["host"], now()),
                    )
            detail = "checked " + now()
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            failures += 1
            detail = "retry " + str(exc)
            print("Watch retry", row["root"], detail, flush=True)
        with conn:
            conn.execute(
                "UPDATE watches SET detail=? WHERE root=? AND host=? AND patterns=?",
                (detail, *key),
            )
    return failures


def enqueue(conn, args):
    if (
        not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,159}", args.tag)
        or ".." in args.tag
    ):
        raise ValueError(
            "Use a release tag containing letters, numbers, dots, underscores or hyphens."
        )
    if args.ssh:
        if not re.fullmatch(r"[\w][\w.@-]*", args.ssh):
            raise ValueError("Use an SSH config alias or user@host.")
        if (
            not args.root.startswith("/")
            or "\n" in args.root
            or args.root.rstrip("/") == ""
        ):
            raise ValueError(
                "Supply the absolute path to a finished run directory on the training machine."
            )
        source = args.root.rstrip("/")
    else:
        path = Path(args.root).expanduser()
        if path.is_symlink() or not path.exists():
            raise ValueError("Supply the actual completed directory or file.")
        source = str(path.resolve(strict=True))
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO jobs VALUES(?,?,?,'queued',?,'')",
            (args.tag, source, args.ssh, now()),
        )
        row = conn.execute("SELECT * FROM jobs WHERE tag=?", (args.tag,)).fetchone()
        if (row["source"], row["host"]) != (source, args.ssh):
            raise ValueError(
                "This tag already belongs to another source. Use a distinct tag."
            )
        # Re-enrollment verifies the source against the published manifest again.
        conn.execute(
            "UPDATE jobs SET status='queued',updated=?,detail='' WHERE tag=?",
            (now(), args.tag),
        )
    print(f"Queued {args.tag}", flush=True)


def remote_mirror(job, folder, verify=False):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    args = [
        "rsync",
        "-rlptc",
        "--delete",
        "--timeout=180",
        "-e",
        "ssh -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=yes",
    ]
    # Only this queue's private staging directory can be on the receiving end of --delete.
    for name in sorted(backup_run.EXCLUDED_DIRECTORIES | backup_run.EXCLUDED_FILES):
        args.extend(["--exclude", name])
    for pattern in ("*.env", ".env.*", "*.pem", "*.key"):
        args.extend(["--exclude", pattern])
    if verify:
        args.extend(["--dry-run", "--itemize-changes"])
    origin = job["host"] + ":" + shlex.quote(job["source"] + "/")
    result = subprocess.run(
        [*args, "--", origin, str(folder) + "/"], check=True, stdout=subprocess.PIPE
    )
    if verify and result.stdout.strip():
        raise ValueError("The remote run is still changing. Retry after it finishes.")


def make_tar(root, inventory, target):
    files, directories, _ = inventory
    with tarfile.open(target, "w", format=tarfile.PAX_FORMAT) as archive:
        for directory in directories:
            item = tarfile.TarInfo(directory["path"])
            item.type = tarfile.DIRTYPE
            item.mode = directory["mode"]
            archive.addfile(item)
        for relative, identity in files.items():
            item = tarfile.TarInfo(relative)
            item.size, item.mode = identity[2], stat.S_IMODE(identity[5]) & 0o777
            with backup_run.source_file(root, relative, identity) as stream:
                archive.addfile(item, stream)
    if backup_run.inventory(root) != inventory:
        raise ValueError("The run changed while packing. Retry once it finishes.")


def remote_layout(job, spool):
    """Persist representation before writing so retries never switch manifests."""
    folder = STATE / "remote-layout"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    receipt = folder / (job["tag"] + ".json")
    info = remote_backup.preflight(job["host"], job["source"])
    free = shutil.disk_usage(STATE).free
    if receipt.exists():
        choice = json.loads(receipt.read_bytes())
        if (choice["host"], choice["source"]) != (job["host"], job["source"]):
            raise ValueError("Remote layout receipt belongs to another source.")
        mode = choice["mode"]
    elif spool.exists():
        # Old in-flight jobs already mirrored before this version was installed.
        mode = "mirror"
    else:
        mode = "stream" if remote_backup.should_stream(info, free) else "mirror"
        github = backup_run.GitHub()
        release = github.release(job["tag"])
        if release:
            # Honor a prior tag even when its local receipt/staging was lost.
            mode = "mirror"
            match = re.match(
                r"^" + backup_run.FORMAT + r"\nManifest SHA256 ([0-9a-f]{64})(?:\n|$)",
                release.get("body", ""),
            )
            if match:
                asset = github.find_asset(github.assets(release), "manifest", match[1])
                if asset:
                    with tempfile.TemporaryDirectory(dir=STATE) as temp:
                        path = Path(temp) / "manifest.json"
                        github.download(asset, path)
                        manifest = json.loads(path.read_bytes())
                        backup_run.validate_manifest(manifest)
                        if (
                            manifest.get("remote_archive", {}).get("format")
                            == "pax-tar-v1"
                        ):
                            mode = "stream"
    if mode not in {"mirror", "stream"}:
        raise ValueError("Unknown persisted remote backup layout.")
    if mode == "mirror" and remote_backup.should_stream(
        info, free, threshold=float("inf")
    ):
        raise ValueError(
            "Insufficient local disk for this legacy mirrored retry. Source and draft are safe. "
            "Use a new tag with tools/remote_backup.py --ssh HOST --root SOURCE --tag NEW_TAG "
            "or free enough local space."
        )
    if not receipt.exists():
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as handle:
            handle.write(
                backup_run.encoded(
                    {"host": job["host"], "source": job["source"], "mode": mode}
                )
            )
            temporary = Path(handle.name)
        temporary.replace(receipt)
    return mode


def process(job):
    source = Path(job["source"])
    spool = STATE / "remote-staging" / job["tag"]
    if job["host"]:
        if remote_layout(job, spool) == "stream":
            remote_backup.publish(job["host"], job["source"], job["tag"], scratch=STATE)
            return "https://github.com/turtler12/kv_personal/releases/tag/" + job["tag"]
        remote_mirror(job, spool)
        remote_mirror(job, spool, verify=True)
        source = spool
    with tempfile.TemporaryDirectory(dir=STATE, prefix="pack-") as staging:
        to_publish = source
        if source.is_dir():
            snapshot = backup_run.inventory(source)
            chunk_size = backup_run.DEFAULT_CHUNK_SIZE
            count = sum(
                (info[2] + chunk_size - 1) // chunk_size
                for info in snapshot[0].values()
            )
            if count + 1 > backup_run.MAX_RELEASE_ASSETS:
                # Keep many small files in one deterministic tar so retries refer to the same release.
                to_publish = Path(staging) / "run-files.tar"
                make_tar(source, snapshot, to_publish)
                for name in snapshot[2]:
                    print("Excluded", name, flush=True)
        subprocess.run(
            [
                sys.executable,
                str(SAVER),
                "publish",
                "--tag",
                job["tag"],
                "--root",
                str(to_publish),
            ],
            check=True,
        )
        if to_publish != source and backup_run.inventory(source) != snapshot:
            raise ValueError(
                "Source changed after packing. Submit the new completed version with a distinct tag."
            )
    if job["host"]:
        remote_mirror(job, spool, verify=True)
        shutil.rmtree(spool)
    return "https://github.com/turtler12/kv_personal/releases/tag/" + job["tag"]


def git(repo, *arguments):
    return subprocess.check_output(
        ["git", "-C", repo, *arguments],
        text=True,
        timeout=240,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    ).strip()


def track(conn, args):
    repo = str(Path(args.repo).resolve(strict=True))
    if not args.branch.startswith(("work/", "experiment/")):
        raise ValueError("Choose a work/ or experiment/ branch for scheduled pushes.")
    git(repo, "check-ref-format", "--branch", args.branch)
    remote = git(repo, "remote", "get-url", "origin")
    if remote.removesuffix(".git") not in (
        GIT_URL[:-4],
        "git@github.com:turtler12/kv_personal",
    ):
        raise ValueError(
            "The working checkout must use turtler12/kv_personal as origin."
        )
    ref = "refs/heads/" + args.branch
    git(repo, "rev-parse", "--verify", ref)
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO branches VALUES(?,?,NULL,'queued')", (repo, ref)
        )
        if (
            conn.execute("SELECT repo FROM branches WHERE ref=?", (ref,)).fetchone()[0]
            != repo
        ):
            raise ValueError("This branch is already tracked in a different checkout.")
    print("Tracking", ref, flush=True)


def push_commits(conn):
    failed = 0
    for row in conn.execute("SELECT * FROM branches").fetchall():
        try:
            sha = git(row["repo"], "rev-parse", "--verify", row["ref"])
            if sha == row["verified_sha"]:
                continue
            backup_run.GitHub()  # Verify current destination visibility before writing.
            # Use the named origin when it resolves to the pinned URL so Git also advances
            # the checkout's tracking ref. A custom push URL must never redirect the backup.
            endpoints = git(
                row["repo"], "remote", "get-url", "--push", "--all", "origin"
            ).splitlines()
            destination = "origin" if endpoints == [GIT_URL] else GIT_URL
            git(row["repo"], "push", destination, sha + ":" + row["ref"])
            remote = git(row["repo"], "ls-remote", "--refs", GIT_URL, row["ref"])
            if remote.split() != [sha, row["ref"]]:
                raise ValueError("Remote verification failed for " + row["ref"])
            with conn:
                conn.execute(
                    "UPDATE branches SET verified_sha=?,detail='verified' WHERE ref=?",
                    (sha, row["ref"]),
                )
            print("Verified", row["ref"], sha, flush=True)
        except (
            OSError,
            ValueError,
            subprocess.SubprocessError,
            backup_run.BackupError,
        ) as exc:
            with conn:
                conn.execute(
                    "UPDATE branches SET detail=? WHERE ref=?", (str(exc), row["ref"])
                )
            failed += 1
            print("Git retry", row["ref"], str(exc), flush=True)
    return failed


def destination_ok(conn):
    try:
        backup_run.GitHub()
        detail, alert = "private", False
    except (
        backup_run.BackupError,
        OSError,
        ValueError,
        subprocess.SubprocessError,
    ) as exc:
        detail, alert = str(exc), isinstance(exc, backup_run.DestinationError)
    previous = conn.execute("SELECT detail FROM destination WHERE id=1").fetchone()
    with conn:
        conn.execute(
            "INSERT OR REPLACE INTO destination VALUES(1,?,?)", (detail, now())
        )
    if detail == "private":
        return True
    print("Backup paused", detail, flush=True)
    if alert and (not previous or previous[0] != detail) and sys.platform == "darwin":
        subprocess.run(
            [
                "osascript",
                "-e",
                'display notification "Check the private GitHub repository. Uploads are paused." with title "KV backup"',
            ],
            check=False,
        )
    return False


def drain(conn):
    # A foreground retry and the scheduled worker may be started at the same moment.
    with (STATE / "worker.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        if not destination_ok(conn):
            return 1
        failed = discover(conn) + push_commits(conn)
        jobs = conn.execute(
            "SELECT * FROM jobs WHERE status != 'verified' ORDER BY updated"
        ).fetchall()
        for job in jobs:
            try:
                detail = process(job)
                status = "verified"
            except (
                OSError,
                ValueError,
                subprocess.SubprocessError,
                backup_run.BackupError,
            ) as exc:
                detail, status = str(exc), "retry"
                failed += 1
            with conn:
                conn.execute(
                    "UPDATE jobs SET status=?,updated=?,detail=? WHERE tag=?",
                    (status, now(), detail, job["tag"]),
                )
            print(job["tag"], status, detail, flush=True)
        return int(bool(failed))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add")
    add.add_argument("--tag", required=True)
    add.add_argument("--root", required=True)
    add.add_argument(
        "--ssh", default="", help="Known SSH host holding the finished run directory"
    )
    branch = sub.add_parser("track")
    branch.add_argument("--repo", required=True)
    branch.add_argument("--branch", required=True)
    watcher = sub.add_parser(
        "watch", help="Discover completed run directories under a project root"
    )
    watcher.add_argument("--root", required=True)
    watcher.add_argument("--ssh", default="")
    watcher.add_argument(
        "--child",
        action="append",
        default=[],
        help="Optional top-level directory glob; repeatable",
    )
    watcher.add_argument(
        "--since", help="Optional initial UTC timestamp; defaults to registration time"
    )
    sub.add_parser("drain")
    sub.add_parser("status")
    args = cli.parse_args()
    with database() as conn:
        if args.command == "add":
            enqueue(conn, args)
        elif args.command == "track":
            track(conn, args)
        elif args.command == "watch":
            watch(conn, args)
        elif args.command == "drain":
            return drain(conn)
        else:
            target = conn.execute("SELECT * FROM destination WHERE id=1").fetchone()
            if target:
                print("destination", target["detail"], target["checked"], sep="\t")
            for row in conn.execute("SELECT * FROM watches ORDER BY host,root"):
                print(
                    "watch",
                    (row["host"] + ":" if row["host"] else "") + row["root"],
                    row["detail"],
                    sep="\t",
                )
            for row in conn.execute("SELECT * FROM branches ORDER BY ref"):
                print(
                    "git",
                    row["ref"],
                    row["verified_sha"] or "-",
                    row["detail"],
                    sep="\t",
                )
            for row in conn.execute("SELECT * FROM jobs ORDER BY updated DESC"):
                print(
                    row["status"], row["tag"], row["updated"], row["detail"], sep="\t"
                )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, sqlite3.Error) as error:
        sys.exit(str(error))
