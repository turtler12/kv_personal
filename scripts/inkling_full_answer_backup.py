"""Bounded, read-back-verified R2 backup of full-answer evidence, never raw logits.

Run outside the training container with its existing private rclone credentials.
Only named evidence classes and committed selected serving checkpoints qualify.
"""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

REMOTE = "r2:onetriangle-research/inkling-2/mini-to-small/full-answer-distillation-20261210/run"


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            result.update(block)
    return result.hexdigest()


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def candidates(root):
    """Allowlist excludes optimizer states, teacher answers/features/logits .pt."""
    paths = set()
    for pattern in ("*-job.json", "*-status.json", "*-process.json", "donor-ready.json", "*.log",
                    "logs/*.log", "prepared/*/*.json", "train/*/*.json"):
        paths.update(root.glob(pattern))
    for phase in ("canary", "pilot", "full"):
        selected = root / "train" / phase / "selected"
        index, weights = selected / "index.json", selected / "weights.pt"
        if index.is_file() and weights.is_file():
            meta = json.loads(index.read_text())
            if not meta.get("complete") or sha(weights) != meta.get("weights_sha256"):
                raise ValueError("selected serving checkpoint is not committed")
            paths.update((index, weights))
    return sorted((p for p in paths if p.is_file() and not p.is_symlink()
                   and p.resolve().is_relative_to(root.resolve())),
                  key=lambda p: (p.name == "index.json", str(p)))


def upload(rclone, local, remote, expected):
    subprocess.run([rclone, "copyto", str(local), remote, "--retries", "3", "--low-level-retries", "3"],
                   check=True, timeout=600, stdout=subprocess.DEVNULL)
    result = hashlib.sha256()
    # Stream read-back rather than loading selected weights into RAM.
    with subprocess.Popen([rclone, "cat", remote, "--retries", "3", "--low-level-retries", "3",
                           "--contimeout", "10s", "--timeout", "60s"], stdout=subprocess.PIPE) as proc:
        for block in iter(lambda: proc.stdout.read(1024**2), b""):
            result.update(block)
        if proc.wait(timeout=600) or result.hexdigest() != expected:
            raise ValueError("R2 read-back hash mismatch")


def cycle(root, state, rclone, previous):
    receipt = dict(format="inkling-full-answer-backup-v1", remote=REMOTE, verified_at=time.time(),
                   root=str(root), files=dict(previous.get("files", {})), errors=[],
                   scope="job status/logs, preparation receipts, training evidence and selected serving weights; no raw logits")
    with tempfile.TemporaryDirectory(prefix="snapshot-", dir=state) as folder:
        folder = Path(folder)
        for source in candidates(root):
            name = source.relative_to(root).as_posix()
            try:
                size = source.stat().st_size
                if size > 256 * 1024**2:
                    raise ValueError("artifact exceeds 256 MiB evidence limit")
                snapshot = folder / "artifact"
                # Freeze one bounded prefix of append-only logs and the current
                # complete inode of atomically published JSON/checkpoint files.
                with source.open("rb") as src, snapshot.open("wb") as dst:
                    remaining = size
                    while remaining:
                        block = src.read(min(1024**2, remaining))
                        if not block:
                            raise ValueError("artifact shrank while snapshotting")
                        dst.write(block)
                        remaining -= len(block)
                checksum = sha(snapshot)
                if receipt["files"].get(name, {}).get("sha256") == checksum:
                    continue
                upload(rclone, snapshot, REMOTE + "/" + name, checksum)
                receipt["files"][name] = dict(sha256=checksum, bytes=size, verified_at=time.time())
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                receipt["errors"].append(dict(path=name, error=type(exc).__name__))
        receipt["complete_scan"] = not receipt["errors"]
        local = state / "receipt.json"
        write(local, receipt)
        upload(rclone, local, REMOTE + "/backup-receipt.json", sha(local))
        write(state / "remote-receipt-verified.json", dict(receipt_sha256=sha(local), verified_at=time.time(),
                                                         files=len(receipt["files"]), errors=receipt["errors"]))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--rclone", default="/home/ubuntu/.local/bin/rclone")
    parser.add_argument("--hours", type=float, default=72)
    parser.add_argument("--interval", type=float, default=60)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if not 24 < args.hours <= 168 or not 10 <= args.interval <= 600:
        parser.error("backup duration must exceed24h and not exceed7d; interval10–600s")
    args.root, args.state = args.root.resolve(), args.state.resolve()
    if args.state.is_relative_to(args.root):
        parser.error("backup state must be outside the training tree")
    args.state.mkdir(parents=True, exist_ok=True)
    with (args.state / "watcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = time.time() + args.hours * 3600
        write(args.state / "watcher.json", dict(pid=os.getpid(), root=str(args.root), remote=REMOTE,
                                               started=time.time(), deadline=deadline, interval=args.interval))
        previous = json.loads((args.state / "receipt.json").read_text()) if (args.state / "receipt.json").exists() else {}
        while time.time() < deadline:
            try:
                previous = cycle(args.root, args.state, args.rclone, previous)
                print(json.dumps(dict(verified_files=len(previous["files"]), errors=previous["errors"], utc=time.time())), flush=True)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                write(args.state / "last-error.json", dict(error=type(exc).__name__, utc=time.time()))
                print(json.dumps(dict(error=type(exc).__name__, utc=time.time())), flush=True)
            if args.once:
                break
            time.sleep(min(args.interval, max(0, deadline - time.time())))
        write(args.state / "stopped.json", dict(utc=time.time(), reason="once" if args.once else "deadline"))


if __name__ == "__main__":
    main()
