"""Bounded, read-back-verified R2 backup of full-answer evidence, never raw logits.

Run outside the training container with its existing private rclone credentials.
Only named evidence classes and committed selected serving checkpoints qualify.
"""
import argparse
import fcntl
import hashlib
import json
import os
import pickle
import re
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


def postpilot_candidates(root):
    """Only scored outputs and named gate records from the actual postpilot runner."""
    paths = set()
    for pattern in ("gate.json", "status.json", "pilot-pin.json", "paired-answers.jsonl",
                    "queue-config.json", "queue/queue.json", "queue/progress.json",
                    "queue/case-*/summary.json", "queue/case-*/progress.json",
                    "queue/case-*/*/responses/mapped/*.json",
                    "joined-native-full/*/paired.jsonl", "joined-native-full/*/index.json",
                    "joined-parent/*/paired.jsonl", "joined-parent/*/index.json",
                    "joined-candidate/*/paired.jsonl", "joined-candidate/*/index.json"):
        paths.update(root.glob(pattern))
    return sorted(p for p in paths if p.is_file() and not p.is_symlink()
                  and p.resolve().is_relative_to(root.resolve()))


def teacher_answers(root, state):
    """Export only receipt-verified native answer records, never arbitrary tensors."""
    answers = root / "prepared" / "answers"
    destination = state / "teacher-answers"
    destination.mkdir(exist_ok=True)
    exported, errors = [], []
    for proof in sorted(answers.glob("*.json")):
        if not re.fullmatch(r"[0-9a-f]{64}", proof.stem):
            continue
        name = "teacher-answers/" + proof.name
        try:
            source = proof.with_suffix(".pt")
            if any(p.is_symlink() or not p.resolve().is_relative_to(answers.resolve()) for p in (proof, source)):
                raise ValueError("teacher answer escapes its stage directory")
            receipt = json.loads(proof.read_text())
            uid_digest = hashlib.sha256(json.dumps(receipt["uid"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            if (proof.stem != uid_digest or receipt["spec"].get("stage") != "answers"
                    or source.stat().st_size > 2 * 1024**2 or sha(source) != receipt["sha256"]):
                raise ValueError("teacher answer identity, size or hash mismatch")
            output = destination / proof.name
            proof_sha = sha(proof)
            if not output.exists() or json.loads(output.read_text()).get("receipt_sha256") != proof_sha:
                import torch

                value = torch.load(source, map_location="cpu", weights_only=True)
                if (not isinstance(value, dict) or set(value) != {"answer_ids", "text", "finish_reason"}
                        or not isinstance(value["answer_ids"], list) or not 0 < len(value["answer_ids"]) <= 1024
                        or not all(type(i) is int and i >= 0 for i in value["answer_ids"])
                        or not isinstance(value["text"], str)
                        or value["finish_reason"] is not None and not isinstance(value["finish_reason"], str)):
                    raise ValueError("teacher artifact is not a textual native answer")
                write(output, dict(uid=receipt["uid"], input_ids_sha256=receipt["input_ids_sha256"],
                                   source_sha256=receipt["sha256"], receipt_sha256=proof_sha,
                                   spec=receipt["spec"], **value))
            exported.append((name, output))
        except (OSError, ValueError, KeyError, RuntimeError, ImportError, TypeError, pickle.UnpicklingError) as exc:
            errors.append(dict(path=name, error=type(exc).__name__))
    return exported, errors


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


def cycle(root, state, rclone, previous, *, postpilot=None):
    receipt = dict(format="inkling-full-answer-backup-v1", remote=REMOTE, verified_at=time.time(),
                   root=str(root), files=dict(previous.get("files", {})), errors=[],
                   scope="job evidence, selected serving weights, native teacher answer JSON, and named postpilot QA/gates; no raw logits")
    sources = [(p.relative_to(root).as_posix(), p) for p in candidates(root)]
    answers, errors = teacher_answers(root, state)
    sources.extend(answers)
    receipt["errors"].extend(errors)
    if postpilot is not None:
        sources.extend(("postpilot/" + p.relative_to(postpilot).as_posix(), p) for p in postpilot_candidates(postpilot))
    with tempfile.TemporaryDirectory(prefix="snapshot-", dir=state) as folder:
        folder = Path(folder)
        for name, source in sources:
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
    parser.add_argument("--postpilot", type=Path)
    parser.add_argument("--rclone", default="/home/ubuntu/.local/bin/rclone")
    parser.add_argument("--hours", type=float, default=72)
    parser.add_argument("--interval", type=float, default=60)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if not 24 < args.hours <= 168 or not 10 <= args.interval <= 600:
        parser.error("backup duration must exceed24h and not exceed7d; interval10–600s")
    args.root, args.state = args.root.resolve(), args.state.resolve()
    if args.postpilot:
        args.postpilot = args.postpilot.resolve()
        if args.postpilot != args.root.parent / "postpilot":
            parser.error("postpilot must be the named sibling of the training job")
    if args.state.is_relative_to(args.root):
        parser.error("backup state must be outside the training tree")
    args.state.mkdir(parents=True, exist_ok=True)
    with (args.state / "watcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = json.loads((args.state / "watcher.json").read_text()) if (args.state / "watcher.json").exists() else {}
        if prior and (prior["root"] != str(args.root) or prior["remote"] != REMOTE):
            raise ValueError("backup restart identity differs")
        deadline = prior.get("deadline", time.time() + args.hours * 3600)
        write(args.state / "watcher.json", dict(pid=os.getpid(), root=str(args.root), remote=REMOTE,
                                               started=prior.get("started", time.time()), restarted=time.time(),
                                               deadline=deadline, interval=args.interval,
                                               postpilot=str(args.postpilot) if args.postpilot else None))
        previous = json.loads((args.state / "receipt.json").read_text()) if (args.state / "receipt.json").exists() else {}
        while time.time() < deadline:
            try:
                previous = cycle(args.root, args.state, args.rclone, previous, postpilot=args.postpilot)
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
