from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import stage_post_native_handoff as tool
from campaigns.qwen38_flagship_hillclimb_20261122.write_preserved_root_checksums import write_record

REL = Path("results/parity_demo@off/mapped/sender__receiver/result.jsonl")
SHARD = REL.with_name("result.shard0.jsonl")
REMOTE_BASE = "/lambda/work/results/parity_demo@off/mapped/sender__receiver/result.jsonl"
REMOTE_SHARD = "/lambda/work/results/parity_demo@off/mapped/sender__receiver/result.shard0.jsonl"


def _line(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


class FakeRemote:
    def __init__(self, root: Path, *, mutate_after_copy: bool = False) -> None:
        self.root = root
        self.calls: list[list[str]] = []
        self.mutate_after_copy = mutate_after_copy
        self.remote_reads = 0

    def path(self, remote: str) -> Path:
        return self.root / remote.lstrip("/")

    def completed(self, argv: list[str], stdout: str = "", stderr: str = "", code: int = 0):
        return subprocess.CompletedProcess(argv, code, stdout, stderr)

    def __call__(self, argv, **_kwargs):
        argv = list(argv)
        self.calls.append(argv)
        if argv[0] == "ssh":
            command = argv[3]
            words = shlex.split(command)
            if words[:2] == ["sha256sum", "--"]:
                remote = words[2]
                self.remote_reads += 1
                path = self.path(remote)
                if self.mutate_after_copy and self.remote_reads == 3:
                    path.write_bytes(path.read_bytes() + b"changed\n")
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                return self.completed(argv, f"{digest}  {remote}\n")
            if command.startswith("test ! -e"):
                staging = words[-1]
                self.path(staging).mkdir(parents=True)
                return self.completed(argv)
            if words[0] == "mv":
                staging, remote_root = words[2], words[3]
                shutil.move(self.path(staging), self.path(remote_root))
                remote_record = words[8]
                source = self.path(remote_root)
                files = tool._inventory(source)
                digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                record = {"format": "qwen38-preserved-root-checksums-v1", "root": remote_root, "files": files, "inventory_sha256": digest}
                record_path = self.path(remote_record)
                record_path.parent.mkdir(parents=True, exist_ok=True)
                record_path.write_text(json.dumps(record) + "\n")
                return self.completed(argv)
            raise AssertionError(f"unexpected ssh command: {command}")
        if argv[0] == "scp":
            recursive = "-r" in argv
            source, destination = argv[-2:]
            if source.startswith("lambda-test:"):
                shutil.copy2(self.path(source.split(":", 1)[1]), Path(destination))
            elif destination.startswith("lambda-test:"):
                remote = self.path(destination.split(":", 1)[1].rstrip("/"))
                if recursive:
                    remote.mkdir(parents=True, exist_ok=True)
                    for child in Path(source.removesuffix("/.")).iterdir():
                        target = remote / child.name
                        shutil.copytree(child, target) if child.is_dir() else shutil.copy2(child, target)
                else:
                    remote.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, remote)
            else:
                raise AssertionError(f"unexpected scp: {argv}")
            return self.completed(argv)
        raise AssertionError(f"unexpected command: {argv}")


def _fixture(tmp_path: Path, *, mutate_after_copy: bool = False):
    remote = tmp_path / "remote"
    fake = FakeRemote(remote, mutate_after_copy=mutate_after_copy)
    base = _line({"header": {"format": "kvt-result-v1", "result_key": "result"}})
    header = _line({"header": {"format": "kvt-result-v1", "result_key": "result", "shard": 0}})
    lambda_row = _line({"rid": "a|first", "text": "lambda"})
    h200_row = _line({"rid": "b|first", "text": "h200"})
    for path, data in ((REMOTE_BASE, base), (REMOTE_SHARD, header + lambda_row)):
        fake.path(path).parent.mkdir(parents=True, exist_ok=True)
        fake.path(path).write_bytes(data)

    evidence = tmp_path / "evidence"
    (evidence / SHARD).parent.mkdir(parents=True)
    (evidence / SHARD).write_bytes(header + h200_row)
    evidence_record = tmp_path / "evidence-record.json"
    write_record(evidence, evidence_record)
    native = tmp_path / "native"
    native.mkdir()
    (native / "native.jsonl").write_text("native\n")
    native_record = tmp_path / "native-record.json"
    write_record(native, native_record)
    data = tmp_path / "data"
    data.mkdir()
    (data / "items.json").write_text("{}\n")
    tokcache = tmp_path / "tokcache"
    tokcache.mkdir()
    (tokcache / "cache.bin").write_bytes(b"tokens")
    args = argparse.Namespace(
        lambda_host="lambda-test", lambda_base=REMOTE_BASE, lambda_shard=REMOTE_SHARD,
        lambda_snapshot_root=tmp_path / "snapshot", h200_evidence_root=evidence,
        h200_evidence_record=evidence_record, native_root=native, native_record=native_record,
        data_root=data, tokcache_root=tokcache, partial_mapped_root=tmp_path / "partial",
        acceleration_root=tmp_path / "acceleration", remote_native_root="/lambda/canonical/native",
        remote_native_record="/lambda/canonical/native-checksums.json", report=tmp_path / "handoff.json",
    )
    return args, fake


def test_stages_complete_handoff_without_launch_stop_or_symlinks(tmp_path: Path) -> None:
    args, fake = _fixture(tmp_path)
    source_before = {path: path.read_bytes() for root in (args.native_root, args.h200_evidence_root, args.data_root, args.tokcache_root) for path in root.rglob("*") if path.is_file()}

    report = tool.stage(args, run=fake)

    assert report["handoff_ready"] is True
    assert report["no_launch"] is True
    assert report["lambda_stop_attempted"] is False
    assert report["source_immutability_verified"] is True
    assert args.report.exists()
    assert (args.partial_mapped_root / SHARD).read_bytes().count(b'"rid"') == 2
    assert (args.acceleration_root / "data/items.json").read_text() == "{}\n"
    assert (args.acceleration_root / "tokcache/cache.bin").read_bytes() == b"tokens"
    assert not any(path.is_symlink() for path in args.acceleration_root.rglob("*"))
    assert source_before == {path: path.read_bytes() for path in source_before}
    flattened = "\n".join(" ".join(call) for call in fake.calls).lower()
    assert "kill" not in flattened and "stop" not in flattened and "recovery" not in flattened
    assert not any(call[0] not in {"ssh", "scp"} for call in fake.calls)


def test_fails_closed_when_lambda_changes_between_checksums(tmp_path: Path) -> None:
    args, fake = _fixture(tmp_path, mutate_after_copy=True)

    with pytest.raises(tool.StagingError, match="changed during"):
        tool.stage(args, run=fake)

    assert not args.partial_mapped_root.exists()
    assert not args.acceleration_root.exists()
    assert not args.report.exists()
    assert not fake.path(args.remote_native_root).exists()


def test_rejects_bad_local_preservation_before_any_remote_command(tmp_path: Path) -> None:
    args, fake = _fixture(tmp_path)
    (args.native_root / "native.jsonl").write_text("tampered\n")

    with pytest.raises(tool.StagingError, match="no longer matches"):
        tool.stage(args, run=fake)

    assert fake.calls == []
