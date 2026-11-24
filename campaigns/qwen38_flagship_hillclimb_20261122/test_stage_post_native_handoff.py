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
LAMBDA_HOST = "68.209.74.213"
H200_HOST = "root@205.196.19.59"
H200_PORT = 11528


def _line(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


class FakeTwoHostRemote:
    def __init__(self, root: Path, *, mutate_after_copy: bool = False) -> None:
        self.roots = {LAMBDA_HOST: root / "lambda", H200_HOST: root / "h200"}
        self.calls: list[list[str]] = []
        self.mutate_after_copy = mutate_after_copy
        self.lambda_reads = 0

    def path(self, host: str, remote: str) -> Path:
        return self.roots[host] / remote.lstrip("/")

    @staticmethod
    def completed(argv: list[str], stdout: str = "", stderr: str = "", code: int = 0):
        return subprocess.CompletedProcess(argv, code, stdout, stderr)

    @staticmethod
    def endpoint(value: str) -> tuple[str, str] | None:
        for host in (LAMBDA_HOST, H200_HOST):
            prefix = f"{host}:"
            if value.startswith(prefix):
                return host, value.removeprefix(prefix)
        return None

    def _write_record(self, host: str, root: str, record: str) -> None:
        files = tool._inventory(self.path(host, root))
        digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        target = self.path(host, record)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"format": "qwen38-preserved-root-checksums-v1", "root": root, "files": files, "inventory_sha256": digest}) + "\n")

    def __call__(self, argv, **_kwargs):
        argv = list(argv)
        self.calls.append(argv)
        if argv[0] == "ssh":
            host, command = argv[-2:]
            words = shlex.split(command)
            if words[:2] == ["sha256sum", "--"]:
                assert host == LAMBDA_HOST
                remote = words[2]
                self.lambda_reads += 1
                path = self.path(host, remote)
                if self.mutate_after_copy and self.lambda_reads == 3:
                    path.write_bytes(path.read_bytes() + b"changed\n")
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                return self.completed(argv, f"{digest}  {remote}\n")
            assert host == H200_HOST
            assert argv[1:3] == ["-p", str(H200_PORT)]
            if words[:2] == ["test", "-d"]:
                data_root, tokcache_root = words[2], words[6]
                staging = words[21]
                assert self.path(host, data_root).is_dir()
                assert self.path(host, tokcache_root).is_dir()
                self.path(host, staging).mkdir(parents=True)
                shutil.copytree(self.path(host, data_root), self.path(host, words[32]))
                shutil.copytree(self.path(host, tokcache_root), self.path(host, words[38]))
                return self.completed(argv)
            if command.startswith("test ! -e"):
                self.path(host, words[-1]).mkdir(parents=True)
                return self.completed(argv)
            if words[0] == "mv":
                staging, remote_root, remote_record = words[2], words[3], words[8]
                shutil.move(self.path(host, staging), self.path(host, remote_root))
                self._write_record(host, remote_root, remote_record)
                return self.completed(argv)
            raise AssertionError(f"unexpected ssh command: {command}")
        if argv[0] == "scp":
            source, destination = argv[-2:]
            source_endpoint, destination_endpoint = self.endpoint(source), self.endpoint(destination)
            if source_endpoint:
                host, remote = source_endpoint
                shutil.copy2(self.path(host, remote), Path(destination))
                return self.completed(argv)
            if destination_endpoint:
                host, remote = destination_endpoint
                assert host == H200_HOST
                assert argv[1:3] == ["-P", str(H200_PORT)]
                target = self.path(host, remote.rstrip("/"))
                local = Path(source.removesuffix("/."))
                if "-r" in argv:
                    target.mkdir(parents=True, exist_ok=True)
                    if source.endswith("/."):
                        for child in local.iterdir():
                            output = target / child.name
                            shutil.copytree(child, output) if child.is_dir() else shutil.copy2(child, output)
                    else:
                        shutil.copytree(local, target / local.name)
                else:
                    target = target / local.name if remote.endswith("/") else target
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(local, target)
                return self.completed(argv)
            raise AssertionError(f"unexpected scp: {argv}")
        raise AssertionError(f"unexpected command: {argv}")


def _fixture(tmp_path: Path, *, mutate_after_copy: bool = False):
    fake = FakeTwoHostRemote(tmp_path / "remote", mutate_after_copy=mutate_after_copy)
    base = _line({"header": {"format": "kvt-result-v1", "result_key": "result"}})
    header = _line({"header": {"format": "kvt-result-v1", "result_key": "result", "shard": 0}})
    for path, data in ((REMOTE_BASE, base), (REMOTE_SHARD, header + _line({"rid": "a|first", "text": "lambda"}))):
        fake.path(LAMBDA_HOST, path).parent.mkdir(parents=True, exist_ok=True)
        fake.path(LAMBDA_HOST, path).write_bytes(data)
    evidence = tmp_path / "evidence"
    (evidence / SHARD).parent.mkdir(parents=True)
    (evidence / SHARD).write_bytes(header + _line({"rid": "b|first", "text": "h200"}))
    evidence_record = tmp_path / "evidence-record.json"
    write_record(evidence, evidence_record)
    native = tmp_path / "native"
    native.mkdir()
    (native / "native.jsonl").write_text("native\n")
    native_record = tmp_path / "native-record.json"
    write_record(native, native_record)
    for remote, name, data in (("/h200/source/data", "items.json", b"{}\n"), ("/h200/source/tokcache", "cache.bin", b"tokens")):
        fake.path(H200_HOST, remote).mkdir(parents=True)
        (fake.path(H200_HOST, remote) / name).write_bytes(data)
    args = argparse.Namespace(
        lambda_host=LAMBDA_HOST, lambda_base=REMOTE_BASE, lambda_shard=REMOTE_SHARD,
        lambda_snapshot_root=tmp_path / "snapshot", h200_host=H200_HOST, h200_port=H200_PORT,
        h200_evidence_root=evidence, h200_evidence_record=evidence_record,
        native_root=native, native_record=native_record, h200_data_root="/h200/source/data",
        h200_tokcache_root="/h200/source/tokcache", partial_mapped_root=tmp_path / "partial",
        acceleration_root="/h200/canonical/acceleration", acceleration_record="/h200/canonical/acceleration-checksums.json",
        remote_native_root="/h200/canonical/native", remote_native_record="/h200/canonical/native-checksums.json",
        report=tmp_path / "handoff.json",
    )
    return args, fake


def test_routes_lambda_reads_and_all_staging_to_h200(tmp_path: Path) -> None:
    args, fake = _fixture(tmp_path)
    source_before = {path: path.read_bytes() for root in (args.native_root, args.h200_evidence_root) for path in root.rglob("*") if path.is_file()}

    report = tool.stage(args, run=fake)

    assert report["handoff_ready"] is True
    acceleration = fake.path(H200_HOST, args.acceleration_root)
    assert (acceleration / "data/items.json").read_text() == "{}\n"
    assert (acceleration / "tokcache/cache.bin").read_bytes() == b"tokens"
    assert (acceleration / SHARD).read_bytes().count(b'"rid"') == 2
    assert source_before == {path: path.read_bytes() for path in source_before}
    lambda_calls = [call for call in fake.calls if LAMBDA_HOST in call]
    assert lambda_calls
    assert all(call[0] == "ssh" and "sha256sum" in call[-1] or call[0] == "scp" and call[-2].startswith(f"{LAMBDA_HOST}:") for call in lambda_calls)
    h200_calls = [call for call in fake.calls if H200_HOST in call]
    assert h200_calls and all(call[1:3] in (["-p", str(H200_PORT)], ["-P", str(H200_PORT)]) for call in h200_calls)
    assert not any(args.h200_data_root in " ".join(call) or args.h200_tokcache_root in " ".join(call) for call in fake.calls if call[0] == "scp")
    uploaded = [call[-2] for call in h200_calls if call[0] == "scp" and call[-1].startswith(f"{H200_HOST}:")]
    assert all(str(args.native_root) in item or str(args.partial_mapped_root) in item or item.endswith("write_preserved_root_checksums.py") for item in uploaded)
    flattened = "\n".join(" ".join(call) for call in fake.calls).lower()
    assert "kill" not in flattened and " stop " not in flattened and "launch" not in flattened


def test_fails_closed_when_lambda_changes_between_checksums(tmp_path: Path) -> None:
    args, fake = _fixture(tmp_path, mutate_after_copy=True)
    with pytest.raises(tool.StagingError, match="changed during"):
        tool.stage(args, run=fake)
    assert not args.partial_mapped_root.exists()
    assert not args.report.exists()
    assert not fake.path(H200_HOST, args.remote_native_root).exists()
    assert not any(H200_HOST in call for call in fake.calls)


def test_rejects_bad_local_preservation_before_any_remote_command(tmp_path: Path) -> None:
    args, fake = _fixture(tmp_path)
    (args.native_root / "native.jsonl").write_text("tampered\n")
    with pytest.raises(tool.StagingError, match="no longer matches"):
        tool.stage(args, run=fake)
    assert fake.calls == []
