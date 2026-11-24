from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import lambda_quiesce_handoff as tool


class Fake:
    def __init__(self) -> None:
        self.files = {"/r/base.jsonl": b"base\n", "/r/base.shard0.jsonl": b"shard\n"}
        self.alive = {100, 101, 20268}
        self.terms: list[int] = []
        self.state = {
            "hostname": "lambda-box",
            "gpu_uuids": ["GPU-0", "GPU-1"],
            "processes": {
                "100": {"ppid": 1, "argv": ["python", "parent.py"], "gpu_uuid": "GPU-0"},
                "101": {"ppid": 100, "argv": ["python", "child.py"], "gpu_uuid": "GPU-0"},
                "20268": {"ppid": 1, "argv": ["python", "protected.py"], "gpu_uuid": "GPU-1"},
            },
        }
        self.sha_calls = 0
        self.drift_on_third_sha = False

    def run(self, argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        if argv[0] == "scp":
            remote, local = argv[-2:]
            Path(local).write_bytes(self.files[remote.split(":", 1)[1]])
            return subprocess.CompletedProcess(argv, 0, "", "")
        command = argv[-1]
        if command.startswith("sha256sum"):
            self.sha_calls += 1
            if self.drift_on_third_sha and self.sha_calls == 3:
                self.files["/r/base.jsonl"] = b"drift\n"
            path = command.split("-- ", 1)[1].strip("'")
            return subprocess.CompletedProcess(argv, 0, f"{hashlib.sha256(self.files[path]).hexdigest()} {path}\n", "")
        if command.startswith("python3 -c"):
            state = deepcopy(self.state)
            state["processes"] = {p: v for p, v in state["processes"].items() if int(p) in self.alive}
            return subprocess.CompletedProcess(argv, 0, json.dumps(state), "")
        if command.startswith("kill -TERM"):
            pid = int(command.rsplit(" ", 1)[1])
            self.terms.append(pid)
            self.alive.discard(pid)
            return subprocess.CompletedProcess(argv, 0, "", "")
        if command.startswith("kill -0"):
            pid = int(command.rsplit(" ", 1)[1])
            return subprocess.CompletedProcess(argv, 0 if pid in self.alive else 1, "", "")
        raise AssertionError(argv)


def prep(tmp: Path) -> argparse.Namespace:
    return argparse.Namespace(
        host="lambda",
        port=22,
        expected_host="lambda-box",
        gpu_uuid=["GPU-0", "GPU-1"],
        parent_pid=100,
        child_pid=101,
        protected_pid=20268,
        protected_uuid="GPU-1",
        base="/r/base.jsonl",
        shard="/r/base.shard0.jsonl",
        snapshot_dir=tmp / "snap",
        plan=tmp / "plan.json",
        restart_argv=["python", "parent.py"],
    )


def exe(tmp: Path) -> argparse.Namespace:
    return argparse.Namespace(
        plan=tmp / "plan.json", receipt=tmp / "receipt.json", approve=tool.APPROVAL, timeout=0.01, allow_kill=False
    )


def ready(tmp: Path) -> tuple[Fake, argparse.Namespace]:
    fake = Fake()
    tool.prepare(prep(tmp), fake.run)
    return fake, exe(tmp)


def test_pid_drift(tmp_path: Path) -> None:
    fake, args = ready(tmp_path)
    fake.alive.remove(101)
    with pytest.raises(tool.QuiesceError, match="PID drift"):
        tool.execute(args, fake.run)
    assert fake.terms == []


def test_argv_drift(tmp_path: Path) -> None:
    fake, args = ready(tmp_path)
    fake.state["processes"]["101"]["argv"].append("drift")
    with pytest.raises(tool.QuiesceError, match="child argv drift"):
        tool.execute(args, fake.run)
    assert fake.terms == []


def test_snapshot_drift(tmp_path: Path) -> None:
    fake, args = ready(tmp_path)
    Path(json.loads(args.plan.read_text())["artifacts"][0]["local"]).write_text("drift\n")
    with pytest.raises(tool.QuiesceError, match="snapshot drift"):
        tool.execute(args, fake.run)
    assert fake.terms == []


def test_snapshot_before_after_drift(tmp_path: Path) -> None:
    fake = Fake()
    fake.drift_on_third_sha = True
    with pytest.raises(tool.QuiesceError, match="snapshot drift"):
        tool.prepare(prep(tmp_path), fake.run)
    assert not (tmp_path / "snap").exists()


def test_protected_pid_drift(tmp_path: Path) -> None:
    fake, args = ready(tmp_path)
    fake.state["processes"]["20268"]["gpu_uuid"] = "wrong"
    with pytest.raises(tool.QuiesceError, match="protected PID/UUID drift"):
        tool.execute(args, fake.run)
    assert fake.terms == []


def test_success_child_then_parent_no_kill_receipt_restart(tmp_path: Path) -> None:
    fake, args = ready(tmp_path)
    receipt = tool.execute(args, fake.run)
    assert fake.terms == [101, 100] and 20268 in fake.alive
    assert receipt["kill_sent"] is False and receipt["restart_command"] == "python parent.py"
    assert json.loads(args.receipt.read_text()) == receipt
    with pytest.raises(tool.QuiesceError, match="receipt already exists"):
        tool.execute(args, fake.run)


def test_explicit_approval_and_kill_refusal(tmp_path: Path) -> None:
    fake, args = ready(tmp_path)
    args.approve = "yes"
    with pytest.raises(tool.QuiesceError, match="execute requires"):
        tool.execute(args, fake.run)
    args.approve = tool.APPROVAL
    args.allow_kill = True
    with pytest.raises(tool.QuiesceError, match="KILL is refused"):
        tool.execute(args, fake.run)
    assert fake.terms == []
