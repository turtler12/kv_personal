from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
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
        self.signals: list[tuple[int, str]] = []
        self.pending_term: set[int] = set()
        self.respawn_on_child_term = False
        self.spawn_gpu0_on_parent_exit = False
        self.state = {
            "hostname": "lambda-box",
            "gpu_uuids": ["GPU-0", "GPU-1"],
            "processes": {
                "100": {"ppid": 1, "state": "S", "starttime": 1000, "argv": ["python", "parent.py"], "gpu_uuid": "GPU-0"},
                "101": {"ppid": 100, "state": "S", "starttime": 1010, "argv": ["python", "child.py"], "gpu_uuid": "GPU-0"},
                "20268": {"ppid": 1, "state": "S", "starttime": 202680, "argv": ["python", "protected.py"], "gpu_uuid": "GPU-1"},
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
        if command.startswith("python3 -c") and "exact-signal" in command:
            pid = int(command.split()[-3])
            signal = command.split()[-1]
            expected = int(command.split()[-2])
            assert self.state["processes"][str(pid)]["starttime"] == expected
            self.signals.append((pid, signal))
            if signal == "STOP":
                self.state["processes"][str(pid)]["state"] = "T"
            elif signal == "TERM":
                self.terms.append(pid)
                if self.state["processes"][str(pid)]["state"] == "T":
                    self.pending_term.add(pid)
                else:
                    self.alive.discard(pid)
                    if (
                        pid == 101
                        and self.respawn_on_child_term
                        and self.state["processes"]["100"]["state"] != "T"
                    ):
                        self._spawn(102, 100, "GPU-0")
            elif signal == "CONT":
                self.state["processes"][str(pid)]["state"] = "S"
                if pid in self.pending_term:
                    self.pending_term.remove(pid)
                    self.alive.discard(pid)
                    if pid == 100 and self.spawn_gpu0_on_parent_exit:
                        self._spawn(103, 1, "GPU-0")
            return subprocess.CompletedProcess(argv, 0, "", "")
        if command.startswith("python3 -c"):
            state = deepcopy(self.state)
            state["processes"] = {p: v for p, v in state["processes"].items() if int(p) in self.alive}
            descendants = []
            frontier = {100}
            while frontier:
                found = {int(p) for p, v in state["processes"].items() if v["ppid"] in frontier}
                descendants.extend(found)
                frontier = found
            state["descendants"] = sorted(descendants)
            state["gpu_processes"] = {
                p: v["gpu_uuid"] for p, v in state["processes"].items() if v.get("gpu_uuid") is not None
            }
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

    def _spawn(self, pid: int, ppid: int, gpu_uuid: str) -> None:
        self.alive.add(pid)
        self.state["processes"][str(pid)] = {
            "ppid": ppid,
            "state": "S",
            "starttime": pid * 10,
            "argv": ["python", "respawn.py"],
            "gpu_uuid": gpu_uuid,
        }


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


def final(tmp: Path) -> argparse.Namespace:
    return argparse.Namespace(plan=tmp / "plan.json", receipt=tmp / "receipt.json")


def ready(tmp: Path) -> tuple[Fake, argparse.Namespace]:
    fake = Fake()
    tool.prepare(prep(tmp), fake.run)
    return fake, exe(tmp)


def test_state_payload_decodes_and_executes_without_literal_newlines(tmp_path: Path) -> None:
    nvidia_smi = tmp_path / "nvidia-smi"
    nvidia_smi.write_text(
        "#!/bin/sh\n"
        "case \"$1\" in\n"
        "  --query-gpu=uuid) printf 'GPU-0\\nGPU-1\\n' ;;\n"
        "  --query-compute-apps=pid,gpu_uuid) printf '%s, GPU-0\\n%s, GPU-1\\n' \"$PPID\" \"$$\" ;;\n"
        "esac\n"
    )
    nvidia_smi.chmod(0o755)
    command = tool._state_command(os.getpid(), os.getpid(), os.getpid())
    argv = shlex.split(command)
    assert argv[:2] == ["python3", "-c"]
    assert "\n" not in argv[2]
    result = subprocess.run(
        argv,
        text=True,
        capture_output=True,
        check=False,
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
    )
    if Path("/proc").exists():
        assert result.returncode == 0, result.stderr
        state = json.loads(result.stdout)
        assert state["gpu_uuids"] == ["GPU-0", "GPU-1"]
        assert str(os.getpid()) in state["processes"]
    else:
        assert result.returncode != 0
        assert "No such file or directory: '/proc'" in result.stderr
        assert "SyntaxError" not in result.stderr


def test_prepare_pins_child_only_gpu0_compute_inventory(tmp_path: Path) -> None:
    fake = Fake()
    fake.state["processes"]["100"]["gpu_uuid"] = None
    plan = tool.prepare(prep(tmp_path), fake.run)
    assert plan["observed_gpu0_pids"] == [101]
    receipt = tool.execute(exe(tmp_path), fake.run)
    assert receipt["outcome"] == "quiesced"
    assert 20268 in fake.alive


def test_prepare_rejects_unrelated_gpu0_compute_process(tmp_path: Path) -> None:
    fake = Fake()
    fake._spawn(999, 1, "GPU-0")
    with pytest.raises(tool.QuiesceError, match="unexpected GPU0 compute processes"):
        tool.prepare(prep(tmp_path), fake.run)
    assert fake.signals == []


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


def test_success_stops_parent_then_terms_child_and_parent_no_kill(tmp_path: Path) -> None:
    fake, args = ready(tmp_path)
    fake.respawn_on_child_term = True
    receipt = tool.execute(args, fake.run)
    assert fake.terms == [101, 100] and 20268 in fake.alive
    assert fake.signals == [(100, "STOP"), (101, "TERM"), (100, "TERM"), (100, "CONT")]
    assert 102 not in fake.alive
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


def test_rejects_unexpected_descendant_before_signaling(tmp_path: Path) -> None:
    fake, args = ready(tmp_path)
    fake._spawn(102, 100, "GPU-0")
    with pytest.raises(tool.QuiesceError, match="unexpected campaign descendants"):
        tool.execute(args, fake.run)
    assert fake.signals == []


def test_rejects_gpu0_process_spawned_during_shutdown(tmp_path: Path) -> None:
    fake, args = ready(tmp_path)
    fake.spawn_gpu0_on_parent_exit = True
    with pytest.raises(tool.QuiesceError, match="unexpected GPU0 compute processes"):
        tool.execute(args, fake.run)
    assert 20268 in fake.alive
    assert args.receipt.exists() is False


def test_finalize_revalidates_achieved_state_without_signals(tmp_path: Path) -> None:
    fake, _ = ready(tmp_path)
    fake.alive.difference_update({100, 101})
    args = final(tmp_path)
    receipt = tool.finalize(args, fake.run)
    assert fake.signals == [] and fake.terms == []
    assert fake.alive == {20268}
    assert receipt["terminated"] == [101, 100]
    assert json.loads(args.receipt.read_text()) == receipt
    assert args.receipt.stat().st_mode & 0o777 == 0o600
    assert list(tmp_path.glob(".receipt.json.*.tmp")) == []


@pytest.mark.parametrize("alive", [{100, 20268}, {101, 20268}, {100, 101, 20268}])
def test_finalize_rejects_exact_campaign_pid_still_present(tmp_path: Path, alive: set[int]) -> None:
    fake, _ = ready(tmp_path)
    fake.alive = alive
    args = final(tmp_path)
    with pytest.raises(tool.QuiesceError, match="campaign PID still present"):
        tool.finalize(args, fake.run)
    assert fake.signals == [] and not args.receipt.exists()


def test_finalize_rejects_snapshot_and_remote_checksum_drift(tmp_path: Path) -> None:
    fake, _ = ready(tmp_path)
    fake.alive.difference_update({100, 101})
    args = final(tmp_path)
    plan = json.loads(args.plan.read_text())
    Path(plan["artifacts"][0]["local"]).write_text("drift\n")
    with pytest.raises(tool.QuiesceError, match="snapshot drift"):
        tool.finalize(args, fake.run)
    assert fake.signals == [] and not args.receipt.exists()

    Path(plan["artifacts"][0]["local"]).write_bytes(fake.files["/r/base.jsonl"])
    fake.files["/r/base.jsonl"] = b"remote drift\n"
    with pytest.raises(tool.QuiesceError, match="snapshot drift"):
        tool.finalize(args, fake.run)
    assert fake.signals == [] and not args.receipt.exists()


def test_finalize_rejects_gpu_or_protected_drift(tmp_path: Path) -> None:
    fake, _ = ready(tmp_path)
    fake.alive.difference_update({100, 101})
    args = final(tmp_path)
    fake._spawn(999, 1, "GPU-0")
    with pytest.raises(tool.QuiesceError, match="unexpected GPU0 compute processes"):
        tool.finalize(args, fake.run)
    assert fake.signals == [] and not args.receipt.exists()

    fake.alive.remove(999)
    fake.state["processes"]["20268"]["gpu_uuid"] = "wrong"
    with pytest.raises(tool.QuiesceError, match="protected PID/UUID drift"):
        tool.finalize(args, fake.run)
    assert fake.signals == [] and not args.receipt.exists()


def test_finalize_rejects_mutated_plan_checksum_inventory(tmp_path: Path) -> None:
    fake, _ = ready(tmp_path)
    fake.alive.difference_update({100, 101})
    args = final(tmp_path)
    plan = json.loads(args.plan.read_text())
    plan["remote_checksums_after"]["/r/base.jsonl"] = "0" * 64
    args.plan.write_text(json.dumps(plan))
    with pytest.raises(tool.QuiesceError, match="invalid plan checksum inventory"):
        tool.finalize(args, fake.run)
    assert fake.signals == [] and not args.receipt.exists()
