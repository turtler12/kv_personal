"""Residual lease for genuine Mini at maximum original context, exact CPU projection."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

LABEL = "inkling.speed.window=20261210-true-max"
GLOBAL_STOP = 1796924640.0
IMAGE = "sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34"


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def write(p, value):
    p = Path(p)
    temp = p.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(p)


def gpu_pids():
    return subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                   text=True).strip().splitlines()


def release(root, reason):
    owned = subprocess.check_output(["sudo", "-n", "docker", "ps", "-q", "--filter", "label=" + LABEL],
                                    text=True).split()
    if owned:
        subprocess.run(["sudo", "-n", "docker", "stop", "-t", "3", *owned], timeout=25, check=False)
    for _ in range(30):
        if not gpu_pids():
            break
        time.sleep(.5)
    start = read(root / "started.json")
    write(root / "gpu-released.json", dict(reason=reason, started=start["started"], ended=time.time(),
          ticket_sha256=start["ticket_sha256"], grant_sha256=start["grant_sha256"], gpu_pids=gpu_pids()))


def guard(root):
    due = read(root / "started.json")["deadline"]
    while time.time() < due - 25 and not (root / "gpu-released.json").exists():
        time.sleep(1)
    if not (root / "gpu-released.json").exists():
        release(root, "independent supplemental deadline guard")


def validate_cases(cases):
    assert cases and cases[0]["gate"] and not cases[0]["optional"], "first case must be the mandatory state gate"
    assert sum(bool(case["gate"]) for case in cases) == 1, "one explicit state gate required"
    assert len({case["name"] for case in cases}) == len(cases), "duplicate result names"


def validate_gate(summary):
    assert summary["complete"] and len(summary["rows"]) == 2
    for row in summary["rows"]:
        ranks = row["proof"]["ranks"]
        assert len(ranks) == 8
        assert all(rank["audit"]["compared"] == rank["audit"]["equal"] == 288 for rank in ranks), "true CPU-streamed target state differs"


def run(root):
    ticket, grant = read(root / "ticket.json"), read(root / "lease.json")
    validate_cases(ticket["cases"])
    assert grant["owner"] == "fast_transfer" and grant["host"] == ticket["host"] and ticket["host"] in {"209.20.157.40", "68.209.106.122"}
    assert grant["granted_by"] in {"root", "floor_timing"} and grant["ticket_sha256"] == sha(root / "ticket.json")
    deadline = min(grant["deadline"], time.time() + min(720, 60 * ticket["max_minutes"]), GLOBAL_STOP)
    minimum = ticket.get("minimum_seconds", 360)
    assert minimum in {300, 360}
    assert 0 <= time.time() - grant["granted_at"] < 300 and deadline - time.time() >= minimum
    max_only = deadline - time.time() < 360
    assert not gpu_pids() and not (root / "started.json").exists()
    for path, checksum in ticket["files"].items():
        assert sha(path) == checksum, f"frozen supplemental file changed: {path}"
    write(root / "started.json", dict(started=time.time(), deadline=deadline, pid=os.getpid(),
          ticket_sha256=sha(root / "ticket.json"), grant_sha256=sha(root / "lease.json"), max_only=max_only))
    subprocess.Popen([sys.executable, __file__, "guard", "--root", str(root)], stdin=subprocess.DEVNULL,
                     stdout=(root / "guard.log").open("w"), stderr=subprocess.STDOUT, start_new_session=True)
    reason = "completed genuine maximum-context CPU-streamed window"
    try:
        (root / "results").mkdir(exist_ok=False)
        for role, port, chunk in (("small", 19991, 2048), ("mini", 19992, 8192)):
            subprocess.run(read(root / f"{role}-command.json"), check=True, timeout=30)
            until = min(time.time() + 210, deadline - 90)
            while time.time() < until:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/ready", timeout=2) as reply:
                        metadata = json.load(reply)
                    assert metadata["role"] == role and not metadata["settings"]["enable_prefix_caching"]
                    assert metadata["settings"]["max_num_batched_tokens"] == chunk
                    write(root / f"{role}-ready.json", metadata)
                    break
                except OSError:
                    running = subprocess.check_output(["sudo", "-n", "docker", "inspect", "-f", "{{.State.Running}}", "inkling-true-max-" + role], text=True).strip()
                    if running != "true":
                        raise RuntimeError(role + " exited during capacity/startup validation") from None
                    time.sleep(1)
            else:
                raise TimeoutError(role + " startup exceeded supplemental budget")
        for case in ticket["cases"]:
            if max_only and case["optional"]:
                write(root / (case["name"] + "-status.json"), dict(status="not_attempted_budget", policy="max-only residual slot"))
                continue
            if deadline - time.time() < (100 if case["optional"] else 45):
                write(root / (case["name"] + "-status.json"), dict(status="not_attempted_budget"))
                if not case["optional"]:
                    raise TimeoutError("mandatory case cannot fit remaining lease: " + case["name"])
                continue
            command = ["sudo", "-n", "docker", "run", "--rm", "--name", "inkling-true-max-client",
                       "--label", LABEL, "--ipc=host", "--network=host", "--gpus", "all",
                       "-v", str(root / "code") + ":/work:ro", "-v", "/home/ubuntu:/home/ubuntu", "-w", "/work",
                       "-e", "PYTHONPATH=/work", "-e", "OMP_NUM_THREADS=12", "--entrypoint", "python3", IMAGE,
                       "-um", "scripts.inkling_grid_inplace_timing", "--config", str(root / "config.json"),
                       "--plan", case["plan"], "--output", str(root / "results" / case["name"]),
                       "--directory", "/dev/shm/inkling-grid-true-max-20261210", "--small-port", "19991",
                       "--mini-port", "19992", "--threads", "12", "--source", "mini6", "--projection", "cpu-streamed",
                       *(["--embedding-source", "native-table"] if ticket.get("embedding_source") == "native-table" else []),
                       "--arms", "cpu", *(["--gate"] if case["gate"] else [])]
            write(root / (case["name"] + "-command.json"), command)
            began = time.time()
            with (root / (case["name"] + ".log")).open("w") as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                        timeout=min(180, deadline - time.time() - 30))
            write(root / (case["name"] + "-status.json"),
                  dict(returncode=result.returncode, started=began, ended=time.time()))
            assert result.returncode == 0, "genuine Mini case failed: " + case["name"]
            summary = read(root / "results" / case["name"] / "summary.json")
            assert summary["complete"]
            if case["gate"]:
                validate_gate(summary)
        if ticket["host"] == "68.209.106.122" and deadline - time.time() >= 360:
            # A fresh same-host control is optional and has its own full-context
            # uncached warmup. Never borrow DeepSeek's native result as paired.
            for role in ("small", "mini"):
                subprocess.run(["sudo", "-n", "docker", "stop", "-t", "3", "inkling-true-max-" + role],
                               check=False, timeout=20)
            native_command = read(root / "native-max-command.json")
            began = time.time()
            with (root / "native-max.log").open("w") as stream:
                result = subprocess.run(native_command, stdout=stream, stderr=subprocess.STDOUT,
                                        timeout=deadline - time.time() - 30)
            write(root / "native-max-status.json", dict(returncode=result.returncode,
                  started=began, ended=time.time()))
    except BaseException as exc:
        reason = "failed: " + repr(exc)
        write(root / "failure.json", dict(error=repr(exc), time=time.time()))
        raise
    finally:
        for role in ("small", "mini"):
            with (root / f"{role}-service.log").open("w") as stream:
                try:
                    subprocess.run(["sudo", "-n", "docker", "logs", "inkling-true-max-" + role],
                                   stdout=stream, stderr=subprocess.STDOUT, timeout=10, check=False)
                except subprocess.TimeoutExpired:
                    stream.write("log collection timed out; releasing owned GPUs\n")
        if not (root / "gpu-released.json").exists():
            release(root, reason)
        subprocess.Popen([sys.executable, str(root / "archive.py")], stdin=subprocess.DEVNULL,
                         stdout=(root / "archive.log").open("w"), stderr=subprocess.STDOUT, start_new_session=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["run", "guard"])
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    (run if args.mode == "run" else guard)(args.root)
