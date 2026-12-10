"""Inkling-only fixed-block timing slot, with an explicit post-development lease."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

IMAGE = "sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34"
LABEL = "inkling.speed.window=20261210-fixed-blocks"
CUT = 1796924640


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(p, value):
    tmp = p.with_suffix("." + str(os.getpid()) + ".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(p)


def gpu_pids():
    return subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).split()


def stop():
    owned = subprocess.check_output(
        ["sudo", "-n", "docker", "ps", "-q", "--filter", "label=" + LABEL], text=True
    ).split()
    if owned:
        subprocess.run(["sudo", "-n", "docker", "stop", "-t", "3", *owned], timeout=25, check=False)


def release(root, reason):
    stop()
    for _ in range(30):
        if not gpu_pids():
            break
        time.sleep(0.5)
    start = read(root / "started.json")
    write(
        root / "gpu-released.json",
        dict(
            reason=reason,
            started=start["started"],
            ended=time.time(),
            gpu_pids=gpu_pids(),
            grant_sha256=start["grant_sha256"],
            ticket_sha256=start["ticket_sha256"],
            ready_sha256=start["ready_sha256"],
        ),
    )


def guard(root):
    due = read(root / "started.json")["deadline"]
    while time.time() < due - 25 and not (root / "gpu-released.json").exists():
        time.sleep(1)
    if not (root / "gpu-released.json").exists():
        release(root, "independent fixed-block deadline guard")


def checked_grant(root):
    ticket, grant = read(root / "ticket.json"), read(root / "LEASE_GRANTED")
    now = time.time()
    assert grant["host"] == "inkling" and grant["purpose"] == "fixed-block-speed"
    assert grant["ready_sha256"] == sha(root / "ready.json") and read(root / "ready.json")["ticket_sha256"] == sha(
        root / "ticket.json"
    )
    deadline = min(grant["expires"], now + 900, CUT)
    assert 0 <= now - grant["granted_at"] < 300 and 600 <= deadline - now <= 900
    assert not gpu_pids() and not (root / "started.json").exists()
    for path, checksum in ticket["files"].items():
        assert sha(path) == checksum, "frozen file changed: " + path
    # References are produced by the independent preceding block-development slot.
    # Its immutable ready ticket and exact two-question membership are pinned now;
    # target SHA manifests are frozen into this lease's own receipt before GPU work.
    refs = {}
    for mode in ("all-native", "half", "quarter"):
        path = Path(ticket["reference"]) / ("blocks-" + mode) / ("blocks-" + mode) / "mapping.json"
        value = read(path)
        assert all(j["uid"] in value["items"] for j in read(root / "plans/gate.json")["items"])
        refs[str(path)] = sha(path)
    write(root / "reference-manifests.json", refs)
    return ticket, grant, deadline


def run(root):
    ticket, grant, deadline = checked_grant(root)
    write(
        root / "started.json",
        dict(
            started=time.time(),
            deadline=deadline,
            pid=os.getpid(),
            grant_sha256=sha(root / "LEASE_GRANTED"),
            ticket_sha256=sha(root / "ticket.json"),
            ready_sha256=sha(root / "ready.json"),
        ),
    )
    subprocess.Popen(
        [sys.executable, __file__, "guard", "--root", str(root)],
        stdin=subprocess.DEVNULL,
        stdout=(root / "guard.log").open("w"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    reason = "completed fixed-block speed window"

    def invoke(name, command, minimum=60, maximum=240):
        if deadline - time.time() < minimum:
            write(root / (name + "-status.json"), dict(status="not_attempted_budget"))
            return False
        write(root / (name + "-command.json"), command)
        began = time.time()
        with (root / (name + ".log")).open("w") as f:
            result = subprocess.run(
                command, stdout=f, stderr=subprocess.STDOUT, timeout=min(maximum, deadline - time.time() - 35)
            )
        write(root / (name + "-status.json"), dict(returncode=result.returncode, started=began, ended=time.time()))
        assert result.returncode == 0, name + " failed"
        return True

    def common(name):
        return [
            "sudo",
            "-n",
            "docker",
            "run",
            "--rm",
            "--name",
            "inkling-block-speed-" + name,
            "--label",
            LABEL,
            "--gpus",
            "all",
            "--ipc=host",
            "--network=host",
            "-e",
            "PYTHONPATH=/work",
            "-e",
            "OMP_NUM_THREADS=8",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-v",
            str(root / "code") + ":/work:ro",
            "-v",
            "/home/ubuntu:/home/ubuntu",
            "-v",
            "/home/ubuntu/inkling-day1/models:/models:ro",
            "-v",
            "/home/ubuntu/inkling-day2/kernel-cache:/root/.cache",
            "-w",
            "/work",
            "--entrypoint",
            "python3",
            IMAGE,
        ]

    try:
        (root / "results").mkdir(exist_ok=False)
        native = common("native8192") + [
            "-um",
            "scripts.inkling_native_floor",
            "--inputs",
            str(root / "native-inputs.json"),
            "--role",
            "small",
            "--model",
            "/models/Small",
            "--revision",
            "885d78bfca61a7e9a498e33cfa7ad35850533b8c",
            "--tp",
            "8",
            "--max-model-len",
            "131073",
            "--native-chunk-tokens",
            "8192",
            "--gpu-memory-utilization",
            ".9",
            "--warmup-tokens",
            "131072",
            "--engine-config",
            str(root / "native-text-only.json"),
            "--output",
            str(root / "results/native8192"),
        ]
        assert invoke("native8192", native, minimum=240, maximum=240)
        for role, port in (("small", 19993), ("mini", 19994)):
            subprocess.run(read(root / (role + "-command.json")), check=True, timeout=30)
            until = min(time.time() + 210, deadline - 100)
            while time.time() < until:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/ready", timeout=2) as reply:
                        metadata = json.load(reply)
                    assert metadata["role"] == role and not metadata["settings"]["enable_prefix_caching"]
                    write(root / (role + "-ready.json"), metadata)
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError(role + " startup budget expired")
        for case in ticket["cases"]:
            command = common("client") + [
                "-um",
                "scripts.inkling_fixed_blocks_timing",
                "--plan",
                case["plan"],
                "--checkpoint",
                ticket["checkpoint"],
                "--directory",
                "/dev/shm/inkling-fixed-block-speed-20261210",
                "--output",
                str(root / "results" / case["name"]),
                "--mini-port",
                "19994",
                "--small-port",
                "19993",
                "--map-device",
                case["map_device"],
                "--batch-rows",
                "8192",
                "--native-batch",
                str(case["native_batch"]),
                "--threads",
                "8",
                "--modes",
                *case["modes"],
            ]
            if case["gate"]:
                command += ["--reference", ticket["reference"], "--export"]
                if case["allow_mismatch"]:
                    command += ["--allow-mismatch"]
            attempted = invoke(case["name"], command, minimum=100 if case["optional"] else 70, maximum=240)
            if not attempted:
                if not case["optional"]:
                    raise TimeoutError("mandatory case budget exhausted: " + case["name"])
                continue
            summary = read(root / "results" / case["name"] / "summary.json")
            assert summary["complete"]
            if case["gate"] and not case["allow_mismatch"]:
                assert all(row["gate"]["equal"] for row in summary["rows"] if row["mode"] != "native-small"), (
                    "canonical state gate failed"
                )
        if deadline - time.time() >= 180:
            stop()
            wider = list(native)
            wider[wider.index("--name") + 1] = "inkling-block-speed-native16384"
            wider[wider.index("--native-chunk-tokens") + 1] = "16384"
            wider[wider.index("--output") + 1] = str(root / "results/native16384")
            try:
                invoke("native16384", wider, minimum=180, maximum=240)
            except Exception as exc:
                write(root / "native16384-optional-failure.json", dict(error=repr(exc), time=time.time()))
    except BaseException as exc:
        reason = "failed: " + repr(exc)
        write(root / "failure.json", dict(error=repr(exc), time=time.time()))
        raise
    finally:
        if not (root / "gpu-released.json").exists():
            release(root, reason)
        subprocess.Popen(
            [sys.executable, str(root / "archive.py")],
            stdin=subprocess.DEVNULL,
            stdout=(root / "archive.log").open("w"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["run", "guard"])
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    (run if a.mode == "run" else guard)(a.root)
