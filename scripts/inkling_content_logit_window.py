"""Explicitly leased native-content capture and actual-logit gain training window."""

import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

OWNER = "content-logit-v3b-20261210"
LABEL = "inkling.receiver_logit.owner=" + OWNER
Q = Path("/home/ubuntu/quality-hillclimb-20261210")
ROOT = Q / "content-logit-v3b-window"
STORE = Path("/dev/shm") / OWNER
IMAGE = "sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34"
PORT = 19660


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Guard and controller may both publish release after a forced shutdown.
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def command(args, **kw):
    return subprocess.run(args, check=True, text=True, **kw)


def owned():
    return command(
        ["sudo", "-n", "docker", "ps", "-q", "--filter", "label=" + LABEL], capture_output=True
    ).stdout.split()


def release(reason):
    for cid in owned():
        subprocess.run(["sudo", "-n", "docker", "stop", "--time", "5", cid], check=False, capture_output=True)
    processes = command(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        capture_output=True,
    ).stdout.strip()
    memory = command(
        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"], capture_output=True
    ).stdout.strip()
    save(
        ROOT / "RELEASED.json",
        dict(
            owner=OWNER,
            lease_sha256=hashlib.sha256((ROOT / "LEASE_GRANTED.json").read_bytes()).hexdigest(),
            lease=json.loads((ROOT / "LEASE_GRANTED.json").read_text()),
            time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),  # noqa: UP017 - host Python3.10
            reason=reason,
            owned_containers_remaining=owned(),
            gpu_processes=processes,
            gpu_memory_utilization=memory,
            gpu_empty=not processes,
            restore_owner="floor_timing; this controller never resumes another workflow",
        ),
    )


def guard(deadline):
    while time.time() < deadline - 10:
        if (ROOT / "GUARD_CANCELLED").exists():
            return
        time.sleep(min(5, max(0.1, deadline - 10 - time.time())))
    release("independent lease deadline guard")


def lease_deadline(permit, now):
    assert permit["owner"] == OWNER and permit["host"] == "inkling" and permit["upstream_archived"] is True
    start = datetime.datetime.fromisoformat(permit["granted_at"].replace("Z", "+00:00")).timestamp()
    deadline = datetime.datetime.fromisoformat(permit["deadline_utc"].replace("Z", "+00:00")).timestamp()
    ceiling = datetime.datetime.fromisoformat("2026-12-10T17:44:00+00:00").timestamp()
    assert 0 < deadline - start <= 900 and start <= now < deadline - 120 and deadline <= ceiling
    return deadline


def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    lease = ROOT / "LEASE_GRANTED.json"
    while not lease.exists():
        assert time.time() < datetime.datetime(2026, 12, 10, 17, 30, tzinfo=datetime.timezone.utc).timestamp()  # noqa: UP017
        time.sleep(5)
    permit = json.loads(lease.read_text())
    deadline = lease_deadline(permit, time.time())
    prepared = json.loads((Q / "receiver-logit-prepared/manifest.json").read_text())
    assert prepared["complete"] and len(prepared["records"]) == 160
    assert not (ROOT / "attempt.json").exists(), "explicit single attempt; no automatic GPU restart"
    assert not command(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True
    ).stdout.strip()
    assert not owned()
    reference = Q / "content-logit-v3b-reference/plan.json"
    plan = json.loads(reference.read_text())
    assert plan["plan_sha256"] == "10150fdf04407d0891733bb6b3b0403cdfb7b78b51d34024baca37d510a87e2e"
    assert len(plan["items"]) == 48
    (ROOT / "reference").mkdir(exist_ok=False)
    shutil.copyfile(reference, ROOT / "reference/plan.json")
    save(ROOT / "attempt.json", dict(pid=os.getpid(), lease=permit, started=time.time()))
    guardian = subprocess.Popen(
        [sys.executable, __file__, "--guard", str(deadline)],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=(ROOT / "guard.log").open("w"),
        stderr=subprocess.STDOUT,
    )
    (ROOT / "guard.pid").write_text(str(guardian.pid))
    server = [
        "sudo",
        "-n",
        "docker",
        "run",
        "--ipc=host",
        "--uts=host",
        "--network=host",
        "--gpus",
        "all",
        "--label",
        LABEL,
        "--name",
        "inkling-content-logit-v3b-small",
        "-d",
        "--entrypoint",
        "python3",
        "-e",
        "PYTHONPATH=/work",
        "-e",
        "OMP_NUM_THREADS=4",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-v",
        str(Q / "content-logit-v3b-code") + ":/work:ro",
        "-v",
        str(ROOT) + ":/result",
        "-v",
        "/home/ubuntu/inkling-day1/models:/models:ro",
        "-v",
        "/home/ubuntu/inkling-day2/kernel-cache:/root/.cache",
        "-w",
        "/work",
        IMAGE,
        "-m",
        "kvt_vllm.inkling_content_logit_service",
        "serve",
        "--role",
        "small",
        "--tp",
        "8",
        "--model",
        "/models/Small",
        "--revision",
        "885d78bfca61a7e9a498e33cfa7ad35850533b8c",
        "--max-model-len",
        "16385",
        "--kv-bytes",
        "4831838208",
        "--gpu-memory-utilization",
        ".80",
        "--batch-tokens",
        "2048",
        "--port",
        str(PORT),
        "--directory",
        str(STORE),
    ]
    client = [
        "sudo",
        "-n",
        "docker",
        "run",
        "--runtime",
        "runc",
        "--ipc=host",
        "--network=host",
        "--cpuset-cpus",
        "92-107",
        "--label",
        LABEL,
        "--name",
        "inkling-content-logit-v3b-client",
        "--entrypoint",
        "python3",
        "-e",
        "PYTHONPATH=/work",
        "-e",
        "NVIDIA_VISIBLE_DEVICES=void",
        "-e",
        "CUDA_VISIBLE_DEVICES=",
        "-e",
        "OMP_NUM_THREADS=1",
        "-e",
        "MKL_NUM_THREADS=1",
        "-v",
        str(Q / "content-logit-v3b-code") + ":/work:ro",
        "-v",
        "/home/ubuntu:/home/ubuntu",
        "-w",
        "/work",
        IMAGE,
        "-m",
        "scripts.inkling_content_logit_pipeline",
        "--original",
        str(Q / "receiver-logit-prepared"),
        "--tokenizer",
        "/home/ubuntu/inkling-day1/models/Small",
        "--output",
        str(ROOT),
        "--directory",
        str(STORE),
        "--small-port",
        str(PORT),
        "--deadline-utc",
        str(deadline - 15),
    ]
    save(ROOT / "small-command.json", server)
    save(ROOT / "client-command.json", client)
    failure = None
    try:
        command(server, capture_output=True)
        ready = None
        while time.time() < deadline - 120:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/ready", timeout=2) as response:
                    ready = json.load(response)
                break
            except Exception:
                time.sleep(2)
        assert ready is not None, "service not ready inside lease"
        save(ROOT / "ready.json", ready)
        with (ROOT / "client.log").open("w") as log:
            command(client, stdout=log, stderr=subprocess.STDOUT)
    except BaseException as exc:
        failure = repr(exc)
        save(ROOT / "failure.json", dict(error=failure))
    finally:
        with (ROOT / "small.log").open("w") as log:
            subprocess.run(
                ["sudo", "-n", "docker", "logs", "inkling-content-logit-v3b-small"],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        release("client complete" if failure is None else "client failed; preserved evidence")
        (ROOT / "GUARD_CANCELLED").write_text("all scoped containers stopped; release independently recorded\n")
    with (ROOT / "finalization.log").open("w") as log:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("inkling_content_logit_finalize.py"))],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    save(ROOT / "finalizer-returncode.json", dict(returncode=result.returncode))
    if failure:
        raise RuntimeError(failure)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--guard", type=float)
    args = p.parse_args()
    guard(args.guard) if args.guard else run()
