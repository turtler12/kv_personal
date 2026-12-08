"""Bounded shared-lease launcher for one four-request layer-stitch oracle."""

from __future__ import annotations

import argparse
import fcntl
import json
import signal
import subprocess as sp
import time
from pathlib import Path

from scripts.inkling_compact_timing_runner import gpu_idle, predecessor_running, save


def run(config_path):
    config = json.loads(config_path.read_text())
    root = Path(config["root"])
    root.mkdir(exist_ok=True)
    status, intent = root / "status.json", root / "intent.json"
    if intent.exists():
        raise ValueError("one oracle attempt already reserved; no automatic repeat")
    deadline = time.monotonic() + config.get("wait_seconds", 86400)
    lease = open(config["gpu_lock"], "a+")
    while time.monotonic() < deadline:
        current = json.loads(config_path.read_text())
        if not predecessor_running(current["priority_sessions"]):
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if gpu_idle() and not predecessor_running(current["priority_sessions"]):
                    break
                fcntl.flock(lease, fcntl.LOCK_UN)
            except BlockingIOError:
                # Wait in the OS queue for the next handoff. The inherited
                # descriptor shares the lock with this process after flock exits.
                fd = lease.fileno()
                waited = sp.run(["flock", "-w", "30", str(fd)], pass_fds=(fd,), check=False)
                if waited.returncode == 0:
                    if gpu_idle() and not predecessor_running(json.loads(config_path.read_text())["priority_sessions"]):
                        break
                    fcntl.flock(lease, fcntl.LOCK_UN)
                elif waited.returncode != 1:
                    raise RuntimeError("failed to wait for the shared GPU lease")
        save(status, dict(stage="waiting_priority_and_idle_shared_lease"))
        time.sleep(30)
    else:
        save(status, dict(stage="bounded_wait_expired", model_requests=0))
        return
    cid = None
    try:
        with intent.open("x") as stream:
            json.dump(dict(max_model_requests=4, document_selection="first lexicographic excluded -04", cut=36), stream)
        command = [
            "sudo",
            "-n",
            "docker",
            "run",
            "-d",
            "--gpus",
            "all",
            "--ipc=host",
            "--network=host",
            "--uts=host",
            "-v",
            config["code"] + ":/work:ro",
            "-v",
            config["model"] + ":/model:ro",
            "-v",
            config["documents"] + ":/documents.jsonl:ro",
            "-v",
            str(root) + ":/result",
            "-v",
            config["kernel_cache"] + ":/root/.cache/flashinfer",
            "-e",
            "PYTHONPATH=/work",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "TRANSFORMERS_OFFLINE=1",
            "-w",
            "/work",
            "--entrypoint",
            "python3",
            config["image"],
            "-m",
            "scripts.inkling_layer_stitch_screen",
            "--model",
            "/model",
            "--documents",
            "/documents.jsonl",
            "--directory",
            "/result/oracle",
        ]
        cid = sp.check_output(command, text=True).strip()
        save(status, dict(stage="oracle_running", container_id=cid, max_model_requests=4))
        result = sp.run(["sudo", "-n", "docker", "wait", cid], capture_output=True, text=True, timeout=1800, check=True)
        save(root / "outcome.json", dict(exit_code=int(result.stdout.strip()), max_model_requests=4, container_id=cid))
        save(status, dict(stage="complete" if result.stdout.strip() == "0" else "oracle_failed", container_id=cid))
    except Exception as exc:
        save(status, dict(stage="error", error=repr(exc), container_id=cid))
        raise
    finally:
        if cid:
            with (root / "oracle.log").open("w") as log:
                sp.run(["sudo", "-n", "docker", "logs", cid], stdout=log, stderr=sp.STDOUT, check=False)
            sp.run(["sudo", "-n", "docker", "rm", "-f", cid], stdout=sp.DEVNULL, check=False)
        fcntl.flock(lease, fcntl.LOCK_UN)
        lease.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    run(parser.parse_args().config)
