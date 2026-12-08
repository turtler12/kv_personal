"""Bounded shared-lease launcher for one four-request layer-stitch oracle."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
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
                    raise RuntimeError("failed to wait for the shared GPU lease") from None
        save(status, dict(stage="waiting_priority_and_idle_shared_lease"))
        time.sleep(30)
    else:
        save(status, dict(stage="bounded_wait_expired", model_requests=0))
        return
    cid = None
    budget = 2 if config.get("recover_from") else 4
    try:
        with intent.open("x") as stream:
            json.dump(
                dict(
                    max_model_requests=budget,
                    document_selection="first lexicographic excluded -04",
                    cut=36,
                    recovery=bool(config.get("recover_from")),
                ),
                stream,
            )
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
        if config.get("recover_from"):
            command[4:4] = ["-v", config["recover_from"] + ":/prior:ro"]
            command += [
                "--recover-from",
                "/prior/oracle",
                "--recovery-report-sha",
                config["recovery_report_sha"],
                "--recovery-log",
                "/prior/oracle.log",
                "--recovery-log-sha",
                config["recovery_log_sha"],
            ]
        cid = sp.check_output(command, text=True).strip()
        save(status, dict(stage="oracle_running", container_id=cid, max_model_requests=budget))
        result = sp.run(["sudo", "-n", "docker", "wait", cid], capture_output=True, text=True, timeout=1800, check=True)
        save(
            root / "outcome.json",
            dict(exit_code=int(result.stdout.strip()), max_model_requests=budget, container_id=cid),
        )
        if config.get("recover_from") and result.stdout.strip() == "0":
            final = json.loads((root / "oracle/screen.json").read_text())
            if (
                not final.get("passed")
                or not final.get("complete")
                or final.get("work_counts", {}).get("completed") != 4
            ):
                raise ValueError("recovery did not prove all four logical terminals")
            original = Path(config["recover_from"]) / "oracle/screen.json"
            raw = original.read_bytes()
            if hashlib.sha256(raw).hexdigest() != config["recovery_report_sha"]:
                raise ValueError("original failure changed while recovery ran")
            final["recovery"]["completed_report_path"] = str(root / "oracle/screen.json")
            archive = original.with_name("screen.failed-" + config["recovery_report_sha"] + ".json")
            if os.access(original.parent, os.W_OK):
                with archive.open("xb") as stream:
                    stream.write(raw)
                save(original, final)
            else:
                # The original native Docker capture commonly owns this directory.
                # Limit privileged writes to preserving that exact failed report
                # and atomically publishing this verified recovery proof.
                script = """import hashlib,json,pathlib,sys
p=pathlib.Path(sys.argv[1]);expected=sys.argv[2];raw=p.read_bytes()
assert hashlib.sha256(raw).hexdigest()==expected
value=json.load(sys.stdin);assert value['passed'] and value['complete'] and value['work_counts']['completed']==4
with p.with_name('screen.failed-'+expected+'.json').open('xb') as f:f.write(raw)
t=p.with_name('screen.recovery-'+expected+'.tmp');t.write_text(json.dumps(value,indent=2)+'\\n');t.replace(p)
"""
                sp.run(
                    ["sudo", "-n", "python3", "-c", script, str(original), config["recovery_report_sha"]],
                    input=json.dumps(final),
                    text=True,
                    check=True,
                )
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
