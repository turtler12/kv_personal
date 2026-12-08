"""Bounded manual launch supervisor for the compact-wide timing candidate.

Waits for named predecessor sessions, then takes the shared host GPU lock and
rechecks actual idleness. Stops only container IDs it created. No retries after
an outcome or partially created measurement directory. Failed capacities stay
failed; longer prompts are never truncated. Separate long-window time gate.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess as sp
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

UTC = timezone.utc  # noqa: UP017 -- host supervisor supports Python 3.10


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def predecessor_running(names):
    return any(sp.run(["tmux", "has-session", "-t", "=" + name.lstrip("=")], stdout=sp.DEVNULL, stderr=sp.DEVNULL).returncode == 0 for name in names)


def quality_pending(config_path):
    # Operators may add future quality jobs without restarting a waiting sweep.
    current = json.loads(Path(config_path).read_text())
    return predecessor_running(current["wait_sessions"])


def gpu_idle():
    return not sp.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()


def base_command(config, profile_dir, devices):
    extra_mounts = ["-v", config["early_checkpoint"] + ":/early24:ro"] if "early_checkpoint" in config else []
    if "development_plan" in config:
        extra_mounts += ["-v", config["development_plan"] + ":/development.json:ro"]
    command = ["sudo", "-n", "docker", "run", "--ipc=host", "--uts=host", "--network=host", "--gpus", '"device=' + devices + '"',
            "-v", config["code"] + ":/work:ro", "-v", config["models"] + ":/models:ro",
            *extra_mounts, "-v", config["checkpoint"] + ":/checkpoint:ro", "-v", str(profile_dir) + ":/result",
            "-v", config["inputs"] + ":/inputs.jsonl:ro", "-v", config["overnight_inputs"] + ":/overnight.jsonl:ro",
            "-e", "PYTHONPATH=/work", "-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1",
            "-e", "OMP_NUM_THREADS=4", "-w", "/work", "--entrypoint", "python3"]
    if config.get("kernel_cache"):
        command[4:4] = ["-v", config["kernel_cache"] + ":/root/.cache/flashinfer"]
    return command


def ready(port, cid, deadline):
    while time.monotonic() < deadline:
        state = sp.check_output(["sudo", "-n", "docker", "inspect", cid, "--format", "{{.State.Running}}"], text=True).strip()
        if state != "true":
            raise RuntimeError(f"owned service {cid} exited before readiness")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/ready", timeout=2) as response:
                return json.load(response)
        except (OSError, ValueError):
            time.sleep(2)
    raise TimeoutError("resident service readiness deadline exceeded")


def run_profile(config, spec, root):
    directory = root / str(spec["length"])
    directory.mkdir(exist_ok=True)
    if (directory / "outcome.json").exists():
        return
    if (directory / "intent.json").exists():
        save(directory / "outcome.json", {"status": "interrupted_previous_attempt", "repeated": False})
        return
    intent = {"profile": spec, "planned_prompt_ids": [f"realtext-{i}-{spec['length']}" for i in range(3)],
                                     "planned_native_controls": 3, "planned_compact_requests": 3,
                                     "additional_native_head_captures": 3, "source_full_prompt_forwards": 3}
    if "development_plan" in config:
        intent = {"profile": spec, "selection": "first original question per task", "planned_native_controls": 8,
                  "planned_routed_requests": 8, "native_fallback": "frozen short/diffuse rule",
                  "development_plan": config["development_plan"]}
    save(directory / "intent.json", intent)
    created = []
    outcome = {"status": "error", "profile": spec, "started_utc": datetime.now(UTC).isoformat()}
    deadline = time.monotonic() + config.get("profile_timeout_seconds", 7200)
    try:
        for role, devices, tp, port in (("small", "0,1,2,3,4,5,6,7", 8, 18631), ("mini", "0,1,2,3", 4, 18630)):
            command = base_command(config, directory, devices)
            command.insert(4, "-d")
            command.extend([config["image"], "-m", config.get("backend_module", "kvt_vllm.inkling_compact_timing"), "serve", "--role", role,
                            "--model", "/models/" + role.title(), "--revision", config["revisions"][role], "--tp", str(tp),
                            "--max-model-len", str(spec["length"] + 1), "--kv-bytes", str(spec[role + "_kv_bytes"]),
                            "--gpu-memory-utilization", str(config[role + "_memory_utilization"]),
                            "--batch-tokens", "1024", "--port", str(port), "--directory", config.get("shared_directory", "/result/store")])
            cid = sp.check_output(command, text=True).strip()
            created.append((role, cid))
            save(directory / (role + "-launch.json"), {"command": command, "container_id": cid})
            metadata = ready(port, cid, min(deadline, time.monotonic() + 900))
            save(directory / (role + "-ready.json"), metadata)
        command = base_command(config, directory, "4")
        command.extend([config["image"], "-m", config.get("backend_module", "kvt_vllm.inkling_compact_timing"), "measure", "--directory", config.get("shared_directory", "/result/store"),
                        "--inputs", "/inputs.jsonl" if spec["length"] <= 262144 else "/overnight.jsonl",
                        "--length", str(spec["length"]), "--checkpoint", "/checkpoint", "--tokenizer", "/models/Mini/tokenizer.json",
                        "--output", "/result/measurements", "--mini-port", "18630", "--small-port", "18631", "--device", "cuda:0"])
        # Measure process is also detached by Docker, retaining its exact ID for bounded cleanup.
        command.insert(4, "-d")
        cid = sp.check_output(command, text=True).strip()
        created.append(("measurement", cid))
        save(directory / "measurement-launch.json", {"command": command, "container_id": cid})
        while time.monotonic() < deadline:
            state = json.loads(sp.check_output(["sudo", "-n", "docker", "inspect", cid, "--format", "{{json .State}}"], text=True))
            if not state["Running"]:
                if state["ExitCode"] != 0:
                    raise RuntimeError(f"measurement exited {state['ExitCode']}")
                outcome.update(status="complete", summary=json.loads((directory / "measurements/summary.json").read_text()))
                break
            time.sleep(5)
        else:
            raise TimeoutError("bounded profile deadline exceeded")
    except Exception as exc:
        outcome["error"] = repr(exc)
    finally:
        for role, cid in reversed(created):
            sp.run(["sudo", "-n", "docker", "stop", "-t", "20", cid], stdout=sp.DEVNULL, stderr=sp.DEVNULL, timeout=40)
            with (directory / (role + ".log")).open("w") as stream:
                sp.run(["sudo", "-n", "docker", "logs", cid], stdout=stream, stderr=sp.STDOUT, timeout=30)
            with (directory / (role + "-inspect.json")).open("w") as stream:
                sp.run(["sudo", "-n", "docker", "inspect", cid], stdout=stream, check=True, timeout=30)
        outcome["finished_utc"] = datetime.now(UTC).isoformat()
        outcome["only_owned_containers_stopped"] = [cid for _, cid in created]
        save(directory / "outcome.json", outcome)


def main():
    def terminate(*_):
        raise SystemExit("owned timing supervisor received termination")
    for event in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(event, terminate)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    config = json.loads(args.config.read_text())
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "supervisor.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while quality_pending(args.config):
            save(root / "status.json", {"stage": "waiting_for_existing_evaluations", "pid": os.getpid()})
            time.sleep(30)
        for required in config.get("wait_outcomes", []):
            while not Path(required).is_file():
                save(root / "status.json", {"stage": "waiting_for_predecessor_outcome", "path": required, "pid": os.getpid()})
                time.sleep(30)
            if config.get("require_successful_predecessors", False):
                outcome = json.loads(Path(required).read_text())
                successful = outcome.get("summary", {}).get("arms", {}).get("compact-wide", {}).get("successful", 0)
                if outcome.get("status") != "complete" or successful == 0:
                    save(root / "status.json", {"stage": "blocked_predecessor_not_successful", "path": required,
                                               "pid": os.getpid(), "model_requests_started": 0})
                    return
        for spec in config["profiles"]:
            if spec["length"] > 262144:
                while datetime.now(UTC) < datetime.fromisoformat(config["overnight_not_before_utc"]):
                    save(root / "status.json", {"stage": "waiting_for_overnight_window", "pid": os.getpid()})
                    time.sleep(30)
            while True:
                if quality_pending(args.config):
                    save(root / "status.json", {"stage": "yielding_to_quality", "pid": os.getpid(), "length": spec["length"]})
                    time.sleep(30)
                    continue
                with Path(config["gpu_lock"]).open("a") as lease:
                    save(root / "status.json", {"stage": "waiting_for_shared_gpu_lock", "pid": os.getpid(), "length": spec["length"]})
                    try:
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        time.sleep(10)
                        continue
                    if gpu_idle() and not quality_pending(args.config):
                        save(root / "status.json", {"stage": "running", "pid": os.getpid(), "length": spec["length"]})
                        run_profile(config, spec, root)
                        break
                save(root / "status.json", {"stage": "waiting_for_unowned_gpu_jobs", "pid": os.getpid()})
                time.sleep(30)
        save(root / "status.json", {"stage": "complete", "pid": os.getpid()})


if __name__ == "__main__":
    main()
