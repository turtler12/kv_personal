"""Detached, lease-safe long9 queue. Requires an explicit frozen real plan pin.

One attempt per phase, three windows, no reference sidecar mounted in model
containers. Native Mini/Small references are standalone; paired service clocks
are measured separately. Only exact containers created here are stopped.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import signal
import subprocess as sp
import tarfile
import time
from pathlib import Path

from scripts.inkling_compact_timing_runner import gpu_idle, ready, save
from scripts.inkling_selective_timing_runner import docker_command, run_profile, sha

MODULE = "kvt_vllm.inkling_long_quality_runtime"
WINDOWS = (65536, 131072, 262144)


def frozen_bundle(config, root):
    source = Path(config["frozen_inputs"])
    manifest = json.loads((source / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if Path(name).name != name or sha(source / name) != expected:
            raise ValueError("frozen input physical SHA mismatch")
    plan = json.loads((source / "runtime-plan.json").read_text())
    if plan["plan_sha256"] != config["approved_plan_sha256"] or len(plan["items"]) != 9:
        raise ValueError("actual nine-case index must be pinned before queue activation")
    bundle = {
        k: json.loads((source / name).read_text())
        for k, name in [("plan", "runtime-plan.json"), ("routes", "routes.json"), ("index", "index.json")]
    }
    path = root / "runtime-only.json"
    if path.exists():
        if json.loads(path.read_text()) != bundle:
            raise ValueError("runtime freeze changed")
    else:
        save(path, bundle)
    save(
        root / "quality-gate.json",
        dict(
            valid=True,
            generated_before_answers=True,
            approved_plan_sha256=plan["plan_sha256"],
            input_manifest_sha256=sha(source / "manifest.json"),
            quality_threshold_applied=False,
            seal_access=False,
        ),
    )
    return path, bundle


def standalone(config, spec, root, role):
    phase = "native-" + role
    directory = root / "standalone" / str(spec["length"]) / role
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "outcome.json").exists():
        if json.loads((directory / "outcome.json").read_text())["status"] != "complete":
            raise ValueError("prior standalone attempt failed")
        return
    if (directory / "intent.json").exists():
        raise ValueError("interrupted standalone attempt; no automatic repeat")
    save(
        directory / "intent.json",
        dict(
            phase=phase,
            window=spec["length"],
            answers=config.get("native_case_count", 3),
            timing_controls=config.get("native_case_count", 3) if role == "small" else 0,
            full_original_inputs=True,
            donor_capture=False,
        ),
    )
    created = []
    outcome = dict(status="error")
    deadline = time.monotonic() + config["profile_timeout_seconds"]
    try:
        devices = "0,1,2,3,4,5,6,7" if role == "small" else "0,1,2,3"
        port = config[role + "_port"]
        tp = 8 if role == "small" else 4
        command = docker_command(config, directory, devices)
        command.insert(4, "-d")
        command += [
            config["image"],
            "-m",
            config.get("backend_module", MODULE),
            "serve",
            "--role",
            role,
            "--model",
            "/models/" + role.title(),
            "--revision",
            config["revisions"][role],
            "--tp",
            str(tp),
            "--max-model-len",
            str(spec.get("native_max_model_len", spec["length"] + 1)),
            "--kv-bytes",
            str(spec["standalone_" + role + "_kv_bytes"]),
            "--batch-tokens",
            str(min(config["standalone_batch_tokens"], 1024)),
            "--gpu-memory-utilization",
            str(config[role + "_memory_utilization"]),
            "--port",
            str(port),
            "--directory",
            config["shared_directory"] + "/native-" + role + "/" + str(spec["length"]),
        ]
        cid = sp.check_output(command, text=True).strip()
        created.append(("service", cid))
        save(directory / "launch.json", dict(command=command, container_id=cid))
        metadata = ready(port, cid, min(deadline, time.monotonic() + 900))
        save(directory / "ready.json", metadata)
        command = docker_command(config, directory, "7" if role == "small" else "4")
        command.insert(4, "-d")
        command += [
            "-e",
            "INKLING_LONG_PHASE=" + phase,
            config["image"],
            "-m",
            config.get("backend_module", MODULE),
            "measure",
            "--inputs",
            "/inputs.jsonl",
            "--length",
            str(spec["length"]),
            "--checkpoint",
            "/checkpoint",
            "--tokenizer",
            "/models/Mini/tokenizer.json",
            "--output",
            "/result/measurements",
            "--mini-port",
            str(config["mini_port"]),
            "--small-port",
            str(config["small_port"]),
            "--directory",
            config["shared_directory"] + "/native-" + role + "/" + str(spec["length"]),
        ]
        cid = sp.check_output(command, text=True).strip()
        created.append(("measurement", cid))
        save(directory / "measurement-launch.json", dict(command=command, container_id=cid))
        while time.monotonic() < deadline:
            state = json.loads(
                sp.check_output(["sudo", "-n", "docker", "inspect", cid, "--format", "{{json .State}}"], text=True)
            )
            if not state["Running"]:
                if state["ExitCode"] != 0:
                    raise RuntimeError(f"standalone {phase} exited {state['ExitCode']}")
                outcome.update(
                    status="complete", summary=json.loads((directory / "measurements/summary.json").read_text())
                )
                break
            time.sleep(5)
        else:
            raise TimeoutError("bounded standalone deadline")
    except Exception as e:
        outcome["error"] = repr(e)
    finally:
        for name, cid in reversed(created):
            sp.run(["sudo", "-n", "docker", "stop", "-t", "20", cid], stdout=sp.DEVNULL, stderr=sp.DEVNULL, timeout=40)
            with (directory / (name + ".log")).open("w") as f:
                sp.run(["sudo", "-n", "docker", "logs", cid], stdout=f, stderr=sp.STDOUT, timeout=30)
            with (directory / (name + "-inspect.json")).open("w") as f:
                sp.run(["sudo", "-n", "docker", "inspect", cid], stdout=f, timeout=30)
        outcome["only_owned_containers_stopped"] = [cid for _, cid in created]
        save(directory / "outcome.json", outcome)
    if outcome["status"] != "complete":
        raise RuntimeError(outcome)


def acquire(config, root):
    lease = Path(config["gpu_lock"]).open("a")
    while True:
        # Queue for this phase while other model jobs own the host. Polling
        # can miss every handoff between short, back-to-back GPU stages.
        fcntl.flock(lease, fcntl.LOCK_EX)
        if gpu_idle():
            return lease
        fcntl.flock(lease, fcntl.LOCK_UN)
        time.sleep(15)


def publish(config, root):
    package = root / "long9-evidence.tar.gz"
    if not package.exists():
        files = [
            p
            for p in root.rglob("*")
            if p.is_file() and p.suffix in {".json", ".jsonl", ".log", ".gz"} and p.name != "long9-evidence.tar.gz"
        ]
        with tarfile.open(package.with_suffix(".partial"), "w:gz") as tf:
            for p in sorted(files):
                tf.add(p, arcname=p.relative_to(root))
            frozen = Path(config["frozen_inputs"])
            manifest = json.loads((frozen / "manifest.json").read_text())
            tf.add(frozen / "manifest.json", arcname="offline-scoring/input-manifest.json")
            for name, expected in manifest["files"].items():
                if Path(name).name != name or sha(frozen / name) != expected:
                    raise ValueError("pre-query frozen input changed before archive")
                tf.add(frozen / name, arcname="offline-scoring/" + name)
        package.with_suffix(".partial").replace(package)
    dest = config["archive"].rstrip("/") + "/long9-evidence.tar.gz"
    sp.run(["rclone", "copyto", "--immutable", str(package), dest], check=True)
    with sp.Popen(["rclone", "cat", dest], stdout=sp.PIPE) as proc:
        h = hashlib.sha256()
        for block in iter(lambda: proc.stdout.read(2**20), b""):
            h.update(block)
        if proc.wait() != 0 or h.hexdigest() != sha(package):
            raise ValueError("archive roundtrip differs")
    receipt = dict(
        readback_verified=True,
        archive=dest,
        sha256=sha(package),
        bytes=package.stat().st_size,
        files={
            str(p.relative_to(root)): sha(p)
            for p in root.rglob("*.json")
            if p.name != "verified.json" and p != root / "status.json"
        },
    )
    save(root / "verified.json", receipt)
    sp.run(
        [
            "rclone",
            "copyto",
            "--immutable",
            str(root / "verified.json"),
            config["archive"].rstrip("/") + "/verified.json",
        ],
        check=True,
    )


def main(config):
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "supervisor.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inputs, bundle = frozen_bundle(config, root)
        config = dict(config, inputs=str(inputs), backend_module=MODULE, separate_profile_stores=True)
        if tuple(p["length"] for p in config["profiles"]) != WINDOWS:
            raise ValueError("wrong declared lengths")
        save(root / "status.json", dict(stage="waiting_for_first_dev64_timing_terminal"))
        while True:
            predecessor = Path(config["dev64_timing_outcome"])
            if predecessor.exists() and json.loads(predecessor.read_text()).get("status") in {
                "complete",
                "error",
                "interrupted_previous_attempt",
            }:
                break
            time.sleep(15)
        for spec in config["profiles"]:
            jobs = [j for j in bundle["plan"]["items"] if j["declared_window"] == spec["length"]]
            config["panel_intent"] = dict(
                planned_prompt_ids=[j["uid"] for j in jobs],
                planned_native_controls=3,
                planned_routed_timing_requests=3,
                planned_answer_requests="3 routed + forced-only-fallback; standalone native answers reused",
                planned_forced_timing_diagnostics=sum(
                    bundle["routes"]["routes"][j["uid"]]["route"] == "native" for j in jobs
                ),
                original_plan_sha256=bundle["plan"]["plan_sha256"],
                reference_sidecar_not_mounted=True,
            )
            for phase in ["native-mini", "native-small", "stock-small", "paired"]:
                save(root / "status.json", dict(stage="waiting_for_gpu_lease", phase=phase, length=spec["length"]))
                with acquire(config, root):
                    save(root / "status.json", dict(stage="running", phase=phase, length=spec["length"]))
                    if phase == "stock-small":
                        from scripts.inkling_long_quality_stock import run

                        run(config, spec, root, bundle)
                    elif phase == "paired":
                        run_profile(config, spec, root)
                        outcome = json.loads((root / "profiles" / str(spec["length"]) / "outcome.json").read_text())
                        if outcome["status"] != "complete":
                            raise RuntimeError(outcome)
                    else:
                        standalone(config, spec, root, phase.removeprefix("native-"))
                save(root / "status.json", dict(stage="yielding_between_phases", phase=phase, length=spec["length"]))
                time.sleep(config.get("yield_between_phases_seconds", 30))
        save(root / "status.json", dict(stage="all_model_requests_complete_gpu_released"))
        publish(config, root)
        save(root / "status.json", dict(stage="complete", readback_verified=True))


if __name__ == "__main__":

    def terminate(*_):
        raise SystemExit("owned long9 supervisor terminated; no automatic replay")

    for event in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(event, terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    a = parser.parse_args()
    c = json.loads(a.config.read_text())
    try:
        main(c)
    except BaseException as e:
        save(Path(c["output"]) / "status.json", dict(stage="failed", error=repr(e), automatic_retry=False))
        raise
