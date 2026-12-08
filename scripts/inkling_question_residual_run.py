"""Single-instance CPU gate and finite, lease-safe rank16 experiment supervisor."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import subprocess as sp
import tarfile
import time
from pathlib import Path

from scripts.inkling_dense_hidden_run import save
from scripts.inkling_long_quality_runner import acquire

PLAN = "9c3f36bd231d6695d8849689cbf825e104444a8bcfe58bc1e92187d28ccf0b51"
DECLARATION = "cbc59e7919cc7d5af0259ea350ec04b1dad4e7aff8a8fb1698e7e57bed7a46d3"
LINKED = "8796a62c7e4ba6ba6a80fa39fc91135300b4c16c3e27084e5f9af19816df2544"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def trigger(directory, expected_uids):
    directory = Path(directory)
    if not (directory / "status.json").exists() or read(directory / "status.json").get("stage") != "complete":
        return None
    receipt = read(directory / "verified.json")
    if not receipt.get("readback_verified"):
        raise ValueError("complete official output lacks readback proof")
    filename = "all-long-paired.jsonl"
    if receipt.get("files", {}).get(filename) != sha(directory / filename):
        raise ValueError("official paired32 physical SHA differs")
    rows = [json.loads(line) for line in (directory / filename).read_text().splitlines()]
    if len(rows) != 32 or len({r["uid"] for r in rows}) != 32 or {r["uid"] for r in rows} != set(expected_uids):
        raise ValueError("wrong complete32 original UID population")
    failures = []
    for row in rows:
        answers = row["answers"]
        for arm in ("big", "mapped", "evidence_only"):
            answer = answers[arm]
            if answer.get("score_status") != "scored" or not isinstance(answer.get("score"), (int, float)):
                raise ValueError("all32 arms must be officially scored")
        if (
            answers["mapped"]["source_plan_sha256"] != LINKED
            or answers["evidence_only"]["source_plan_sha256"] != LINKED
        ):
            raise ValueError("official answer source plan differs")
        if answers["mapped"]["generation"] != answers["evidence_only"]["generation"]:
            raise ValueError("paired generation settings differ")
        if answers["big"]["score"] == 1 and answers["mapped"]["score"] < 1 and answers["evidence_only"]["score"] == 1:
            failures.append(row["uid"])
    return dict(
        passed=bool(failures),
        matched_information_preserving_failure_uids=failures,
        n=32,
        official_receipt_sha256=sha(directory / "verified.json"),
        paired_sha256=sha(directory / filename),
        public_labels_used_for_training_or_hyperparameters=False,
    )


def priorities_ready(config):
    for gate in config["priority_gates"]:
        path = Path(gate["path"])
        if not path.exists():
            if gate.get("only_if_present"):
                continue
            return False
        state = read(path).get("stage")
        if state not in gate["allowed_stages"]:
            return False
    return True


def mirror(config):
    source = Path(config["root"]) / "results/qa"
    if source.exists():
        target = Path(config["mirror"])
        target.mkdir(parents=True, exist_ok=True)
        sp.run(["rsync", "-rt", "--exclude=*.pt", str(source) + "/", str(target) + "/"], check=True)


def phase(config, name, gpu=False):
    root = Path(config["root"])
    outcome = root / (name + "-outcome.json")
    if outcome.exists():
        if read(outcome)["exit_code"] != 0:
            raise ValueError("failed prior phase; preserved, no automatic retry: " + name)
        return
    with (root / (name + "-intent.json")).open("x") as f:
        json.dump(dict(phase=name, started=time.time(), no_automatic_retry=True), f)
    model = "Mini" if name == "donor" else "Small"
    revision = config["mini_revision" if name == "donor" else "small_revision"]
    command = [
        "sudo",
        "-n",
        "docker",
        "run",
        "-d",
        "--ipc=host",
        "--uts=host",
        "--cpus=8",
        "--memory=64g",
        "-e",
        "PYTHONPATH=/code",
        "-e",
        "OMP_NUM_THREADS=8",
        "-e",
        "MKL_NUM_THREADS=8",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "TRANSFORMERS_OFFLINE=1",
    ]
    mounts = [
        (config["code"], "/code", "ro"),
        (str(root), "/run", "rw"),
        (config["models"], "/models", "ro"),
        (config["checkpoint"], "/checkpoint", "ro"),
        (config["prior"], "/prior", "ro"),
        (config["linked"], "/linked", "ro"),
        (config["engine_config"], "/engine.json", "ro"),
        (config["kernel_cache"], "/root/.cache/flashinfer", "rw"),
    ]
    for source, target, mode in mounts:
        command += ["-v", source + ":" + target + ":" + mode]
    command += (
        ["--gpus", '"device=0"' if name == "donor" else "all"]
        if gpu
        else ["--runtime=runc", "-e", "NVIDIA_VISIBLE_DEVICES=void"]
    )
    command += [
        "--entrypoint",
        "python3",
        config["image"],
        "-P",
        "-m",
        "kvt_vllm.inkling_question_pipeline",
        name,
        "--directory",
        "/run/results",
        "--prior",
        "/prior",
        "--linked",
        "/linked",
        "--checkpoint",
        "/checkpoint",
        "--engine-config",
        "/engine.json",
        "--model",
        "/models/" + model,
        "--revision",
        revision,
        "--small-revision",
        config["small_revision"],
    ]
    cid = None
    result = {"exit_code": -1}
    try:
        cid = sp.check_output(command, text=True).strip()
        save(root / (name + "-launch.json"), dict(command=command, container_id=cid))
        deadline = time.monotonic() + config["cpu_fit_seconds" if name == "fit" else "phase_seconds"]
        while time.monotonic() < deadline:
            state = json.loads(
                sp.check_output(["sudo", "-n", "docker", "inspect", cid, "--format", "{{json .State}}"], text=True)
            )
            if not state["Running"]:
                result = {"exit_code": state["ExitCode"], "container_id": cid}
                if state["ExitCode"]:
                    raise RuntimeError(name + " failed " + str(state["ExitCode"]))
                return
            mirror(config)
            time.sleep(20)
        raise TimeoutError(name + " finite deadline exceeded")
    except BaseException as error:
        result["error"] = repr(error)
        raise
    finally:
        if cid:
            sp.run(["sudo", "-n", "docker", "stop", "-t", "20", cid], stdout=sp.DEVNULL, stderr=sp.DEVNULL, timeout=40)
            with (root / (name + ".log")).open("w") as log:
                sp.run(["sudo", "-n", "docker", "logs", cid], stdout=log, stderr=sp.STDOUT, timeout=30)
            with (root / (name + "-inspect.json")).open("w") as output:
                sp.run(["sudo", "-n", "docker", "inspect", cid], stdout=output, timeout=30)
        save(outcome, result)
        mirror(config)


def publish(config):
    root = Path(config["root"])
    archive = root / "evidence.tar.gz"
    if not archive.exists():
        with tarfile.open(archive.with_suffix(".partial"), "w:gz") as tf:
            for path in sorted(root.rglob("*")):
                if (
                    path.is_file()
                    and not path.is_relative_to(root / "code")
                    and (
                        path.suffix in (".json", ".jsonl", ".log")
                        or (path.suffix == ".pt" and path.is_relative_to(root / "results/adapter"))
                    )
                ):
                    tf.add(path, arcname=str(path.relative_to(root)))
        archive.with_suffix(".partial").rename(archive)
    remote = config["archive"].rstrip("/")
    sp.run(["rclone", "copyto", "--immutable", str(archive), remote + "/evidence.tar.gz"], check=True)
    process = sp.Popen(["rclone", "cat", remote + "/evidence.tar.gz"], stdout=sp.PIPE)
    h = hashlib.sha256()
    for block in iter(lambda: process.stdout.read(8 << 20), b""):
        h.update(block)
    if process.wait() != 0 or h.hexdigest() != sha(archive):
        raise ValueError("private archive readback mismatch")
    save(
        root / "verified.json",
        dict(
            readback_verified=True,
            sha256=sha(archive),
            archive=remote + "/evidence.tar.gz",
            raw_capture_tensors="retained on host; physical SHA indices archived",
            status=read(root / "status.json"),
        ),
    )
    sp.run(["rclone", "copyto", "--immutable", str(root / "verified.json"), remote + "/verified.json"], check=True)


def run(config):
    root = Path(config["root"])
    with (root / "supervisor.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, expected in config["frozen_sha256"].items():
            if sha(root / name) != expected:
                raise ValueError("frozen local bytes changed: " + name)
        plan = read(root / "results/plan.json")
        if plan["plan_sha256"] != PLAN or plan["declaration"]["declaration_sha256"] != DECLARATION:
            raise ValueError("unregistered experiment")
        linked = read(Path(config["linked"]) / "plan.json")
        if linked["plan_sha256"] != LINKED:
            raise ValueError("different linked population")
        save(root / "status.json", dict(stage="waiting_verified_complete32_trigger", model_requests=0))
        while True:
            result = trigger(config["trigger_directory"], [j["uid"] for j in linked["items"]])
            if result is not None:
                break
            time.sleep(30)
        save(root / "trigger.json", result)
        if not result["passed"]:
            save(root / "status.json", dict(stage="not_triggered", model_requests=0))
            publish(config)
            return
        phase(config, "init")
        for name in ("donor", "map", "readouts", "fit", "apply", "tune", "excluded", "qa-prepare", "qa", "qa-check"):
            gpu = name in ("donor", "readouts", "tune", "excluded", "qa")
            if gpu:
                save(root / "status.json", dict(stage="waiting_priorities", phase=name))
                while True:
                    while not priorities_ready(config):
                        time.sleep(30)
                    lease = acquire(config, root)
                    if priorities_ready(config):
                        break
                    lease.close()
                with lease:
                    save(root / "status.json", dict(stage="running", phase=name))
                    phase(config, name, gpu=True)
            else:
                save(root / "status.json", dict(stage="running_cpu", phase=name))
                phase(config, name)
            if name in ("tune", "excluded") and not read(root / "results" / (name + "-verdict.json"))["passed"]:
                save(root / "status.json", dict(stage="negative_stop", failed_gate=name, public_qa_requests=0))
                publish(config)
                return
        save(root / "status.json", dict(stage="model_complete", public_qa_requests=4, awaiting_official_scoring=True))
        publish(config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = read(args.config)
    try:
        run(cfg)
    except BaseException as error:
        save(Path(cfg["root"]) / "status.json", dict(stage="failed", error=repr(error), no_automatic_retry=True))
        raise
