"""Private finite full-KL supervisor, fair leases and receipt-last R2 backup."""

import argparse
import fcntl
import json
import subprocess as sp
import time
from pathlib import Path

from scripts.inkling_dense_hidden_run import save
from scripts.inkling_full_kl_policy import SETTINGS, SETTINGS_SHA
from scripts.inkling_long_quality_runner import acquire
from scripts.inkling_question_residual_run import mirror, priorities_ready, publish, read, sha


def command(config, phase, gpu):
    root = Path(config["root"])
    result = [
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
        "HF_HUB_OFFLINE=1",
        "-e",
        "TRANSFORMERS_OFFLINE=1",
    ]
    for source, target, mode in [
        (config["code"], "/code", "ro"),
        (str(root), "/run", "rw"),
        (config["basis"], "/basis", "ro"),
        (config["prior"], "/prior", "ro"),
        (config["linked"], "/linked", "ro"),
        (config["checkpoint"], "/checkpoint", "ro"),
        (config["models"], "/models", "ro"),
        (config["engine_config"], "/engine.json", "ro"),
        (config["kernel_cache"], "/root/.cache/flashinfer", "rw"),
    ]:
        result += ["-v", source + ":" + target + ":" + mode]
    if phase == "score":
        result += ["-v", config["references"] + ":/references:ro"]
    result += ["--gpus", "all"] if gpu else ["--runtime=runc", "-e", "NVIDIA_VISIBLE_DEVICES=void"]
    if phase == "score":
        return result + [
            "--entrypoint",
            "python3",
            config["image"],
            "-P",
            "-m",
            "scripts.inkling_full_kl_score",
            "--directory",
            "/run/results/qa",
            "--references",
            "/references",
        ]
    result += [
        "--entrypoint",
        "python3",
        config["image"],
        "-P",
        "-m",
        "kvt_vllm.inkling_full_kl",
        phase,
        "--directory",
        "/run/results",
        "--basis",
        "/basis",
        "--prior",
        "/prior",
        "--linked",
        "/linked",
        "--checkpoint",
        "/checkpoint",
        "--engine-config",
        "/engine.json",
        "--model",
        "/models/Small",
        "--revision",
        config["small_revision"],
    ]
    return result


def phase(config, name, gpu):
    root = Path(config["root"])
    outcome, intent = root / (name + "-outcome.json"), root / (name + "-intent.json")
    if outcome.exists():
        if read(outcome)["exit_code"] != 0:
            raise ValueError("prior failed phase retained; no automatic retry: " + name)
        return
    if intent.exists():
        raise ValueError("interrupted phase retained; reconcile requests before explicit recovery")
    save(intent, dict(phase=name, time=time.time(), settings_sha256=SETTINGS_SHA))
    cid, result = None, dict(exit_code=-1)
    try:
        cmd = command(config, name, gpu)
        cid = sp.check_output(cmd, text=True).strip()
        save(root / (name + "-launch.json"), dict(command=cmd, container_id=cid))
        deadline = time.monotonic() + config["phase_seconds"]
        while time.monotonic() < deadline:
            state = json.loads(
                sp.check_output(["sudo", "-n", "docker", "inspect", cid, "--format", "{{json .State}}"], text=True)
            )
            if not state["Running"]:
                result = dict(exit_code=state["ExitCode"], container_id=cid)
                if state["ExitCode"]:
                    raise RuntimeError("phase failed: " + name)
                return
            mirror(config)
            time.sleep(20)
        raise TimeoutError("finite phase deadline")
    except BaseException as error:
        result["error"] = repr(error)
        raise
    finally:
        if cid:
            sp.run(["sudo", "-n", "docker", "stop", "-t", "20", cid], stdout=sp.DEVNULL, timeout=45, check=False)
            with (root / (name + ".log")).open("w") as log:
                sp.run(["sudo", "-n", "docker", "logs", cid], stdout=log, stderr=sp.STDOUT, timeout=30, check=False)
            with (root / (name + "-inspect.json")).open("w") as output:
                sp.run(["sudo", "-n", "docker", "inspect", cid], stdout=output, timeout=30, check=False)
        save(outcome, result)
        mirror(config)


def freeze(config):
    root = Path(config["root"])
    value = dict(
        settings=SETTINGS,
        settings_sha256=SETTINGS_SHA,
        source_revision=config["source_revision"],
        expected_basis_plan=None,
        expected_public_references="8796a62c7e4ba6ba6a80fa39fc91135300b4c16c3e27084e5f9af19816df2544",
        source_sha256=config["source_sha256"],
        no_external_publication=True,
    )
    # The base plan pin is checked by basis.checked_plan at runtime as well.
    from scripts.inkling_question_residual_run import PLAN

    value["expected_basis_plan"] = PLAN
    path = root / "preregistration.json"
    if path.exists() and read(path) != value:
        raise ValueError("frozen full-KL preregistration changed")
    save(path, value)
    target = config["archive"].rstrip("/") + "/freeze/preregistration.json"
    sp.run(["rclone", "copyto", "--immutable", str(path), target], check=True)
    raw = sp.check_output(["rclone", "cat", target])
    import hashlib

    if hashlib.sha256(raw).hexdigest() != sha(path):
        raise ValueError("private registration readback failed")
    save(root / "freeze-verified.json", dict(readback_verified=True, sha256=sha(path), archive=target))


def run(config):
    root = Path(config["root"])
    root.mkdir(exist_ok=True)
    with (root / "supervisor.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, expected in config["source_sha256"].items():
            if sha(Path(config["code"]) / name) != expected:
                raise ValueError("source changed: " + name)
        freeze(config)
        save(root / "status.json", dict(stage="waiting_real_rank16_basis", model_requests=0))
        while True:
            index = Path(config["basis"]) / "adapter/index.json"
            if index.exists() and read(index).get("complete"):
                break
            upstream = Path(config["basis"]).parent / "status.json"
            if upstream.exists() and read(upstream).get("stage") in {
                "model_complete",
                "negative_stop",
                "not_triggered",
                "failed",
            }:
                save(
                    root / "status.json",
                    dict(
                        stage="negative_stop",
                        public_requests=0,
                        reason="upstream rank16 terminated without a complete basis",
                        upstream_status_sha256=sha(upstream),
                        upstream_status=read(upstream),
                    ),
                )
                publish(config)
                return
            time.sleep(30)
        for name in ("init", "parity", "fit", "excluded", "qa-prepare", "qa", "qa-check", "score"):
            gpu = name in ("parity", "fit", "excluded", "qa")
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
                    phase(config, name, True)
            else:
                phase(config, name, False)
            if name == "excluded":
                from scripts.inkling_full_kl_audit import audit

                audit(root / "results")
            if name == "excluded" and not read(root / "results/excluded-verdict.json")["passed"]:
                save(root / "status.json", dict(stage="negative_stop", public_requests=0))
                publish(config)
                return
        save(
            root / "status.json",
            dict(stage="model_complete", public_requests=4, official_scoring_complete=True, promotion_authorized=False),
        )
        publish(config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    cfg = read(parser.parse_args().config)
    try:
        run(cfg)
    except BaseException as error:
        save(Path(cfg["root"]) / "status.json", dict(stage="failed", error=repr(error), no_automatic_retry=True))
        raise
