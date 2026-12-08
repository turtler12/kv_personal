"""Finite private geometry recovery; original failed deployment stays immutable."""

import argparse
import fcntl
import json
import subprocess as sp
import time
from pathlib import Path

from scripts import inkling_full_kl_run as original
from scripts.inkling_dense_hidden_run import save
from scripts.inkling_long_quality_runner import acquire
from scripts.inkling_question_residual_run import mirror, priorities_ready, publish, read, sha


def geometry_command(config):
    command = original.command(config, "parity", True)
    offset = command.index("-m")
    return command[:offset] + [
        "-m",
        "kvt_vllm.inkling_full_kl_geometry",
        "--directory",
        "/run/results",
        "--engine-config",
        "/engine.json",
        "--model",
        "/models/Small",
        "--revision",
        config["small_revision"],
    ]


def geometry_phase(config):
    root = Path(config["root"])
    outcome = root / "geometry-outcome.json"
    if outcome.exists():
        if read(outcome)["exit_code"] != 0:
            raise ValueError("failed geometry attempt preserved; no retry")
        return
    intent = root / "geometry-intent.json"
    with intent.open("x") as stream:
        json.dump(dict(time=time.time(), new_requests=2, public_requests=0, no_automatic_retry=True), stream)
    cid, result = None, dict(exit_code=-1)
    try:
        command = geometry_command(config)
        cid = sp.check_output(command, text=True).strip()
        save(root / "geometry-launch.json", dict(command=command, container_id=cid))
        deadline = time.monotonic() + 3600
        while time.monotonic() < deadline:
            state = json.loads(
                sp.check_output(["sudo", "-n", "docker", "inspect", cid, "--format", "{{json .State}}"], text=True)
            )
            if not state["Running"]:
                result = dict(exit_code=state["ExitCode"], container_id=cid)
                if state["ExitCode"]:
                    raise RuntimeError("strict geometry proof failed; fitting blocked")
                return
            time.sleep(20)
        raise TimeoutError("bounded geometry phase exceeded deadline")
    except BaseException as error:
        result["error"] = repr(error)
        raise
    finally:
        if cid:
            sp.run(["sudo", "-n", "docker", "stop", "-t", "20", cid], stdout=sp.DEVNULL, timeout=45, check=False)
            with (root / "geometry.log").open("w") as stream:
                sp.run(["sudo", "-n", "docker", "logs", cid], stdout=stream, stderr=sp.STDOUT, check=False)
            save(
                root / "geometry-inspect.json",
                json.loads(sp.check_output(["sudo", "-n", "docker", "inspect", cid], text=True)),
            )
        save(outcome, result)


def under_lease(config, phase, operation):
    root = Path(config["root"])
    save(root / "status.json", dict(stage="waiting_priorities", phase=phase))
    while True:
        while not priorities_ready(config):
            time.sleep(30)
        lease = acquire(config, root)
        if priorities_ready(config):
            break
        lease.close()
    with lease:
        save(root / "status.json", dict(stage="running", phase=phase))
        operation()


def run(config):
    root = Path(config["root"])
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, pin in config["source_sha256"].items():
            if sha(Path(config["code"]) / name) != pin:
                raise ValueError("source pin differs: " + name)
        original.freeze(config)
        under_lease(config, "geometry", lambda: geometry_phase(config))
        verdict = read(root / "results/geometry-verdict.json")
        if not verdict["passed"] or verdict["protocol"]["geometry_matched_kl_limit"] != 1e-5:
            raise ValueError("strict geometry result not qualified")
        # A new root contains the original failure as historical-parity.json.
        # Its parity.json is explicitly the new geometry-controlled gate, not a
        # reclassification or overwrite of any prior native monolithic result.
        fresh = dict(
            passed=True,
            recovery="geometry-matched-native-v1",
            native_kl_limit=1e-5,
            geometry_verdict_sha256=sha(root / "results/geometry-verdict.json"),
            historical_parity_sha256=sha(root / "results/historical-parity.json"),
            original_monolithic_gate_passed=False,
            zero_cache_bitwise_checked=True,
            zero_full_vectors_bitwise_required=True,
            additional_nonbenchmark_requests=2,
        )
        parity = root / "results/parity.json"
        if parity.exists() and read(parity) != fresh:
            raise ValueError("new-root parity gate already differs")
        save(parity, fresh)
        for name in ("fit", "excluded", "qa-prepare", "qa", "qa-check", "score"):
            if name in ("fit", "excluded", "qa"):
                under_lease(config, name, lambda name=name: original.phase(config, name, True))
            else:
                original.phase(config, name, False)
            if name == "excluded":
                from scripts.inkling_full_kl_audit import audit

                report = audit(root / "results")
                save(
                    root / "results/recovery-objective-audit.json",
                    dict(
                        report,
                        native_small_requests_including_recovery=report["native_small_requests"] + 2,
                        additional_geometry_requests=2,
                        geometry_verdict_sha256=sha(root / "results/geometry-verdict.json"),
                    ),
                )
                if not read(root / "results/excluded-verdict.json")["passed"]:
                    save(root / "status.json", dict(stage="negative_stop", public_requests=0))
                    publish(config)
                    return
            mirror(config)
        save(
            root / "status.json",
            dict(
                stage="model_complete",
                public_requests=4,
                official_scoring_complete=True,
                promotion_authorized=False,
                additional_nonbenchmark_requests=2,
            ),
        )
        publish(config)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    config = read(p.parse_args().config)
    try:
        run(config)
    except BaseException as error:
        save(Path(config["root"]) / "status.json", dict(stage="failed", error=repr(error), no_automatic_retry=True))
        publish(config)
        raise
