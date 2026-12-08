"""Single-instance, one-attempt selective32K supervisor; no quality-score threshold.

Host control is standard-library only. The CPU audit checks saved real long4
outputs and physical artifacts before any GPU lease. The normal shared flock,
predecessor terminal, and actual GPU idleness are all required. Never retries
an already attempted profile or interrupts an unowned engine.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess as sp
import time
from datetime import datetime, timezone
from pathlib import Path

from scripts.inkling_compact_timing_runner import gpu_idle, predecessor_running, ready, save

UTC = timezone.utc  # noqa: UP017 -- remote host uses Python 3.10
PLAN_SHA = "2148796063b0056f58d130dc80ac5572d18bb95d04155f5780694bff9a949e50"
CHECKPOINT_SHA = "485065f8099b4abf9582553f2a25f38e1f4af20c69e90f548d2d57f596ff4b80"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(root, checkpoint, output):
    from kvt_vllm import inkling_map as mapping
    from kvt_vllm.inkling_selective_donor import POLICY, validate_job
    from kvt_vllm.inkling_transfer import digest, verify_ranks
    from scripts.inkling_score_candidate import export_records

    plan = json.loads((root / "plan.json").read_text())
    if plan["plan_sha256"] != PLAN_SHA or len(plan["items"]) != 4 or sha(checkpoint / "index.json") != CHECKPOINT_SHA:
        raise ValueError("selective long4 plan/checkpoint changed")
    capture = json.loads((root / "mini/capture.json").read_text())
    mapped = json.loads((root / "mapping.json").read_text())
    adapter = digest([POLICY, CHECKPOINT_SHA])
    if (
        not capture["complete"]
        or capture["plan_sha256"] != PLAN_SHA
        or mapped["plan_sha256"] != PLAN_SHA
        or mapped["mapper_digest"] != adapter
    ):
        raise ValueError("incomplete or wrong source/mapping")
    ids = {j["uid"] for j in plan["items"]}
    if set(capture["records"]) != ids or set(mapped["items"]) != ids:
        raise ValueError("wrong captured/mapped case set")
    records, scores, sources = {}, {}, {}
    for arm in ["mapped_replay", "evidence_only"]:
        records[arm] = {
            j["uid"]: json.loads((root / "replay-responses" / arm / (digest(j["uid"]) + ".json")).read_text())
            for j in plan["items"]
        }
        rows = export_records(plan, records[arm], arm)
        if any(r["score"] is None or r["score_status"] != "scored" for r in rows):
            raise ValueError("long4 quality incomplete; no score threshold is applied")
        scores[arm] = dict(n=4, mean_score=sum(r["score"] for r in rows) / 4, rows=rows)
    for job in plan["items"]:
        validate_job(job)
        uid = job["uid"]
        entry, source = mapped["items"][uid], capture["records"][uid]
        translation = entry["translation"]
        if (
            source["input_ids"] != job["selective"]["donor_input_ids"]
            or not source["request_id"]
            or source != entry["donor_capture"]
        ):
            raise ValueError("actual bounded source receipt mismatch")
        prefix = job["boundary"]["input_ids"][: job["prefix_length"]]
        target_identity = translation["target_identity"]
        if (
            target_identity["world"] != 8
            or translation["mapper_sha256"] != adapter
            or translation["selective"] != job["selective"]
        ):
            raise ValueError("wrong target mapper or selective policy")
        source_ranks = verify_ranks(
            root / "mini",
            source["artifact"],
            translation["source_identity"],
            len(source["input_ids"]),
            digest(source["input_ids"]),
            translation["source_identity"]["world"],
        )
        target_ranks = verify_ranks(root / "small", entry["artifact"], target_identity, len(prefix), digest(prefix), 8)
        mapping.read_envelopes(root / "small", entry["artifact"], target_identity, prefix)
        actual = records["mapped_replay"][uid]
        loads = actual["load_receipts"]
        if (
            actual["mapping_receipt"] != entry
            or actual["actual_input_ids"] != job["boundary"]["input_ids"]
            or records["evidence_only"][uid]["actual_input_ids"] != job["replay"]["compressed_input_ids"]
        ):
            raise ValueError("actual generation does not bind exact mapped/control inputs")
        if sorted(r["rank"] for r in loads) != list(range(8)):
            raise ValueError("missing actual target rank loads")
        for receipt in loads:
            if (
                receipt["rank_sha256"] != target_ranks[receipt["rank"]]["sha256"]
                or receipt["prefix_sha256"] != digest(prefix)
                or receipt["prefix_length"] != len(prefix)
                or not receipt["prefill_complete"]
            ):
                raise ValueError("physical target load proof mismatch")
        sources[uid] = dict(
            source_rank_sha256=[r["sha256"] for r in source_ranks],
            target_rank_sha256=[r["sha256"] for r in target_ranks],
            actual_donor_tokens=len(source["input_ids"]),
        )
    save(
        output,
        dict(
            valid=True,
            plan_sha256=PLAN_SHA,
            checkpoint_sha256=CHECKPOINT_SHA,
            physical_artifacts=sources,
            quality=scores,
            score_threshold_applied=False,
            confirmation_released=False,
            new_model_requests=0,
            input_file_sha256={
                str(p.relative_to(root)): sha(p)
                for p in [
                    root / "plan.json",
                    root / "mapping.json",
                    root / "mini/capture.json",
                    *sorted((root / "replay-responses").glob("*/*.json")),
                ]
            },
        ),
    )


def check_saved_gate(config, root):
    gate = json.loads((root / "quality-gate.json").read_text())
    if (
        gate.get("valid") is not True
        or gate.get("plan_sha256") != PLAN_SHA
        or gate.get("checkpoint_sha256") != CHECKPOINT_SHA
        or gate.get("score_threshold_applied") is not False
    ):
        raise ValueError("saved quality gate is foreign or invalid")
    if sha(Path(config["checkpoint"]) / "index.json") != CHECKPOINT_SHA:
        raise ValueError("checkpoint changed since quality audit")
    for relative, expected in gate["input_file_sha256"].items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or sha(Path(config["quality_results"]) / path) != expected:
            raise ValueError("quality evidence changed since audit")


def docker_command(config, profile, devices):
    command = [
        "sudo",
        "-n",
        "docker",
        "run",
        "--ipc=host",
        "--uts=host",
        "--network=host",
        "--gpus",
        '"device=' + devices + '"',
        "-v",
        config["code"] + ":/work:ro",
        "-v",
        config["models"] + ":/models:ro",
        "-v",
        config["checkpoint"] + ":/checkpoint:ro",
        "-v",
        str(profile) + ":/result",
        "-v",
        config["inputs"] + ":/inputs.jsonl:ro",
        "-e",
        "PYTHONPATH=/work",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "TRANSFORMERS_OFFLINE=1",
        "-e",
        "OMP_NUM_THREADS=4",
        "-w",
        "/work",
        "--entrypoint",
        "python3",
    ]
    if config.get("kernel_cache"):
        command[4:4] = ["-v", config["kernel_cache"] + ":/root/.cache/flashinfer"]
    return command


def prerequisites(config):
    state = Path(config["quality_status"])
    terminal = Path(config["fast_outcome"])
    if not state.exists() or json.loads(state.read_text()).get("stage") != "complete_gpu_released":
        return "waiting_for_valid_long4_outputs"
    if not terminal.exists() or json.loads(terminal.read_text()).get("status") not in {
        "complete",
        "error",
        "interrupted_previous_attempt",
    }:
        return "waiting_for_fast32k_terminal"
    if predecessor_running(config.get("wait_sessions", [])):
        return "yielding_to_existing_evaluations"
    return None


def run_profile(config, spec, root):
    length = spec["length"]
    config = dict(config)
    if config.get("mini_tp", 4) not in (1, 4):
        raise ValueError("selective timing requires explicit Mini TP1 or TP4")
    if length > 262144:
        config["inputs"] = config["overnight_inputs"]
    if config.get("separate_profile_stores"):
        config["shared_directory"] = config["shared_directory"] + "/" + str(length)
    directory = root / "profiles" / str(length)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "outcome.json").exists():
        return
    if (directory / "intent.json").exists():
        save(directory / "outcome.json", {"status": "interrupted_previous_attempt", "repeated": False})
        return
    intent = {
        "profile": spec,
        "planned_prompt_ids": [f"realtext-{i}-{length}" for i in range(3)],
        "planned_native_controls": 3,
        "planned_selective_requests": 0 if length - 13 < 1024 else 3,
        "planned_native_fallback_requests": 3 if length - 13 < 1024 else 0,
        "additional_native_head_captures": 0 if length - 13 < 1024 else 3,
        "bounded_donor_forwards": 0 if length - 13 < 1024 else 3,
        "planned_candidate_arm": "native-fallback" if length - 13 < 1024 else "selective-transfer",
        "source_full_original_prompt_forwards": 0,
        "max_donor_tokens": 2048,
        "quality_gate_sha256": sha(root / "quality-gate.json"),
        "automatic_retries": False,
    }
    if config.get("panel_intent"):
        intent.update(config["panel_intent"])
    save(directory / "intent.json", intent)
    created = []
    outcome = {"status": "error", "profile": spec, "started_utc": datetime.now(UTC).isoformat()}
    deadline = time.monotonic() + config.get("profile_timeout_seconds", 7200)
    try:
        for role, devices, tp, port in (
            ("small", "0,1,2,3,4,5,6,7", 8, config.get("small_port", 18731)),
            (
                "mini",
                "0" if config.get("mini_tp", 4) == 1 else "0,1,2,3",
                config.get("mini_tp", 4),
                config.get("mini_port", 18730),
            ),
        ):
            command = docker_command(config, directory, devices)
            command.insert(4, "-d")
            command.extend(
                [
                    config["image"],
                    "-m",
                    config.get("backend_module", "kvt_vllm.inkling_selective_timing"),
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
                    str(2049 if role == "mini" else spec.get("receiver_max_model_len", length + 1)),
                    "--kv-bytes",
                    str(spec[role + "_kv_bytes"]),
                    "--gpu-memory-utilization",
                    str(config[role + "_memory_utilization"]),
                    "--batch-tokens",
                    "1024",
                    "--port",
                    str(port),
                    "--directory",
                    config.get("shared_directory", "/result/store"),
                ]
            )
            cid = sp.check_output(command, text=True).strip()
            created.append((role, cid))
            save(directory / (role + "-launch.json"), {"command": command, "container_id": cid})
            metadata = ready(port, cid, min(deadline, time.monotonic() + 900))
            save(directory / (role + "-ready.json"), metadata)
        command = docker_command(config, directory, "4")
        command.extend(
            [
                config["image"],
                "-m",
                config.get("backend_module", "kvt_vllm.inkling_selective_timing"),
                "measure",
                "--directory",
                config.get("shared_directory", "/result/store"),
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
                str(config.get("mini_port", 18730)),
                "--small-port",
                str(config.get("small_port", 18731)),
                "--device",
                "cuda:0",
            ]
        )
        # Measure process is also detached by Docker, retaining its exact ID for bounded cleanup.
        command.insert(4, "-d")
        cid = sp.check_output(command, text=True).strip()
        created.append(("measurement", cid))
        save(directory / "measurement-launch.json", {"command": command, "container_id": cid})
        while time.monotonic() < deadline:
            state = json.loads(
                sp.check_output(["sudo", "-n", "docker", "inspect", cid, "--format", "{{json .State}}"], text=True)
            )
            if not state["Running"]:
                if state["ExitCode"] != 0:
                    raise RuntimeError(f"measurement exited {state['ExitCode']}")
                outcome.update(
                    status="complete", summary=json.loads((directory / "measurements/summary.json").read_text())
                )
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
        outcome["all_primary_gpus_idle_after_cleanup"] = gpu_idle()
        outcome["finished_utc"] = datetime.now(UTC).isoformat()
        outcome["only_owned_containers_stopped"] = [cid for _, cid in created]
        save(directory / "outcome.json", outcome)


def main():
    def terminate(*_):
        raise SystemExit("owned selective timing supervisor terminated")

    for event in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(event, terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.audit:
        audit(args.audit, args.checkpoint, args.output)
        return
    config = json.loads(args.config.read_text())
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "supervisor.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            reason = prerequisites(config)
            if not reason:
                break
            save(root / "status.json", dict(stage=reason, pid=os.getpid(), model_requests_started=0))
            time.sleep(30)
        if not (root / "quality-gate.json").exists():
            command = [
                "sudo",
                "-n",
                "docker",
                "run",
                "--rm",
                "--cpus",
                "4",
                "--memory",
                "16g",
                "-v",
                config["code"] + ":/work:ro",
                "-v",
                config["quality_results"] + ":/quality:ro",
                "-v",
                config["checkpoint"] + ":/checkpoint:ro",
                "-v",
                str(root) + ":/result",
                "-e",
                "PYTHONPATH=/work",
                "-e",
                "OMP_NUM_THREADS=4",
                "-w",
                "/work",
                "--entrypoint",
                "python3",
                config["image"],
                "-m",
                "scripts.inkling_selective_timing_runner",
                "--audit",
                "/quality",
                "--checkpoint",
                "/checkpoint",
                "--output",
                "/result/quality-gate.json",
            ]
            with (root / "quality-audit.log").open("a") as log:
                result = sp.run(command, stdout=log, stderr=sp.STDOUT)
            if result.returncode:
                save(
                    root / "status.json",
                    dict(stage="quality_audit_failed", exit_code=result.returncode, model_requests_started=0),
                )
                return
        while True:
            with Path(config["gpu_lock"]).open("a") as lease:
                save(root / "status.json", dict(stage="waiting_for_shared_gpu_lease", pid=os.getpid()))
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(10)
                    continue
                if not prerequisites(config) and gpu_idle():
                    check_saved_gate(config, root)
                    save(root / "status.json", dict(stage="running", pid=os.getpid()))
                    run_profile(config, dict(length=32768, mini_kv_bytes=6442450944, small_kv_bytes=6442450944), root)
                    break
            time.sleep(30)
        outcome = json.loads((root / "profiles/32768/outcome.json").read_text())
        save(
            root / "status.json",
            dict(
                stage="terminal",
                outcome_status=outcome["status"],
                pid=os.getpid(),
                gpu_lease_released=True,
                all_primary_gpus_idle=outcome.get("all_primary_gpus_idle_after_cleanup", False),
            ),
        )


if __name__ == "__main__":
    main()
