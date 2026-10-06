"""Exclusive CPU-prepare and GPU-training supervisor for neighbor-margin v1."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
from typing import Any


ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
SOURCE = ROOT / "neighbor-margin-src-v1"
OUTPUT = ROOT / "neighbor-margin-v1"
PYTHON = ROOT / "runtime-v2/bin/python"
MANIFEST_FILES = {
    "train_neighbor_margin_v1.py",
    "neighbor_margin_objective_v1.py",
    "supervise_neighbor_margin_v1.py",
    "audit_neighbor_margin_preparation_v1.py",
    "policy.json",
    "independent-development-validation-lower-lr-v2.json",
    "dev-next-iteration-analysis-v9.md",
    "neighbor-margin-development-rationale-v1.json",
}


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_new(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def update_receipt(path: Path, value: dict[str, Any]) -> None:
    if read(path)["pid"] != os.getpid():
        raise RuntimeError("receipt is owned by another supervisor")
    temporary = path.with_suffix(".partial")
    with temporary.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def lower_lr_paths(root: Path) -> dict[str, Path]:
    evaluation = root / "length-adaptation-evaluation-v3"
    training = root / "length-adaptation-v2"
    return {
        "lower_lr_audit_sha256": evaluation / "independent-development-validation.json",
        "lower_lr_selection_sha256": evaluation / "development/selection.json",
        "lower_lr_rows_sha256": evaluation / "development/paired-rows.jsonl",
        "lower_lr_train_done_sha256": training / "train/DONE.json",
        "lower_lr_prepare_done_sha256": training / "prepare/DONE.json",
        "lower_lr_schedule_sha256": training / "prepare/schedule.json",
    }


def verify_rejected_predecessor(policy: dict[str, Any]) -> dict[str, str]:
    paths = lower_lr_paths(ROOT)
    hashes = {field: sha(path) for field, path in paths.items()}
    if any(policy.get(field) != digest for field, digest in hashes.items()):
        raise RuntimeError("lower-LR rejection evidence binding differs")
    audit = read(paths["lower_lr_audit_sha256"])
    selection = read(paths["lower_lr_selection_sha256"])
    supervisor = read(ROOT / "length-adaptation-evaluation-v3-development-supervisor.json")
    exit_receipt = read(ROOT / "length-adaptation-evaluation-v3-development-exit.json")
    if (
        audit.get("protocol_valid") is not True
        or audit.get("scientific_acceptance_passed") is not False
        or audit.get("verdict") != "REJECTED.json"
        or audit.get("raw_rows") != 3840
        or audit.get("selected_adaptation_step") != 64
        or audit.get("paired_rows_sha256") != hashes["lower_lr_rows_sha256"]
        or audit.get("selection_sha256") != hashes["lower_lr_selection_sha256"]
        or audit.get("candidate_train_done_sha256")
        != hashes["lower_lr_train_done_sha256"]
        or selection.get("step") != 64
        or selection.get("checkpoint_sha256") != audit.get("selected_checkpoint_sha256")
        or read(paths["lower_lr_train_done_sha256"]).get("updates") != 128
        or read(paths["lower_lr_prepare_done_sha256"]).get("schedule_sha256")
        != hashes["lower_lr_schedule_sha256"]
        or supervisor.get("status") != "development_rejected"
        or exit_receipt.get("exit_code") != 2
        or (ROOT / "length-adaptation-evaluation-v3/final").exists()
    ):
        raise RuntimeError("lower-LR predecessor is not a validated rejection")
    copied = SOURCE / "independent-development-validation-lower-lr-v2.json"
    if sha(copied) != hashes["lower_lr_audit_sha256"]:
        raise RuntimeError("copied lower-LR audit binding differs")
    return hashes


def verify_production_lineage(production_manifest: Path) -> str:
    production_hash = sha(production_manifest)
    lower_lr_training = read(ROOT / "length-adaptation-v2-supervisor.json")
    if (
        lower_lr_training.get("status") != "training_complete_evaluation_pending"
        or lower_lr_training.get("production_source_version") != "src-v10"
        or lower_lr_training.get("production_manifest_sha256") != production_hash
    ):
        raise RuntimeError("production manifest differs from completed lower-LR training")
    return production_hash


def verify_source() -> tuple[str, str, dict[str, str]]:
    manifest_path = SOURCE / "deployment-manifest.json"
    manifest = read(manifest_path)
    if manifest.get("version") != SOURCE.name or set(manifest.get("files", {})) != MANIFEST_FILES:
        raise RuntimeError("neighbor-margin deployment manifest differs")
    for name, expected in manifest["files"].items():
        path = SOURCE / name
        if path.parent != SOURCE or sha(path) != expected:
            raise RuntimeError("candidate source binding differs: " + name)
    policy = read(SOURCE / "policy.json")
    if (
        policy.get("schema_version") != "scale72-neighbor-margin-policy/v1"
        or policy.get("candidate") != OUTPUT.name
        or policy.get("source_version") != SOURCE.name
        or policy.get("candidate_script_sha256")
        != sha(SOURCE / "train_neighbor_margin_v1.py")
        or policy.get("objective_script_sha256")
        != sha(SOURCE / "neighbor_margin_objective_v1.py")
        or policy.get("plan_sha256") != sha(SOURCE / "dev-next-iteration-analysis-v9.md")
        or policy.get("rationale_sha256")
        != sha(SOURCE / "neighbor-margin-development-rationale-v1.json")
    ):
        raise RuntimeError("neighbor-margin policy source binding differs")
    predecessor = verify_rejected_predecessor(policy)
    production_manifest = ROOT / "src-v10/deployment-manifest.json"
    for name, expected in read(production_manifest)["files"].items():
        if sha(ROOT / "src-v10" / name) != expected:
            raise RuntimeError("immutable production source differs: " + name)
    production_hash = verify_production_lineage(production_manifest)
    return sha(manifest_path), production_hash, predecessor


def stage_paths(stage: str) -> tuple[Path, Path]:
    return (
        ROOT / f"neighbor-margin-v1-{stage}.log",
        ROOT / f"neighbor-margin-v1-{stage}-exit.json",
    )


def require_fresh_stage(stage: str) -> None:
    if any(path.exists() for path in (*stage_paths(stage), OUTPUT / stage)):
        raise FileExistsError("stage already started: " + stage)


def gpu_admission() -> dict[str, Any]:
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    devices = [line.split(", ") for line in query.strip().splitlines()]
    chosen = {item[1] for item in devices if int(item[0]) in range(4)}
    if len(chosen) != 4 or any(
        int(item[2]) < 74000 for item in devices if item[1] in chosen
    ):
        raise RuntimeError("selected four GPUs lack the frozen admission capacity")
    processes = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,process_name",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    for line in processes.strip().splitlines():
        fields = line.split(", ")
        if len(fields) >= 2 and fields[1] in chosen:
            raise RuntimeError("selected GPU already has a compute process")
    return {"time": time.time(), "gpus": devices, "compute_processes": processes}


def require_unset_numerical_overrides() -> None:
    forbidden = ("CUBLAS_WORKSPACE_CONFIG", "CUDA_LAUNCH_BLOCKING", "NVIDIA_TF32_OVERRIDE")
    present = [name for name in forbidden if name in os.environ]
    if present:
        raise RuntimeError("unexpected numerical environment overrides: " + ", ".join(present))


def run_stage(
    stage: str,
    receipt: dict[str, Any],
    receipt_path: Path,
    lock: Any,
) -> dict[str, Any]:
    require_unset_numerical_overrides()
    require_fresh_stage(stage)
    log_path, exit_path = stage_paths(stage)
    command = [
        str(PYTHON),
        "-u",
        str(SOURCE / "train_neighbor_margin_v1.py"),
        "--root",
        str(ROOT),
        "--output",
        str(OUTPUT),
        "--policy",
        str(SOURCE / "policy.json"),
        "--stage",
        stage,
    ]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="" if stage == "prepare" else "0,1,2,3",
        TOKENIZERS_PARALLELISM="false",
        USE_TF="0",
        USE_FLAX="0",
        OMP_NUM_THREADS="8",
        MKL_NUM_THREADS="8",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="0",
    )
    receipt.update(stage=stage, command=command, status="running")
    update_receipt(receipt_path, receipt)
    started = time.time()
    with log_path.open("x") as log:
        child = subprocess.Popen(
            command,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=(lock.fileno(),),
        )
        receipt["worker_pid"] = child.pid
        update_receipt(receipt_path, receipt)
        code = child.wait()
    result: dict[str, Any] = {
        "stage": stage,
        "worker_pid": child.pid,
        "exit_code": code,
        "started": started,
        "finished": time.time(),
    }
    done = OUTPUT / stage / "DONE.json"
    if code == 0 and done.is_file():
        result["done_sha256"] = sha(done)
    write_new(exit_path, result)
    receipt["completed"].append(result)
    update_receipt(receipt_path, receipt)
    if code:
        raise RuntimeError(f"{stage} failed with exit code {code}; preserve this attempt")
    if not done.is_file():
        raise RuntimeError("successful child lacks DONE: " + stage)
    return result


def verify_independent_preparation(source_hash: str) -> dict[str, Any]:
    prepared = read(ROOT / "prepare-neighbor-margin-v1-supervisor.json")
    if (
        prepared.get("status") != "complete"
        or len(prepared.get("completed", [])) != 1
        or prepared["completed"][0].get("stage") != "prepare"
        or prepared["completed"][0].get("exit_code") != 0
        or prepared["completed"][0].get("done_sha256") != sha(OUTPUT / "prepare/DONE.json")
        or prepared.get("source_manifest_sha256") != source_hash
        or prepared.get("policy_sha256") != sha(SOURCE / "policy.json")
    ):
        raise RuntimeError("CPU preparation receipt differs")
    audit = read(OUTPUT / "prepare/independent-audit.json")
    config = read(OUTPUT / "config.json")
    done = read(OUTPUT / "prepare/DONE.json")
    negatives = OUTPUT / "prepare/neighbor-negatives.json"
    negative_audit = OUTPUT / "prepare/neighbor-negative-audit.json"
    if (
        audit.get("schema_version") != "scale72-neighbor-margin-preparation-audit/v1"
        or audit.get("validation_passed") is not True
        or audit.get("cpu_only") is not True
        or audit.get("candidate") != OUTPUT.name
        or audit.get("source_version") != SOURCE.name
        or audit.get("script_sha256")
        != sha(SOURCE / "audit_neighbor_margin_preparation_v1.py")
        or audit.get("policy_sha256") != sha(SOURCE / "policy.json")
        or audit.get("config_sha256") != sha(OUTPUT / "config.json")
        or audit.get("prepare_done_sha256") != sha(OUTPUT / "prepare/DONE.json")
        or audit.get("schedule_sha256") != sha(OUTPUT / "prepare/schedule.json")
        or audit.get("neighbor_negatives_sha256") != sha(negatives)
        or audit.get("neighbor_negative_audit_sha256") != sha(negative_audit)
        or config.get("neighbor_negatives_sha256") != sha(negatives)
        or config.get("neighbor_negative_audit_sha256") != sha(negative_audit)
        or done.get("neighbor_negatives_sha256") != sha(negatives)
        or done.get("neighbor_negative_audit_sha256") != sha(negative_audit)
        or audit.get("total_contexts") != 256
        or audit.get("contexts_without_eligible_pairs") != 0
        or audit.get("distinct_string_token_collisions") != 0
    ):
        raise RuntimeError("independent neighbor-margin preparation audit differs")
    predecessor = ROOT / "length-adaptation-v2/prepare/schedule.json"
    if (
        audit.get("predecessor_schedule_sha256") != sha(predecessor)
        or sha(OUTPUT / "prepare/schedule.json") != sha(predecessor)
    ):
        raise RuntimeError("lower-LR schedule preservation differs")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prepare", "gpu"), required=True)
    args = parser.parse_args()
    require_unset_numerical_overrides()
    lock = (ROOT / "h100-campaign.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    source_hash, production_hash, predecessor = verify_source()
    name = "prepare-neighbor-margin-v1" if args.phase == "prepare" else "neighbor-margin-v1"
    receipt_path = ROOT / f"{name}-supervisor.json"
    if receipt_path.exists():
        raise FileExistsError("supervisor already launched for this phase")
    if args.phase == "prepare":
        if OUTPUT.exists():
            raise FileExistsError("candidate output already exists")
        require_fresh_stage("prepare")
        admission: dict[str, Any] = {"cpu_only": True}
    else:
        verify_independent_preparation(source_hash)
        require_fresh_stage("smoke")
        require_fresh_stage("train")
        admission = gpu_admission()
    receipt: dict[str, Any] = {
        "pid": os.getpid(),
        "started": time.time(),
        "status": "starting",
        "phase": args.phase,
        "candidate": OUTPUT.name,
        "source_version": SOURCE.name,
        "source_manifest_sha256": source_hash,
        "production_source_version": "src-v10",
        "production_manifest_sha256": production_hash,
        "policy_sha256": sha(SOURCE / "policy.json"),
        "predecessor_rejection_sha256": predecessor,
        "completed": [],
        "admission": admission,
        "lock_inode": os.fstat(lock.fileno()).st_ino,
        "development_or_final_evaluated": False,
    }
    write_new(receipt_path, receipt)
    try:
        stages = ("prepare",) if args.phase == "prepare" else ("smoke", "train")
        for stage in stages:
            run_stage(stage, receipt, receipt_path, lock)
        verify_source()
        receipt["status"] = (
            "complete" if args.phase == "prepare" else "training_complete_evaluation_pending"
        )
        receipt["finished"] = time.time()
        update_receipt(receipt_path, receipt)
    except BaseException as exc:
        receipt.update(status="failed", finished=time.time(), error=repr(exc))
        update_receipt(receipt_path, receipt)
        write_new(
            ROOT / f"{name}-FAILED.json",
            {"error": repr(exc), "traceback": traceback.format_exc()},
        )
        raise


if __name__ == "__main__":
    main()
