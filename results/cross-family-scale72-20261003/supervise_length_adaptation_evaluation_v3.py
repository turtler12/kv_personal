"""Run the frozen lower-LR length-adaptation evaluation once on GPUs 0-3."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
from typing import Any


ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
SOURCE = ROOT / "length-adaptation-evaluation-src-v3"
TRAIN_SOURCE = ROOT / "length-adaptation-src-v2"
TRAIN_OUTPUT = ROOT / "length-adaptation-v2"
OUTPUT = ROOT / "length-adaptation-evaluation-v3"
PYTHON = ROOT / "runtime-v2/bin/python"
SOURCE_FILES = {
    "evaluate_length_adaptation_v3.py",
    "supervise_length_adaptation_evaluation_v3.py",
}
TRAIN_SOURCE_FILES = {
    "train_length_adaptation_v2.py",
    "supervise_length_adaptation_v2.py",
    "policy.json",
    "independent-development-validation-v13.json",
    "audit_length_adaptation_preparation_v2.py",
}
FAILED_V2_SOURCE_MANIFEST_SHA256 = (
    "477c9e86305af19f618b41a1121e7f14649602acc1da282ab3d0f478eade5173"
)
FAILED_V2_LAUNCH_SHA256 = "5e9d688e1209aee86e86274113fe6afa60bee2fc5b8343085f7be0209b9111b5"
FAILED_V2_LOG_SHA256 = "2146ea87c22fd28ed9fc21e69ec746472aa0ce36aa5f6b944777d1c61664d232"
FAILED_V2_PID = 2536292


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def update_receipt(path: Path, value: dict[str, Any]) -> None:
    if read(path).get("pid") != os.getpid():
        raise RuntimeError("evaluation receipt is owned by another supervisor")
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def require_unset_numerical_overrides() -> None:
    forbidden = ("CUBLAS_WORKSPACE_CONFIG", "CUDA_LAUNCH_BLOCKING", "NVIDIA_TF32_OVERRIDE")
    present = [name for name in forbidden if name in os.environ]
    if present:
        raise RuntimeError("unexpected numerical environment overrides: " + ", ".join(present))


def _verify_manifest(directory: Path, expected_version: str, expected_files: set[str]) -> str:
    manifest_path = directory / "deployment-manifest.json"
    manifest = read(manifest_path)
    files = manifest.get("files")
    if manifest.get("version") != expected_version or not isinstance(files, dict):
        raise RuntimeError(f"invalid immutable manifest: {expected_version}")
    if set(files) != expected_files:
        raise RuntimeError(f"unexpected immutable file set: {expected_version}")
    for name, expected in files.items():
        path = directory / name
        if path.parent != directory or not path.is_file() or sha(path) != expected:
            raise RuntimeError(f"immutable source differs: {expected_version}/{name}")
    return sha(manifest_path)


def verify_sources() -> dict[str, str]:
    evaluation_manifest = _verify_manifest(
        SOURCE, SOURCE.name, SOURCE_FILES
    )
    training_manifest = _verify_manifest(
        TRAIN_SOURCE, TRAIN_SOURCE.name, TRAIN_SOURCE_FILES
    )
    production_manifest_path = ROOT / "src-v10/deployment-manifest.json"
    production_manifest = read(production_manifest_path)
    files = production_manifest.get("files")
    if production_manifest.get("version") != "src-v10" or not isinstance(files, dict):
        raise RuntimeError("invalid immutable production manifest")
    for name, expected in files.items():
        path = ROOT / "src-v10" / name
        if not path.is_file() or sha(path) != expected:
            raise RuntimeError("immutable production source differs: " + name)
    return {
        "evaluation_source_manifest_sha256": evaluation_manifest,
        "training_source_manifest_sha256": training_manifest,
        "production_source_manifest_sha256": sha(production_manifest_path),
        "evaluator_sha256": sha(SOURCE / "evaluate_length_adaptation_v3.py"),
    }


def verify_failed_v2_admission() -> dict[str, Any]:
    source_manifest = ROOT / "length-adaptation-evaluation-src-v2/deployment-manifest.json"
    launch_path = ROOT / "length-adaptation-evaluation-v2-development-launch.json"
    log_path = ROOT / "length-adaptation-evaluation-v2-development-supervisor.log"
    if (
        sha(source_manifest) != FAILED_V2_SOURCE_MANIFEST_SHA256
        or sha(launch_path) != FAILED_V2_LAUNCH_SHA256
        or sha(log_path) != FAILED_V2_LOG_SHA256
    ):
        raise RuntimeError("failed v2 admission evidence differs")
    launch = read(launch_path)
    if (
        launch.get("pid") != FAILED_V2_PID
        or launch.get("evaluation_source_manifest_sha256")
        != FAILED_V2_SOURCE_MANIFEST_SHA256
        or launch.get("train_done_sha256") != sha(TRAIN_OUTPUT / "train/DONE.json")
        or launch.get("command") != [
            str(PYTHON), "-u",
            str(ROOT / "length-adaptation-evaluation-src-v2"
                / "supervise_length_adaptation_evaluation_v2.py"),
            "--phase", "development",
        ]
        or "independent preparation predecessor binding differs" not in log_path.read_text()
    ):
        raise RuntimeError("failed v2 admission receipt differs")
    absent = (
        ROOT / "length-adaptation-evaluation-v2",
        ROOT / "length-adaptation-evaluation-v2-development-supervisor.json",
        ROOT / "length-adaptation-evaluation-v2-development.log",
        ROOT / "length-adaptation-evaluation-v2-development-exit.json",
        ROOT / "length-adaptation-evaluation-v2-final.log",
        ROOT / "length-adaptation-evaluation-v2-final-supervisor.json",
        Path(f"/proc/{FAILED_V2_PID}"),
    )
    if any(path.exists() for path in absent):
        raise RuntimeError("failed v2 attempt unexpectedly has GPU/output evidence")
    return {
        "source_manifest_sha256": FAILED_V2_SOURCE_MANIFEST_SHA256,
        "launch_sha256": FAILED_V2_LAUNCH_SHA256,
        "supervisor_log_sha256": FAILED_V2_LOG_SHA256,
        "failed_before_gpu_admission": True,
        "output_and_gpu_worker_artifacts_absent": True,
    }


def evaluator_module() -> Any:
    path = SOURCE / "evaluate_length_adaptation_v3.py"
    spec = importlib.util.spec_from_file_location("length_adaptation_evaluator_frozen", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import frozen evaluator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if Path(module.__file__ or "").resolve() != path.resolve():
        raise RuntimeError("imported evaluator path differs")
    return module


def verify_predecessor_preparation_bindings(
    audit: dict[str, Any], policy: dict[str, Any]
) -> None:
    predecessor_rejection = {
        name: policy[name] for name in (
            "parent_length_adaptation_audit_sha256",
            "parent_length_adaptation_selection_sha256",
            "parent_length_adaptation_rows_sha256",
            "parent_length_adaptation_train_done_sha256",
            "parent_length_adaptation_prepare_done_sha256",
        )
    }
    if (
        audit.get("predecessor_rejection_sha256") != predecessor_rejection
        or audit.get("predecessor_schedule_sha256")
        != policy["parent_length_adaptation_schedule_sha256"]
    ):
        raise RuntimeError("independent preparation predecessor binding differs")


def verify_completed_training(evaluator: Any) -> dict[str, Any]:
    prepare_receipt_path = ROOT / "prepare-length-adaptation-v2-supervisor.json"
    train_receipt_path = ROOT / "length-adaptation-v2-supervisor.json"
    prepare_receipt, train_receipt = read(prepare_receipt_path), read(train_receipt_path)
    source_manifest = sha(TRAIN_SOURCE / "deployment-manifest.json")
    policy_sha = sha(TRAIN_SOURCE / "policy.json")
    if (
        prepare_receipt.get("status") != "complete"
        or prepare_receipt.get("phase") != "prepare"
        or len(prepare_receipt.get("completed", [])) != 1
        or prepare_receipt["completed"][0].get("stage") != "prepare"
        or prepare_receipt["completed"][0].get("exit_code") != 0
        or prepare_receipt["completed"][0].get("done_sha256")
        != sha(TRAIN_OUTPUT / "prepare/DONE.json")
        or train_receipt.get("status") != "training_complete_evaluation_pending"
        or train_receipt.get("phase") != "gpu"
        or [item.get("stage") for item in train_receipt.get("completed", [])]
        != ["smoke", "train"]
        or any(item.get("exit_code") != 0 for item in train_receipt["completed"])
        or prepare_receipt.get("source_manifest_sha256") != source_manifest
        or train_receipt.get("source_manifest_sha256") != source_manifest
        or prepare_receipt.get("policy_sha256") != policy_sha
        or train_receipt.get("policy_sha256") != policy_sha
        or train_receipt.get("development_or_final_evaluated") is not False
    ):
        raise RuntimeError("completed training supervisor lineage differs")
    for stage, completed in zip(("smoke", "train"), train_receipt["completed"], strict=True):
        done = TRAIN_OUTPUT / stage / "DONE.json"
        exit_path = ROOT / f"length-adaptation-v2-{stage}-exit.json"
        if (
            completed.get("done_sha256") != sha(done)
            or not exit_path.is_file()
            or read(exit_path) != completed
        ):
            raise RuntimeError(f"completed training receipt differs: {stage}")
    prepare_exit = ROOT / "length-adaptation-v2-prepare-exit.json"
    if not prepare_exit.is_file() or read(prepare_exit) != prepare_receipt["completed"][0]:
        raise RuntimeError("completed preparation receipt differs")
    audit_path = TRAIN_OUTPUT / "prepare/independent-audit.json"
    audit = read(audit_path)
    policy = read(TRAIN_SOURCE / "policy.json")
    required_audit = {
        "schema_version": "scale72-length-adaptation-lower-lr-preparation-audit/v1",
        "validation_passed": True,
        "cpu_only": True,
        "candidate": TRAIN_OUTPUT.name,
        "source_version": TRAIN_SOURCE.name,
        "script_sha256": sha(TRAIN_SOURCE / "audit_length_adaptation_preparation_v2.py"),
        "trainer_sha256": sha(TRAIN_SOURCE / "train_length_adaptation_v2.py"),
        "policy_sha256": policy_sha,
        "config_sha256": sha(TRAIN_OUTPUT / "config.json"),
        "prepare_done_sha256": sha(TRAIN_OUTPUT / "prepare/DONE.json"),
        "schedule_sha256": sha(TRAIN_OUTPUT / "prepare/schedule.json"),
        "predecessor_schedule_sha256": sha(
            ROOT / "length-adaptation-v1/prepare/schedule.json"),
    }
    if any(audit.get(name) != value for name, value in required_audit.items()):
        raise RuntimeError("independent preparation audit differs")
    verify_predecessor_preparation_bindings(audit, policy)
    config, checkpoints, provenance = evaluator.verify_training(ROOT)
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU training verification initialized CUDA")
    expected_checkpoints = [
        TRAIN_OUTPUT / "train/checkpoints" / f"step-{step:05d}.pt"
        for step in (0, 32, 64, 96, 128)
    ]
    if checkpoints != expected_checkpoints:
        raise RuntimeError("verified training checkpoint set differs")
    return {
        "config_sha256": sha(TRAIN_OUTPUT / "config.json"),
        "prepare_done_sha256": sha(TRAIN_OUTPUT / "prepare/DONE.json"),
        "preparation_audit_sha256": sha(audit_path),
        "smoke_done_sha256": sha(TRAIN_OUTPUT / "smoke/DONE.json"),
        "train_done_sha256": sha(TRAIN_OUTPUT / "train/DONE.json"),
        "prepare_supervisor_sha256": sha(prepare_receipt_path),
        "training_supervisor_sha256": sha(train_receipt_path),
        "checkpoint_sha256": {path.name: sha(path) for path in checkpoints},
        "evaluator_training_provenance": provenance,
        "candidate": config["candidate"],
    }


def gpu_admission() -> dict[str, Any]:
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    devices = [[part.strip() for part in line.split(",")] for line in query.splitlines() if line]
    chosen = {uuid for index, uuid, _ in devices if int(index) in range(4)}
    if len(chosen) != 4 or any(
        int(free) < 74000 for index, _, free in devices if int(index) in range(4)
    ):
        raise RuntimeError("selected GPUs 0-3 lack frozen evaluation capacity")
    processes = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    for line in processes.splitlines():
        if line.split(",")[0].strip() in chosen:
            raise RuntimeError("selected evaluation GPU already has a compute process")
    return {"time": time.time(), "gpus": devices, "compute_processes": processes}


def stage_paths(stage: str) -> tuple[Path, Path]:
    return (
        ROOT / f"length-adaptation-evaluation-v3-{stage}.log",
        ROOT / f"length-adaptation-evaluation-v3-{stage}-exit.json",
    )


def supervisor_path(phase: str) -> Path:
    return ROOT / f"length-adaptation-evaluation-v3-{phase}-supervisor.json"


def failure_path(phase: str) -> Path:
    return ROOT / f"length-adaptation-evaluation-v3-{phase}-FAILED.json"


def require_fresh_phase(phase: str) -> None:
    paths = [supervisor_path(phase), failure_path(phase), *stage_paths(phase)]
    if phase == "development":
        paths.append(OUTPUT)
    else:
        paths.append(OUTPUT / "final")
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError("evaluation phase already has artifacts: " + ", ".join(existing))


def run_stage(
    stage: str, receipt: dict[str, Any], receipt_path: Path, lock: Any
) -> int:
    require_unset_numerical_overrides()
    log_path, exit_path = stage_paths(stage)
    if log_path.exists() or exit_path.exists() or (OUTPUT / stage).exists():
        raise FileExistsError("evaluation stage already started: " + stage)
    command = [
        str(PYTHON), "-u", str(SOURCE / "evaluate_length_adaptation_v3.py"),
        "--root", str(ROOT), "--output", str(OUTPUT), "--stage", stage,
    ]
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        "PYTHONPATH": str(ROOT / "src-v10/research"),
        "TOKENIZERS_PARALLELISM": "false",
        "USE_TF": "0",
        "USE_FLAX": "0",
        "OMP_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    receipt.update(status="running", stage=stage, command=command)
    update_receipt(receipt_path, receipt)
    started = time.time()
    with log_path.open("x") as log:
        child = subprocess.Popen(
            command, cwd=SOURCE, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),),
        )
        receipt["worker_pid"] = child.pid
        update_receipt(receipt_path, receipt)
        code = child.wait()
    completed = {
        "stage": stage, "worker_pid": child.pid, "exit_code": code,
        "started": started, "finished": time.time(),
    }
    done = OUTPUT / stage / "DONE.json"
    if done.is_file():
        completed["done_sha256"] = sha(done)
    write_new(exit_path, completed)
    receipt["completed"].append(completed)
    update_receipt(receipt_path, receipt)
    return code


def verify_rejected_development(evaluator: Any, checkpoints: dict[str, str]) -> dict[str, Any]:
    stage = OUTPUT / "development"
    done_path, verdict_path = stage / "DONE.json", stage / "REJECTED.json"
    selection_path = stage / "selection.json"
    cases_path, rows_path = stage / "paired-cases.json", stage / "paired-rows.jsonl"
    summary_path = stage / "paired-summary.json"
    done, verdict, selection = read(done_path), read(verdict_path), read(selection_path)
    rows, summary = jsonl(rows_path), read(summary_path)
    scale72, _, _ = evaluator.production(ROOT)
    recomputed = scale72._development_acceptance(summary, rows)
    candidates = selection.get("candidates")
    if (
        (stage / "ACCEPTED.json").exists()
        or done.get("exit_code") != 2
        or done.get("accepted") is not False
        or done.get("raw_rows") != 3840
        or done.get("verdict") != "REJECTED.json"
        or done.get("verdict_sha256") != sha(verdict_path)
        or done.get("selection_sha256") != sha(selection_path)
        or done.get("paired_cases_sha256") != sha(cases_path)
        or done.get("paired_rows_sha256") != sha(rows_path)
        or done.get("paired_summary_sha256") != sha(summary_path)
        or verdict.get("accepted") is not False
        or verdict.get("final_has_not_run") is not True
        or verdict.get("acceptance_gates") != recomputed
        or not recomputed
        or all(recomputed.values())
        or verdict.get("failed_gates")
        != sorted(name for name, passed in recomputed.items() if not passed)
        or len(rows) != 3840
        or not isinstance(candidates, list)
        or [item.get("step") for item in candidates] != [0, 32, 64, 96, 128]
    ):
        raise RuntimeError("development rejection evidence differs")
    checkpoint = Path(selection.get("checkpoint", ""))
    if (
        checkpoint.name not in checkpoints
        or checkpoints[checkpoint.name] != selection.get("checkpoint_sha256")
        or not checkpoint.is_file()
        or sha(checkpoint) != selection.get("checkpoint_sha256")
    ):
        raise RuntimeError("rejected development selection differs")
    selection_products = verify_selection_products(evaluator, selection, checkpoints)
    return {
        "done_sha256": sha(done_path), "verdict_sha256": sha(verdict_path),
        "selection_sha256": sha(selection_path), "paired_rows_sha256": sha(rows_path),
        "failed_gates": verdict["failed_gates"],
        "selection_products_sha256": selection_products,
    }


def verify_accepted_development(evaluator: Any, checkpoints: dict[str, str]) -> dict[str, Any]:
    """Validate an accepted development product without requiring its later audit."""
    stage = OUTPUT / "development"
    done_path, verdict_path = stage / "DONE.json", stage / "ACCEPTED.json"
    selection_path = stage / "selection.json"
    cases_path, rows_path = stage / "paired-cases.json", stage / "paired-rows.jsonl"
    summary_path, provenance_path = stage / "paired-summary.json", OUTPUT / "provenance.json"
    done, verdict, selection = read(done_path), read(verdict_path), read(selection_path)
    rows, summary, provenance = jsonl(rows_path), read(summary_path), read(provenance_path)
    scale72, _, _ = evaluator.production(ROOT)
    recomputed = scale72._development_acceptance(summary, rows)
    parent_cases = ROOT / "campaign-v13/development/paired-cases.json"
    checkpoint = Path(selection.get("checkpoint", ""))
    if (
        (stage / "REJECTED.json").exists()
        or done.get("exit_code") != 0
        or done.get("accepted") is not True
        or done.get("raw_rows") != 3840
        or done.get("acceptance_gates_nonempty") is not True
        or done.get("verdict") != "ACCEPTED.json"
        or done.get("verdict_sha256") != sha(verdict_path)
        or done.get("selection_sha256") != sha(selection_path)
        or done.get("paired_cases_sha256") != sha(cases_path)
        or done.get("paired_rows_sha256") != sha(rows_path)
        or done.get("paired_summary_sha256") != sha(summary_path)
        or verdict.get("accepted") is not True
        or verdict.get("final_has_not_run") is not True
        or verdict.get("acceptance_gates") != recomputed
        or not recomputed
        or not all(value is True for value in recomputed.values())
        or verdict.get("failed_gates") != []
        or len(rows) != 3840
        or cases_path.read_bytes() != parent_cases.read_bytes()
        or provenance.get("selected_checkpoint_sha256") != selection.get("checkpoint_sha256")
        or provenance.get("parent_paired_cases_sha256") != sha(parent_cases)
        or provenance.get("development_or_final_data_used_for_training") is not False
        or checkpoint.name not in checkpoints
        or checkpoints[checkpoint.name] != selection.get("checkpoint_sha256")
        or not checkpoint.is_file()
        or sha(checkpoint) != selection.get("checkpoint_sha256")
    ):
        raise RuntimeError("accepted development evidence differs")
    return {
        "done_sha256": sha(done_path), "verdict_sha256": sha(verdict_path),
        "selection_sha256": sha(selection_path), "paired_cases_sha256": sha(cases_path),
        "paired_rows_sha256": sha(rows_path), "paired_summary_sha256": sha(summary_path),
        "provenance_sha256": sha(provenance_path),
        "checkpoint_sha256": selection["checkpoint_sha256"],
        "acceptance_gates": recomputed,
        "selection_products_sha256": verify_selection_products(
            evaluator, selection, checkpoints
        ),
    }


def verify_selection_products(
    evaluator: Any, selection: dict[str, Any], checkpoints: dict[str, str]
) -> dict[str, dict[str, str]]:
    stage = OUTPUT / "development"
    scale72, scale, _ = evaluator.production(ROOT)
    del scale72
    candidates = selection.get("candidates")
    if not isinstance(candidates, list) or [item.get("step") for item in candidates] != [
        0, 32, 64, 96, 128
    ]:
        raise RuntimeError("development selection candidates differ")
    products: dict[str, dict[str, str]] = {}
    for record in candidates:
        step = int(record["step"])
        checkpoint = Path(record.get("checkpoint", ""))
        rows = stage / f"selection-step-{step:05d}.jsonl"
        summary_path = stage / f"selection-step-{step:05d}.summary.json"
        summary = read(summary_path)
        if (
            checkpoint.name not in checkpoints
            or checkpoints[checkpoint.name] != record.get("checkpoint_sha256")
            or not checkpoint.is_file()
            or sha(checkpoint) != record.get("checkpoint_sha256")
            or len(jsonl(rows)) != 512
            or record.get("accuracy") != scale.metric(summary, "accuracy")
            or record.get("mean_gold_first_token_nll")
            != scale.metric(summary, "mean_gold_first_token_nll")
            or record.get("validation_errors") != summary.get("validation_errors", [])
        ):
            raise RuntimeError(f"development selection product differs: step {step}")
        products[str(step)] = {"rows": sha(rows), "summary": sha(summary_path)}
    return products


def verify_independent_development_audit(
    evaluator: Any, training: dict[str, Any]
) -> dict[str, Any]:
    """Require an external raw-product audit before final-data access.

    The independent validator owns this artifact.  The supervisor checks only
    its immutable identity and bindings, then re-runs the evaluator's own final
    admission checks.
    """
    path = OUTPUT / "independent-development-validation.json"
    audit = read(path)
    stage = OUTPUT / "development"
    accepted_path = stage / "ACCEPTED.json"
    accepted = read(accepted_path)
    expected = {
        "selection_sha256": sha(stage / "selection.json"),
        "paired_cases_sha256": sha(stage / "paired-cases.json"),
        "paired_rows_sha256": sha(stage / "paired-rows.jsonl"),
        "paired_summary_sha256": sha(stage / "paired-summary.json"),
        "selected_checkpoint_sha256": read(stage / "selection.json")["checkpoint_sha256"],
        "verdict_sha256": sha(accepted_path),
        "provenance_sha256": sha(OUTPUT / "provenance.json"),
        "candidate_train_done_sha256": training["train_done_sha256"],
    }
    if (
        audit.get("schema_version")
        != "independent-scale72-length-adaptation-development-validation/v1"
        or audit.get("campaign") != OUTPUT.name
        or audit.get("protocol_valid") is not True
        or audit.get("scientific_acceptance_passed") is not True
        or audit.get("acceptance_gates") != accepted.get("acceptance_gates")
        or not isinstance(audit.get("acceptance_gates"), dict)
        or not audit["acceptance_gates"]
        or not all(value is True for value in audit["acceptance_gates"].values())
        or any(audit.get(name) != digest for name, digest in expected.items())
    ):
        raise RuntimeError("independent accepted-development audit differs")
    evaluator.verify_final_admission(ROOT, OUTPUT)
    return {
        "path": str(path), "sha256": sha(path),
        "artifact_sha256": expected,
        "checkpoint_sha256": audit["selected_checkpoint_sha256"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("development", "final"), required=True)
    args = parser.parse_args(argv)
    require_unset_numerical_overrides()
    lock = (ROOT / "h100-campaign.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    require_fresh_phase(args.phase)
    source_bindings = verify_sources()
    failed_v2_admission = verify_failed_v2_admission()
    receipt_path = supervisor_path(args.phase)
    receipt: dict[str, Any] = {
        "pid": os.getpid(), "started": time.time(), "status": "validating_training",
        "campaign": OUTPUT.name, "source_version": SOURCE.name,
        "training_campaign": TRAIN_OUTPUT.name, "phase": args.phase, "completed": [],
        "lock_inode": os.fstat(lock.fileno()).st_ino, **source_bindings,
        "failed_v2_admission": failed_v2_admission,
    }
    evaluator = evaluator_module()
    training = verify_completed_training(evaluator)
    receipt["verified_training"] = training
    if args.phase == "final":
        development_receipt = read(supervisor_path("development"))
        if (
            development_receipt.get("status")
            != "development_complete_independent_audit_pending"
            or development_receipt.get("phase") != "development"
            or len(development_receipt.get("completed", [])) != 1
            or development_receipt["completed"][0].get("stage") != "development"
            or development_receipt["completed"][0].get("exit_code") != 0
            or development_receipt["completed"][0]
            != read(stage_paths("development")[1])
            or development_receipt["completed"][0].get("done_sha256")
            != sha(OUTPUT / "development/DONE.json")
            or development_receipt.get("evaluation_source_manifest_sha256")
            != source_bindings["evaluation_source_manifest_sha256"]
            or development_receipt.get("verified_training") != training
        ):
            raise RuntimeError("completed development supervisor lineage differs")
        receipt["development_supervisor_sha256"] = sha(supervisor_path("development"))
        receipt["independent_development_audit"] = verify_independent_development_audit(
            evaluator, training
        )
    # A busy/undersized GPU set is a preflight refusal, not a started attempt.
    receipt["admission"] = gpu_admission()
    write_new(receipt_path, receipt)
    try:
        code = run_stage(args.phase, receipt, receipt_path, lock)
        source_after = verify_sources()
        if source_after != source_bindings:
            raise RuntimeError("evaluation source bindings changed during execution")
        if args.phase == "development":
            if code == 2:
                receipt["development_rejection"] = verify_rejected_development(
                    evaluator, training["checkpoint_sha256"]
                )
                receipt.update(status="development_rejected", finished=time.time())
                update_receipt(receipt_path, receipt)
                return 0
            if code != 0:
                raise RuntimeError(
                    f"development runtime failed with exit {code}; preserve all evidence"
                )
            receipt["development_acceptance"] = verify_accepted_development(
                evaluator, training["checkpoint_sha256"]
            )
            receipt.update(
                status="development_complete_independent_audit_pending", finished=time.time()
            )
            update_receipt(receipt_path, receipt)
            return 0
        if code != 0:
            raise RuntimeError(f"final runtime failed with exit {code}; preserve all evidence")
        _, selection = evaluator.verify_final_admission(ROOT, OUTPUT)
        final_done = read(OUTPUT / "final/DONE.json")
        if (
            final_done.get("evaluation_completed") is not True
            or final_done.get("checkpoint_sha256") != selection["checkpoint_sha256"]
            or final_done.get("selection") != selection
            or final_done.get("development_acceptance_sha256")
            != sha(OUTPUT / "development/ACCEPTED.json")
        ):
            raise RuntimeError("completed final evidence differs")
        receipt["final_done_sha256"] = sha(OUTPUT / "final/DONE.json")
        receipt.update(status="complete", finished=time.time())
        update_receipt(receipt_path, receipt)
        return 0
    except BaseException as exc:
        receipt.update(status="failed", finished=time.time(), error=repr(exc))
        update_receipt(receipt_path, receipt)
        write_new(failure_path(args.phase), {
            "error": repr(exc), "traceback": traceback.format_exc(),
        })
        raise


if __name__ == "__main__":
    raise SystemExit(main())
