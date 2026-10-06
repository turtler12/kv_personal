"""Run unchanged development/final evaluation for the hardest-record-color candidate."""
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
SOURCE = ROOT / "hardest-record-color-evaluation-src-v1"
TRAIN_SOURCE = ROOT / "hardest-record-color-src-v1"
TRAIN_OUTPUT = ROOT / "hardest-record-color-v1"
OUTPUT = ROOT / "hardest-record-color-evaluation-v1"
PYTHON = ROOT / "runtime-v2/bin/python"
SOURCE_FILES = {
    "evaluate_hardest_record_color_v1.py",
    "supervise_hardest_record_color_evaluation_v1.py",
}
TRAIN_SOURCE_FILES = {
    "train_hardest_record_color_v1.py", "hardest_record_color_objective_v1.py",
    "neighbor_margin_objective_v1.py",
    "supervise_hardest_record_color_v1.py", "audit_hardest_record_color_preparation_v1.py",
    "policy.json", "independent-development-validation-lower-lr-v2.json",
    "dev-next-iteration-analysis-v13.md",
}
TRAINING_SOURCE_SHA256 = "06565608728663d20a3c27aa3e07f6a679faa989eeee91b79dfa0d8e5b761184"
PRODUCTION_MANIFEST_SHA256 = "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6"
ACCEPTANCE_GATE_COUNT = 79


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
    if training_manifest != TRAINING_SOURCE_SHA256:
        raise RuntimeError("frozen record-order training manifest differs")
    production_manifest_path = ROOT / "src-v10/deployment-manifest.json"
    if sha(production_manifest_path) != PRODUCTION_MANIFEST_SHA256:
        raise RuntimeError("frozen production manifest differs")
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
        "evaluator_sha256": sha(SOURCE / "evaluate_hardest_record_color_v1.py"),
    }


def evaluator_module() -> Any:
    path = SOURCE / "evaluate_hardest_record_color_v1.py"
    spec = importlib.util.spec_from_file_location("length_adaptation_evaluator_frozen", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import frozen evaluator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if Path(module.__file__ or "").resolve() != path.resolve():
        raise RuntimeError("imported evaluator path differs")
    return module


def verify_training_preparation(source_manifest: str) -> dict[str, Any]:
    """Reuse the immutable training supervisor's full preparation admission guard."""
    path = TRAIN_SOURCE / "supervise_hardest_record_color_v1.py"
    spec = importlib.util.spec_from_file_location("hardest_record_color_training_supervisor_guard", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import training supervisor guard")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.ROOT != ROOT or module.SOURCE != TRAIN_SOURCE or module.OUTPUT != TRAIN_OUTPUT:
        raise RuntimeError("training supervisor guard targets a different campaign")
    actual_manifest, _, _ = module.verify_source()
    if actual_manifest != source_manifest:
        raise RuntimeError("training supervisor source manifest differs")
    return module.verify_independent_preparation(source_manifest)


def verify_completed_training(evaluator: Any) -> dict[str, Any]:
    prepare_receipt_path = ROOT / "prepare-hardest-record-color-v1-supervisor.json"
    audit_receipt_path = ROOT / "audit-hardest-record-color-v1-supervisor.json"
    train_receipt_path = ROOT / "hardest-record-color-v1-supervisor.json"
    prepare_receipt, audit_receipt, train_receipt = (
        read(prepare_receipt_path), read(audit_receipt_path), read(train_receipt_path)
    )
    source_manifest = sha(TRAIN_SOURCE / "deployment-manifest.json")
    policy_sha = sha(TRAIN_SOURCE / "policy.json")
    for receipt in (prepare_receipt, audit_receipt, train_receipt):
        if (
            receipt.get("candidate") != TRAIN_OUTPUT.name
            or receipt.get("source_version") != TRAIN_SOURCE.name
            or receipt.get("source_manifest_sha256") != TRAINING_SOURCE_SHA256
            or receipt.get("production_source_version") != "src-v10"
            or receipt.get("production_manifest_sha256") != PRODUCTION_MANIFEST_SHA256
            or receipt.get("policy_sha256") != policy_sha
            or receipt.get("development_or_final_evaluated") is not False
        ):
            raise RuntimeError("completed training campaign/source identity differs")
    if (
        prepare_receipt.get("status") != "complete"
        or prepare_receipt.get("phase") != "prepare"
        or len(prepare_receipt.get("completed", [])) != 1
        or prepare_receipt["completed"][0].get("stage") != "prepare"
        or prepare_receipt["completed"][0].get("exit_code") != 0
        or prepare_receipt["completed"][0].get("done_sha256")
        != sha(TRAIN_OUTPUT / "prepare/DONE.json")
        or audit_receipt.get("phase") != "audit"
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
        exit_path = ROOT / f"hardest-record-color-v1-{stage}-exit.json"
        if (
            completed.get("done_sha256") != sha(done)
            or not exit_path.is_file()
            or read(exit_path) != completed
        ):
            raise RuntimeError(f"completed training receipt differs: {stage}")
    prepare_exit = ROOT / "hardest-record-color-v1-prepare-exit.json"
    if not prepare_exit.is_file() or read(prepare_exit) != prepare_receipt["completed"][0]:
        raise RuntimeError("completed preparation receipt differs")
    audit_path = TRAIN_OUTPUT / "prepare/independent-audit.json"
    verify_training_preparation(source_manifest)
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
        "independent_preparation_supervisor_sha256": sha(audit_receipt_path),
        "training_supervisor_sha256": sha(train_receipt_path),
        "prepare_exit_sha256": sha(prepare_exit),
        "smoke_exit_sha256": sha(ROOT / "hardest-record-color-v1-smoke-exit.json"),
        "train_exit_sha256": sha(ROOT / "hardest-record-color-v1-train-exit.json"),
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
    selected = [device for device in devices if int(device[0]) in range(4)]
    chosen = {uuid for _, uuid, _ in selected}
    if (
        len(selected) != 4
        or {int(index) for index, _, _ in selected} != set(range(4))
        or len(chosen) != 4
        or any(int(free) < 74000 for _, _, free in selected)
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
        ROOT / f"hardest-record-color-evaluation-v1-{stage}.log",
        ROOT / f"hardest-record-color-evaluation-v1-{stage}-exit.json",
    )


def supervisor_path(phase: str) -> Path:
    return ROOT / f"hardest-record-color-evaluation-v1-{phase}-supervisor.json"


def failure_path(phase: str) -> Path:
    return ROOT / f"hardest-record-color-evaluation-v1-{phase}-FAILED.json"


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
        str(PYTHON), "-u", str(SOURCE / "evaluate_hardest_record_color_v1.py"),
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


def full_acceptance_gates(gates: Any) -> bool:
    return (
        isinstance(gates, dict)
        and len(gates) == ACCEPTANCE_GATE_COUNT
        and all(type(value) is bool for value in gates.values())
    )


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
        or not full_acceptance_gates(verdict.get("acceptance_gates"))
        or verdict.get("acceptance_gates") != recomputed
        or not full_acceptance_gates(recomputed)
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
        or not full_acceptance_gates(verdict.get("acceptance_gates"))
        or verdict.get("acceptance_gates") != recomputed
        or not full_acceptance_gates(recomputed)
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
        or not full_acceptance_gates(accepted.get("acceptance_gates"))
        or audit.get("acceptance_gates") != accepted.get("acceptance_gates")
        or not full_acceptance_gates(audit.get("acceptance_gates"))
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
    receipt_path = supervisor_path(args.phase)
    receipt: dict[str, Any] = {
        "pid": os.getpid(), "started": time.time(), "status": "validating_training",
        "campaign": OUTPUT.name, "source_version": SOURCE.name,
        "training_campaign": TRAIN_OUTPUT.name, "phase": args.phase, "completed": [],
        "lock_inode": os.fstat(lock.fileno()).st_ino, **source_bindings,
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
