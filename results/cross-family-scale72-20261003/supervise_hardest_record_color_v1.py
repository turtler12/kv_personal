"""Exclusive CPU-prepare and GPU-training supervisor for hardest-record-color v1."""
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
SOURCE = ROOT / "hardest-record-color-src-v1"
OUTPUT = ROOT / "hardest-record-color-v1"
PYTHON = ROOT / "runtime-v2/bin/python"
MANIFEST_FILES = {
    "train_hardest_record_color_v1.py",
    "hardest_record_color_objective_v1.py",
    "neighbor_margin_objective_v1.py",
    "supervise_hardest_record_color_v1.py",
    "audit_hardest_record_color_preparation_v1.py",
    "policy.json",
    "independent-development-validation-lower-lr-v2.json",
    "dev-next-iteration-analysis-v13.md",
}


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()).hexdigest()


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
        raise RuntimeError("record-order deployment manifest differs")
    for name, expected in manifest["files"].items():
        path = SOURCE / name
        if path.parent != SOURCE or sha(path) != expected:
            raise RuntimeError("candidate source binding differs: " + name)
    policy = read(SOURCE / "policy.json")
    if (
        policy.get("schema_version") != "scale72-hardest-record-color-policy/v1"
        or policy.get("candidate") != OUTPUT.name
        or policy.get("source_version") != SOURCE.name
        or policy.get("candidate_script_sha256")
        != sha(SOURCE / "train_hardest_record_color_v1.py")
        or policy.get("objective_script_sha256")
        != sha(SOURCE / "hardest_record_color_objective_v1.py")
        or policy.get("plan_sha256") != sha(SOURCE / "dev-next-iteration-analysis-v13.md")
        or policy.get("rationale_sha256")
        != sha(SOURCE / "dev-next-iteration-analysis-v13.md")
    ):
        raise RuntimeError("record-order policy source binding differs")
    predecessor = verify_rejected_predecessor(policy)
    # Bind all completed rejections/diagnostics alongside inherited initialization.
    trainer_path = SOURCE / "train_hardest_record_color_v1.py"
    spec = importlib.util.spec_from_file_location("record_order_bound_trainer", trainer_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the bound trainer policy validator")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer.validate_policy(ROOT, SOURCE / "policy.json")
    predecessor.update({field: sha(ROOT / relative) for field, relative
                        in trainer.EVIDENCE_POLICY_PATHS.items()})
    production_manifest = ROOT / "src-v10/deployment-manifest.json"
    for name, expected in read(production_manifest)["files"].items():
        if sha(ROOT / "src-v10" / name) != expected:
            raise RuntimeError("immutable production source differs: " + name)
    production_hash = verify_production_lineage(production_manifest)
    return sha(manifest_path), production_hash, predecessor


def stage_paths(stage: str) -> tuple[Path, Path]:
    return (
        ROOT / f"hardest-record-color-v1-{stage}.log",
        ROOT / f"hardest-record-color-v1-{stage}-exit.json",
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
    stage_admission = {"cpu_only": True} if stage == "prepare" else gpu_admission()
    log_path, exit_path = stage_paths(stage)
    command = [
        str(PYTHON),
        "-u",
        str(SOURCE / "train_hardest_record_color_v1.py"),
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
    receipt.update(stage=stage, command=command, status="running", stage_admission=stage_admission)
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
        "admission": stage_admission,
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


def verify_preparation_receipt(source_hash: str) -> None:
    prepared = read(ROOT / "prepare-hardest-record-color-v1-supervisor.json")
    if (
        prepared.get("status") != "complete"
        or len(prepared.get("completed", [])) != 1
        or prepared["completed"][0].get("stage") != "prepare"
        or prepared["completed"][0].get("exit_code") != 0
        or prepared["completed"][0].get("done_sha256") != sha(OUTPUT / "prepare/DONE.json")
        or prepared.get("source_manifest_sha256") != source_hash
        or prepared.get("policy_sha256") != sha(SOURCE / "policy.json")
        or prepared["completed"][0] != read(ROOT / "hardest-record-color-v1-prepare-exit.json")
        or (ROOT / "prepare-hardest-record-color-v1-FAILED.json").exists()
    ):
        raise RuntimeError("CPU preparation receipt differs")


def verify_independent_preparation(source_hash: str) -> dict[str, Any]:
    verify_preparation_receipt(source_hash)
    audit = read(OUTPUT / "prepare/independent-audit.json")
    config = read(OUTPUT / "config.json")
    done = read(OUTPUT / "prepare/DONE.json")
    policy = read(SOURCE / "policy.json")
    evidence = {field: value for field, value in policy.items()
                if field.startswith(("neighbor_margin_", "hybrid_", "attention_", "record_order_", "alignment_identifiability_"))
                and field != "neighbor_margin_objective_script_sha256"}
    claims = {
        "cuda_initialized": False, "development_or_final_text_used": False,
        "captures_or_tensors_written": False,
        "schedule_rows": 128, "unique_base_ids": 128, "unique_factual_identities": 256,
        "length_counts": {str(length): 32 for length in (1024, 2048, 4096, 8192)},
        "questions_per_update": 32, "supervised_tokens_per_update": 64,
        "total_questions": 4096, "total_supervised_tokens": 8192,
        "completed_predecessor_evidence_sha256": evidence,
        "production_source_sha256": policy.get("production_source_sha256"),
        "production_manifest_sha256": sha(ROOT / "src-v10/deployment-manifest.json"),
        "augmentation_seed": 202610052, "permutations_checked": 128,
        "fixed_positions": 0, "preserved_directed_adjacencies": 0,
        "non_fact_bytes_preserved": True, "qa_mapping_preserved": True,
        "source_target_token_geometry_preserved": True,
        "production_teacher_forcing_supervision_checked": True,
        "contexts_per_update": 4, "equal_context_weight": 0.25,
        "context_order": ["original", "counterfactual", "permuted", "permuted_counterfactual"],
        "augmentation_policy_sha256": hash_json(policy.get("augmentation")),
        "eligible_questions": 4096, "minimum_eligible_per_context": 8,
        "maximum_eligible_per_context": 8, "contexts_without_eligible_questions": 0,
        "distinct_string_token_collisions": 0,
        "prior_schedule_and_augmentation_byte_identity": True,
        "all_record_colors_checked_per_suffix": True,
        "gold_excluded_from_candidates": True, "candidate_token_ids_sorted_unique": True,
        "prior_record_order_preparation_sha256": {
            field: sha(ROOT / relative) for field, relative in {
                "record_order_schedule_sha256": "record-order-v1/prepare/schedule.json",
                "record_order_augmentations_sha256": "record-order-v1/prepare/record-order-augmentations.json",
                "record_order_augmentation_audit_sha256": "record-order-v1/prepare/record-order-augmentation-audit.json",
            }.items()
        },
    }
    if len(evidence) != 53 or any(
            audit.get(field) != expected or type(audit.get(field)) is not type(expected)
            for field, expected in claims.items()):
        raise RuntimeError("independent preparation claims differ")
    negatives = OUTPUT / "prepare/hardest-color-negatives.json"
    negative_audit = OUTPUT / "prepare/hardest-color-negative-audit.json"
    augmentations = OUTPUT / "prepare/record-order-augmentations.json"
    augmentation_audit = OUTPUT / "prepare/record-order-augmentation-audit.json"
    if (
        audit.get("schema_version") != "scale72-hardest-record-color-preparation-audit/v1"
        or audit.get("validation_passed") is not True
        or audit.get("cpu_only") is not True
        or audit.get("candidate") != OUTPUT.name
        or audit.get("source_version") != SOURCE.name
        or audit.get("script_sha256")
        != sha(SOURCE / "audit_hardest_record_color_preparation_v1.py")
        or audit.get("policy_sha256") != sha(SOURCE / "policy.json")
        or audit.get("trainer_sha256") != sha(SOURCE / "train_hardest_record_color_v1.py")
        or audit.get("objective_sha256") != sha(SOURCE / "hardest_record_color_objective_v1.py")
        or audit.get("config_sha256") != sha(OUTPUT / "config.json")
        or audit.get("prepare_done_sha256") != sha(OUTPUT / "prepare/DONE.json")
        or audit.get("schedule_sha256") != sha(OUTPUT / "prepare/schedule.json")
        or audit.get("hardest_color_negatives_sha256") != sha(negatives)
        or audit.get("hardest_color_negative_audit_sha256") != sha(negative_audit)
        or config.get("hardest_color_negatives_sha256") != sha(negatives)
        or config.get("hardest_color_negative_audit_sha256") != sha(negative_audit)
        or done.get("hardest_color_negatives_sha256") != sha(negatives)
        or done.get("hardest_color_negative_audit_sha256") != sha(negative_audit)
        or audit.get("total_contexts") != 512
        or audit.get("contexts_without_eligible_questions") != 0
        or audit.get("distinct_string_token_collisions") != 0
        or len(read(augmentations)) != 128
        or audit.get("augmentation_records_sha256") != hash_json(read(augmentations))
        or config.get("augmentation") != policy.get("augmentation")
        or any(record.get(field) != sha(path) for record in (config, done, audit)
               for field, path in (
                   ("record_order_augmentations_sha256", augmentations),
                   ("record_order_augmentation_audit_sha256", augmentation_audit),
               ))
    ):
        raise RuntimeError("independent record-order preparation audit differs")
    predecessor = ROOT / "length-adaptation-v2/prepare/schedule.json"
    if (
        audit.get("predecessor_schedule_sha256") != sha(predecessor)
        or sha(OUTPUT / "prepare/schedule.json") != sha(predecessor)
    ):
        raise RuntimeError("lower-LR schedule preservation differs")
    for current, previous in (
        (OUTPUT / "prepare/schedule.json", ROOT / "record-order-v1/prepare/schedule.json"),
        (augmentations, ROOT / "record-order-v1/prepare/record-order-augmentations.json"),
        (augmentation_audit, ROOT / "record-order-v1/prepare/record-order-augmentation-audit.json"),
    ):
        if current.read_bytes() != previous.read_bytes():
            raise RuntimeError("prior record-order schedule/augmentation bytes changed")
    aggregate = read(negative_audit)
    if (type(audit.get("total_negatives")) is not int or not 4096 <= audit["total_negatives"] <= 4096 * 7
            or type(audit.get("min_negatives")) is not int or type(audit.get("max_negatives")) is not int
            or not 1 <= audit["min_negatives"] <= audit["max_negatives"] <= 7
            or aggregate.get("schema_version") != "scale72-hardest-record-color-negative-audit/v1"
            or any(aggregate.get(key) != audit.get(key) for key in (
                "total_contexts", "eligible_questions", "total_negatives", "min_negatives", "max_negatives",
                "contexts_without_eligible_questions", "distinct_string_token_collisions", "negative_records_sha256"))
            or audit.get("negative_records_sha256") != hash_json(read(negatives))):
        raise RuntimeError("hardest-color candidate-set audit differs")
    terminal = read(ROOT / "audit-hardest-record-color-v1-supervisor.json")
    completed = terminal.get("completed", [])
    if (terminal.get("status") != "complete"
            or terminal.get("source_manifest_sha256") != source_hash
            or terminal.get("policy_sha256") != sha(SOURCE / "policy.json")
            or len(completed) != 1
            or completed[0].get("stage") != "independent_preparation"
            or completed[0].get("exit_code") != 0
            or completed[0].get("audit_sha256") != sha(OUTPUT / "prepare/independent-audit.json")
            or (ROOT / "audit-hardest-record-color-v1-FAILED.json").exists()):
        raise RuntimeError("independent preparation terminal receipt differs")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prepare", "audit", "gpu"), required=True)
    args = parser.parse_args()
    require_unset_numerical_overrides()
    lock = (ROOT / "h100-campaign.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    source_hash, production_hash, predecessor = verify_source()
    name = {"prepare": "prepare-hardest-record-color-v1",
            "audit": "audit-hardest-record-color-v1", "gpu": "hardest-record-color-v1"}[args.phase]
    receipt_path = ROOT / f"{name}-supervisor.json"
    if receipt_path.exists() or (ROOT / f"{name}-FAILED.json").exists():
        raise FileExistsError("supervisor already launched for this phase")
    if args.phase == "prepare":
        if OUTPUT.exists():
            raise FileExistsError("candidate output already exists")
        require_fresh_stage("prepare")
        admission: dict[str, Any] = {"cpu_only": True}
    elif args.phase == "audit":
        verify_preparation_receipt(source_hash)
        if (OUTPUT / "prepare/independent-audit.json").exists():
            raise FileExistsError("independent preparation audit already exists")
        admission = {"cpu_only": True}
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
        stages = {"prepare": ("prepare",), "audit": (), "gpu": ("smoke", "train")}[args.phase]
        if args.phase == "audit":
            if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
                raise RuntimeError("preparation audit must hide CUDA devices")
            audit_path = SOURCE / "audit_hardest_record_color_preparation_v1.py"
            spec = importlib.util.spec_from_file_location("hardest_record_color_preparation_auditor", audit_path)
            if spec is None or spec.loader is None:
                raise RuntimeError("cannot load independent preparation auditor")
            auditor = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(auditor)
            result = auditor.audit(ROOT)
            audit_output = OUTPUT / "prepare/independent-audit.json"
            write_new(audit_output, result)
            receipt["completed"].append({"stage": "independent_preparation", "exit_code": 0,
                                         "audit_sha256": sha(audit_output), "finished": time.time()})
        for stage in stages:
            run_stage(stage, receipt, receipt_path, lock)
        verify_source()
        receipt["status"] = (
            "complete" if args.phase in ("prepare", "audit") else "training_complete_evaluation_pending"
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
