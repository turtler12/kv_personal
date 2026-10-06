"""CPU-only token/provenance and checkpoint audit for length adaptation."""
from __future__ import annotations

from collections import Counter
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import time
from typing import Any


ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
TRAIN = "length-adaptation-v2"
EVALUATION = "length-adaptation-evaluation-v3"
STEPS = (0, 32, 64, 96, 128)
LENGTHS = (1024, 2048, 4096, 8192)
EVALUATION_MANIFEST_SHA256 = "971bc83d13ebeeb0c3700f21b0542cdd84a67caa11764c20e51c43da8289330d"
TRAINING_MANIFEST_SHA256 = "c0046c7fec7eb6b7a4d4c538539958acd09197abc69a93cb19f51e492c75a9a8"
EVALUATOR_SHA256 = "c34ffe9d530147135e5dfc22adfa8ba814bf784c3d4f8fcd2ccb9af47712c3d5"
SOURCE_CONTEXT_ARMS = {"dense", "sparse", "wrong_source", "source_zero", "target_zero"}
NATIVE_CONTEXT_ARMS = {"native", "wrong_native"}
FACT = re.compile(r"The (\w+) box is (\w+)\.")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def identity(prefix: str) -> str:
    facts = sorted(FACT.findall(prefix))
    if len(facts) != 8 or len({name for name, _ in facts}) != 8:
        raise ValueError("expected eight distinct factual records")
    return hashlib.sha256(json.dumps(facts).encode()).hexdigest()


def token_hash(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def first_generation_eos(generation: dict[str, Any]) -> int:
    value = generation.get("eos_token_id")
    value = value[0] if isinstance(value, list) and value else value
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("target generation-config EOS differs")
    return value


def verify_paired_ancestry(
    cases_path: Path, parent_cases_path: Path, parent_audit_path: Path
) -> dict[str, str]:
    cases_sha = digest(cases_path)
    if (
        cases_path.read_bytes() != parent_cases_path.read_bytes()
        or cases_sha != digest(parent_cases_path)
        or read(parent_audit_path).get("artifact_sha256", {}).get("paired_cases") != cases_sha
    ):
        raise ValueError("paired development cases differ from frozen V13 evidence")
    return {
        "cases_sha256": cases_sha,
        "parent_paired_cases_sha256": digest(parent_cases_path),
        "parent_independent_audit_sha256": digest(parent_audit_path),
    }


def verify_stale_source_metadata_precedent(
    cases_path: Path, case_ids: list[str], stored: list[int], actual: list[int],
    parent_audit_path: Path, parent_strict_audit_path: Path,
) -> dict[str, Any]:
    if not (len(case_ids) == len(stored) == len(actual)):
        raise ValueError("source metadata comparison geometry differs")
    stale = [case_id for case_id, old, current in zip(case_ids, stored, actual, strict=True)
             if old != current]
    parent_audit = read(parent_audit_path)
    strict_artifacts = read(parent_strict_audit_path).get("artifact_sha256", {})
    parent_audit_sha = digest(parent_audit_path)
    if (
        strict_artifacts.get("tokenizer_audit") != parent_audit_sha
        or strict_artifacts.get("post_timing_tokenizer_audit") != parent_audit_sha
        or parent_audit.get("validation_passed") is not True
        or parent_audit.get("cpu_only") is not True
        or parent_audit.get("case_count") != len(case_ids)
        or parent_audit.get("cases_sha256") != digest(cases_path)
        or parent_audit.get("stale_case_source_metadata_ids") != stale
    ):
        raise ValueError("stale source metadata differs from successful V13 CPU audit")
    return {
        "stale_case_source_metadata_count": len(stale),
        "stale_case_source_metadata_ids_sha256": hash_json(stale),
        "parent_post_timing_tokenizer_audit_sha256": parent_audit_sha,
        "source_metadata_policy": (
            "Actual source tokens and hashes are recomputed; known stale serialized source_tokens "
            "are retained as immutable V13 evidence and matched to its successful CPU audit."
        ),
    }


def verify_paired_raw_geometry(
    rows_path: Path, source_by_case: dict[str, int], target_by_case: dict[str, int],
    suffix_by_case: dict[str, int],
) -> dict[str, Any]:
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line]
    if len(rows) != 3840:
        raise ValueError("paired raw-row count differs")
    source_context_rows = zero_source_rows = 0
    for row in rows:
        case_id, arm = row.get("case"), row.get("arm")
        if case_id not in source_by_case or not isinstance(arm, str):
            raise ValueError("paired raw-row case/arm differs")
        source_tokens = row.get("source_tokens")
        target_tokens = row.get("target_prefix_tokens")
        suffix_tokens = row.get("suffix_tokens")
        if target_tokens != target_by_case[case_id] or suffix_tokens != suffix_by_case[case_id]:
            raise ValueError("paired raw-row target/suffix geometry differs")
        if arm in SOURCE_CONTEXT_ARMS:
            if source_tokens != source_by_case[case_id]:
                raise ValueError("paired raw-row source geometry differs")
            if (row.get("target_input_tokens") != suffix_tokens
                    or row.get("prefix_cache_tokens") != target_tokens):
                raise ValueError("paired mapped/control cache geometry differs")
            source_context_rows += 1
        elif arm in NATIVE_CONTEXT_ARMS:
            if (source_tokens != 0
                    or row.get("target_input_tokens") != target_tokens + suffix_tokens
                    or row.get("prefix_cache_tokens") != 0):
                raise ValueError("paired native geometry differs")
            zero_source_rows += 1
        elif arm == "split_native":
            if (source_tokens != 0 or row.get("target_input_tokens") != suffix_tokens
                    or row.get("prefix_cache_tokens") != target_tokens):
                raise ValueError("paired split-native geometry differs")
            zero_source_rows += 1
        elif arm == "no_context":
            if (source_tokens != 0 or row.get("prefix_cache_tokens") != 0
                    or row.get("first_result_cache_tokens") != row.get("target_input_tokens")):
                raise ValueError("paired no-context geometry differs")
            zero_source_rows += 1
        else:
            raise ValueError("unexpected paired raw-row arm")
    return {
        "paired_rows_sha256": digest(rows_path),
        "paired_rows_checked": len(rows),
        "source_context_rows_checked": source_context_rows,
        "zero_source_rows_checked": zero_source_rows,
        "actual_raw_source_target_suffix_geometry_verified": True,
        "arm_specific_cache_geometry_verified": True,
    }


def verify_manifest(directory: Path, expected_files: set[str]) -> str:
    manifest_path = directory / "deployment-manifest.json"
    manifest = read(manifest_path)
    files = manifest.get("files")
    if manifest.get("version") != directory.name or not isinstance(files, dict):
        raise ValueError("immutable source manifest differs: " + directory.name)
    if expected_files and set(files) != expected_files:
        raise ValueError("immutable source file set differs: " + directory.name)
    for name, expected in files.items():
        path = directory / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError("immutable source file differs: " + name)
    return digest(manifest_path)


def verify_training_with_evaluator(root: Path) -> dict[str, Any]:
    evaluation_source = root / "length-adaptation-evaluation-src-v3"
    training_source = root / "length-adaptation-src-v2"
    evaluation_manifest = verify_manifest(evaluation_source, {
        "evaluate_length_adaptation_v3.py",
        "supervise_length_adaptation_evaluation_v3.py",
    })
    training_manifest = verify_manifest(training_source, {
        "train_length_adaptation_v2.py", "supervise_length_adaptation_v2.py",
        "policy.json", "independent-development-validation-v13.json",
        "audit_length_adaptation_preparation_v2.py",
    })
    production_manifest = verify_manifest(root / "src-v10", set())
    evaluator_path = evaluation_source / "evaluate_length_adaptation_v3.py"
    if (
        evaluation_manifest != EVALUATION_MANIFEST_SHA256
        or training_manifest != TRAINING_MANIFEST_SHA256
        or digest(evaluator_path) != EVALUATOR_SHA256
    ):
        raise ValueError("lower-LR immutable source binding differs")
    spec = importlib.util.spec_from_file_location("length_adaptation_evaluator_audited", evaluator_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import frozen length-adaptation evaluator")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    supervisor_path = evaluation_source / "supervise_length_adaptation_evaluation_v3.py"
    supervisor_spec = importlib.util.spec_from_file_location(
        "length_adaptation_supervisor_audited", supervisor_path
    )
    if supervisor_spec is None or supervisor_spec.loader is None:
        raise RuntimeError("cannot import frozen repaired evaluation supervisor")
    supervisor = importlib.util.module_from_spec(supervisor_spec)
    supervisor_spec.loader.exec_module(supervisor)
    if supervisor.ROOT != root:
        raise ValueError("repaired evaluation supervisor root differs")
    failed_v2_admission = supervisor.verify_failed_v2_admission()
    config, checkpoints, provenance = evaluator.verify_training(root)
    expected = [
        root / TRAIN / "train/checkpoints" / f"step-{step:05d}.pt" for step in STEPS
    ]
    if checkpoints != expected:
        raise ValueError("evaluator-verified checkpoint set differs")
    return {
        "evaluation_source_manifest_sha256": evaluation_manifest,
        "training_source_manifest_sha256": training_manifest,
        "production_source_manifest_sha256": production_manifest,
        "evaluator_sha256": digest(evaluator_path),
        "config_sha256": digest(root / TRAIN / "config.json"),
        "checkpoint_sha256": {path.name: digest(path) for path in checkpoints},
        "returned_provenance": provenance,
        "finite_frozen_checkpoint_state_verified": True,
        "candidate": config["candidate"],
        "failed_v2_admission": failed_v2_admission,
    }


def verify_predecessor_rejection(root: Path) -> dict[str, Any]:
    policy_path = root / "length-adaptation-src-v2/policy.json"
    policy = read(policy_path)
    paths = {
        "audit": root / "length-adaptation-evaluation-v1/independent-development-validation.json",
        "selection": root / "length-adaptation-evaluation-v1/development/selection.json",
        "rows": root / "length-adaptation-evaluation-v1/development/paired-rows.jsonl",
        "train_done": root / "length-adaptation-v1/train/DONE.json",
        "prepare_done": root / "length-adaptation-v1/prepare/DONE.json",
        "schedule": root / "length-adaptation-v1/prepare/schedule.json",
    }
    policy_fields = {
        "audit": "parent_length_adaptation_audit_sha256",
        "selection": "parent_length_adaptation_selection_sha256",
        "rows": "parent_length_adaptation_rows_sha256",
        "train_done": "parent_length_adaptation_train_done_sha256",
        "prepare_done": "parent_length_adaptation_prepare_done_sha256",
        "schedule": "parent_length_adaptation_schedule_sha256",
    }
    hashes = {name: digest(path) for name, path in paths.items()}
    if any(policy.get(field) != hashes[name] for name, field in policy_fields.items()):
        raise ValueError("lower-LR policy predecessor binding differs")
    audit = read(paths["audit"])
    supervisor = read(root / "length-adaptation-evaluation-v1-development-supervisor.json")
    exit_receipt = read(root / "length-adaptation-evaluation-v1-development-exit.json")
    if (
        audit.get("protocol_valid") is not True
        or audit.get("scientific_acceptance_passed") is not False
        or audit.get("verdict") != "REJECTED.json"
        or audit.get("raw_rows") != 3840
        or audit.get("selected_adaptation_step") != 64
        or audit.get("selection_sha256") != hashes["selection"]
        or audit.get("paired_rows_sha256") != hashes["rows"]
        or audit.get("candidate_train_done_sha256") != hashes["train_done"]
        or supervisor.get("status") != "development_rejected"
        or exit_receipt.get("exit_code") != 2
        or (root / "length-adaptation-evaluation-v1/final").exists()
    ):
        raise ValueError("canonical rejected length-adaptation evidence differs")
    return {
        "campaign": "length-adaptation-evaluation-v1",
        "protocol_valid": True,
        "scientific_acceptance_passed": False,
        "selected_adaptation_step": 64,
        "artifact_sha256": hashes,
        "policy_sha256": digest(policy_path),
        "final_has_not_run": True,
    }


def bind_completed_supervisor_validation(
    admission: dict[str, Any], current: dict[str, Any]
) -> dict[str, Any]:
    receipt = admission["development_receipt"]
    recorded = receipt.get("verified_training")
    if not isinstance(recorded, dict):
        raise ValueError("development supervisor lacks verified training evidence")
    expected_receipt_hashes = {
        "evaluation_source_manifest_sha256": current["evaluation_source_manifest_sha256"],
        "training_source_manifest_sha256": current["training_source_manifest_sha256"],
        "production_source_manifest_sha256": current["production_source_manifest_sha256"],
        "evaluator_sha256": current["evaluator_sha256"],
    }
    if any(receipt.get(name) != value for name, value in expected_receipt_hashes.items()):
        raise ValueError("development supervisor source/evaluator provenance differs")
    failed_v2_admission = current.get("failed_v2_admission")
    if (
        not isinstance(failed_v2_admission, dict)
        or receipt.get("failed_v2_admission") != failed_v2_admission
        or failed_v2_admission.get("failed_before_gpu_admission") is not True
        or failed_v2_admission.get("output_and_gpu_worker_artifacts_absent") is not True
    ):
        raise ValueError("development supervisor failed-v2 admission binding differs")
    expected_training = {
        "candidate": current["candidate"],
        "config_sha256": current["config_sha256"],
        "checkpoint_sha256": current["checkpoint_sha256"],
        "evaluator_training_provenance": current["returned_provenance"],
    }
    if any(recorded.get(name) != value for name, value in expected_training.items()):
        raise ValueError("development supervisor verified-training evidence differs")
    train_done = current["returned_provenance"].get("train_done_sha256")
    if not isinstance(train_done, str) or recorded.get("train_done_sha256") != train_done:
        raise ValueError("development supervisor train-DONE evidence differs")
    return {
        **expected_receipt_hashes,
        "verified_training_sha256": hash_json(recorded),
        "development_supervisor_sha256": admission["development_receipt_sha256"],
        "failed_v2_admission": current["failed_v2_admission"],
    }


def terminal_evaluation(root: Path = ROOT) -> dict[str, Any]:
    evaluation = root / EVALUATION
    development_receipt_path = root / f"{EVALUATION}-development-supervisor.json"
    development = read(development_receipt_path)
    status = development.get("status")
    if status not in {
        "development_rejected", "development_complete_independent_audit_pending"
    }:
        raise ValueError("development GPU timing is not terminal")
    completed = development.get("completed")
    exit_path = root / f"{EVALUATION}-development-exit.json"
    if (
        not isinstance(completed, list)
        or len(completed) != 1
        or completed[0].get("stage") != "development"
        or read(exit_path) != completed[0]
        or completed[0].get("done_sha256") != digest(evaluation / "development/DONE.json")
    ):
        raise ValueError("development supervisor receipt differs")
    expected_exit = 2 if status == "development_rejected" else 0
    if completed[0].get("exit_code") != expected_exit:
        raise ValueError("development terminal exit differs")
    final_receipt_path = root / f"{EVALUATION}-final-supervisor.json"
    final_completed = final_receipt_path.is_file()
    final_receipt = None
    if final_completed:
        final_receipt = read(final_receipt_path)
        final_exit_path = root / f"{EVALUATION}-final-exit.json"
        if (
            status != "development_complete_independent_audit_pending"
            or final_receipt.get("status") != "complete"
            or final_receipt.get("phase") != "final"
            or len(final_receipt.get("completed", [])) != 1
            or final_receipt["completed"][0].get("stage") != "final"
            or final_receipt["completed"][0].get("exit_code") != 0
            or read(final_exit_path) != final_receipt["completed"][0]
            or final_receipt["completed"][0].get("done_sha256")
            != digest(evaluation / "final/DONE.json")
        ):
            raise ValueError("final supervisor receipt differs")
    elif (evaluation / "final").exists():
        raise ValueError("final artifacts exist without terminal final supervisor")
    return {
        "evaluation": evaluation,
        "development_receipt": development,
        "development_receipt_sha256": digest(development_receipt_path),
        "development_exit_sha256": digest(exit_path),
        "status": "complete" if final_completed else status,
        "final_completed": final_completed,
        "final_receipt_sha256": digest(final_receipt_path) if final_completed else None,
    }


def tokenizer_audit(root: Path, admission: dict[str, Any], source: Any, target: Any) -> dict[str, Any]:
    evaluation = admission["evaluation"]
    train = root / TRAIN
    parent = root / "campaign-v13"
    config_path = train / "config.json"
    config, parent_config = read(config_path), read(parent / "config.json")
    cases_path = evaluation / "development/paired-cases.json"
    parent_cases_path = parent / "development/paired-cases.json"
    parent_audit_path = root / "independent-development-validation-v13.json"
    ancestry = verify_paired_ancestry(cases_path, parent_cases_path, parent_audit_path)
    cases = read(cases_path)
    if not isinstance(cases, list) or len(cases) != 256:
        raise ValueError("paired development case count differs")
    excluded = parent_config.get("excluded_identities")
    if not isinstance(excluded, dict):
        raise ValueError("parent historical exclusions are missing")
    excluded_path = Path(excluded["path"])
    if digest(excluded_path) != excluded["sha256"]:
        raise ValueError("historical exclusion hash differs")
    excluded_values = read(excluded_path)
    if (
        not isinstance(excluded_values, list)
        or len(excluded_values) != len(set(excluded_values))
        or any(not isinstance(value, str) or len(value) != 64 for value in excluded_values)
    ):
        raise ValueError("historical exclusion set differs")
    excluded_set = set(excluded_values)
    target_model = Path(config["target"])
    generation_path = target_model / "generation_config.json"
    generation = read(generation_path)
    eos = first_generation_eos(generation)
    rows, identities = [], set()
    source_case_ids: list[str] = []
    stored_source_lengths: list[int] = []
    actual_source_lengths: list[int] = []
    source_by_case: dict[str, int] = {}
    target_by_case: dict[str, int] = {}
    suffix_by_case: dict[str, int] = {}
    length_counts: Counter[int] = Counter()
    source_lengths: dict[int, list[int]] = {length: [] for length in LENGTHS}
    target_lengths: dict[int, list[int]] = {length: [] for length in LENGTHS}
    seen = set()
    for case in cases:
        case_id = case.get("id")
        if not isinstance(case_id, str) or case_id in seen:
            raise ValueError("paired case IDs differ")
        seen.add(case_id)
        original, wrong = identity(case["prefix"]), identity(case["wrong_prefix"])
        if (
            original != case.get("original_identity")
            or wrong != case.get("wrong_identity")
            or original == wrong
            or {original, wrong} & excluded_set
        ):
            raise ValueError("paired factual identity binding differs")
        identities.update((original, wrong))
        src = list(source.encode(case["prefix"], add_special_tokens=False))
        wrong_src = list(source.encode(case["wrong_prefix"], add_special_tokens=False))
        tgt = list(target.encode(case["prefix"], add_special_tokens=False))
        wrong_tgt = list(target.encode(case["wrong_prefix"], add_special_tokens=False))
        suffix = list(target.encode(case["suffix"], add_special_tokens=False))
        answer = list(target.encode(case["answer"], add_special_tokens=False))
        wrong_answer = list(target.encode(case["wrong_answer"], add_special_tokens=False))
        if (
            len(src) != len(wrong_src)
            or len(tgt) != len(wrong_tgt)
            or len(answer) != 1
            or len(wrong_answer) != 1
            or case.get("target_prefix_tokens") != len(tgt)
            or tgt + suffix != list(target.encode(
                case["prefix"] + case["suffix"], add_special_tokens=False
            ))
            or wrong_tgt + suffix != list(target.encode(
                case["wrong_prefix"] + case["suffix"], add_special_tokens=False
            ))
            or suffix + answer != list(target.encode(
                case["suffix"] + case["answer"], add_special_tokens=False
            ))
        ):
            raise ValueError("paired token geometry differs")
        bucket = int(case["bucket"])
        if bucket not in LENGTHS or not bucket <= len(tgt) < bucket + 12:
            raise ValueError("paired length bucket differs")
        length_counts[bucket] += 1
        source_lengths[bucket].append(len(src))
        target_lengths[bucket].append(len(tgt))
        source_case_ids.append(case_id)
        stored_source_lengths.append(int(case["source_tokens"]))
        actual_source_lengths.append(len(src))
        source_by_case[case_id] = len(src)
        target_by_case[case_id] = len(tgt)
        suffix_by_case[case_id] = len(suffix)
        rows.append([
            case_id, original, wrong, token_hash(src), token_hash(wrong_src),
            token_hash(tgt), token_hash(wrong_tgt), token_hash(suffix),
            token_hash(answer + [eos]), token_hash(wrong_answer + [eos]), bucket,
        ])
    if length_counts != Counter({length: 64 for length in LENGTHS}):
        raise ValueError("paired per-length counts differ")
    source_metadata = verify_stale_source_metadata_precedent(
        cases_path, source_case_ids, stored_source_lengths, actual_source_lengths,
        root / "campaign-v13-development-tokenizer-audit.json",
        parent_audit_path,
    )
    raw_geometry = verify_paired_raw_geometry(
        evaluation / "development/paired-rows.jsonl",
        source_by_case, target_by_case, suffix_by_case,
    )
    adoption_path = parent / "adoption.json"
    adoption = read(adoption_path)
    inherited = adoption.get("inherited_artifacts", {})
    data_hashes = {
        "data/dev.json": digest(parent / "data/dev.json"),
        "data/warmup.json": digest(parent / "data/warmup.json"),
        # Keep final bytes unseen before final admission; preparation already audited them.
        "data/final.json": inherited.get("data/final.json"),
    }
    if (not isinstance(data_hashes["data/final.json"], str)
            or any(inherited.get(name) != value for name, value in data_hashes.items())):
        raise ValueError("frozen evaluation data bindings differ")
    preparation_path = parent / "prepare/independent-tokenizer-audit.json"
    preparation = read(preparation_path)
    if (
        preparation.get("validation_passed") is not True
        or preparation.get("gpu_used") is not False
        or preparation.get("total_frozen_rows_checked") != 1104
        or preparation.get("historical_exclusions") != len(excluded_values)
    ):
        raise ValueError("parent preparation token audit differs")
    public_path, staging_path = root / "public-model-manifest.json", root / "staging-DONE.json"
    public = read(public_path)
    if read(staging_path).get("models") != public:
        raise ValueError("staged model bindings differ")
    model_hashes = {}
    for role, model, tokenizer in (("source", Path(config["source"]), source),
                                   ("target", Path(config["target"]), target)):
        if public[role]["path"] != str(model):
            raise ValueError("public model path differs")
        published = {item["file"]: item["sha256"] for item in public[role]["files"]}
        files = {}
        required = ["config.json", "tokenizer.json", "tokenizer_config.json"]
        if role == "target":
            required.append("generation_config.json")
        for name in required:
            if digest(model / name) != published[name]:
                raise ValueError("public tokenizer/model hash differs")
            files[name] = published[name]
        model_hashes[role] = {"path": str(model), "files_sha256": files,
                              "tokenizer_class": type(tokenizer).__name__}
    return {
        "schema_version": "scale72-lower-lr-adaptation-development-tokenizer-audit/v1",
        "validation_passed": True, "cpu_only": True, "campaign": EVALUATION,
        "case_count": len(cases), "questions_checked": len(cases),
        "unique_factual_identities": len(identities),
        **ancestry, "case_geometry_sha256": hash_json(rows),
        "identity_set_sha256": hash_json(sorted(identities)),
        "length_counts": {str(key): value for key, value in sorted(length_counts.items())},
        "source_token_ranges": {str(key): [min(value), max(value)]
                                for key, value in source_lengths.items()},
        "target_token_ranges": {str(key): [min(value), max(value)]
                                for key, value in target_lengths.items()},
        "answer_and_eos_supervision_checked": True,
        **source_metadata,
        **raw_geometry,
        "supervised_eos_id": eos,
        "supervised_eos_generation_config_sha256": digest(generation_path),
        "supervised_eos_source": "target generation_config.json first eos_token_id",
        "historical_exclusions": len(excluded_values),
        "excluded_identities_sha256": digest(excluded_path),
        "frozen_evaluation_data_sha256": data_hashes,
        "config_sha256": digest(config_path), "adoption_sha256": digest(adoption_path),
        "preparation_token_audit_sha256": digest(preparation_path),
        "public_model_manifest_sha256": digest(public_path),
        "staging_done_sha256": digest(staging_path), "models": model_hashes,
        "dataset_text_or_token_arrays_emitted": False,
        "final_data_bytes_read": False,
        "final_data_bound_via_preparation_audit": True,
        "inherited_token_geometry_policy": {
            "schema_version": "scale72-lower-lr-adaptation-token-geometry-policy/v1",
            "source_version": "completed-length-adaptation-audit-src-v2",
            "original_v1_failed_condition": "case_source_token_count",
            "stale_metadata_case_count": len(cases),
            "frozen_paired_case_bytes_changed": False,
            "actual_source_geometry_recomputed": True,
            "actual_paired_raw_geometry_bound": True,
        },
    }


def main() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU audits require CUDA_VISIBLE_DEVICES empty")
    lock = (ROOT / "h100-campaign.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    admission = terminal_evaluation()
    evaluation = admission["evaluation"]
    if Path(__file__).resolve().parent.name != "completed-lower-lr-adaptation-audit-src-v2":
        raise ValueError("unexpected lower-LR completed-audit source directory")
    predecessor_outputs = (
        evaluation / "development-tokenizer-audit.json",
        evaluation / "checkpoint-hash-validation-v1.json",
        evaluation / "completed-cpu-audits.json",
        evaluation / "generated-token-decode-audit-v1.json",
    )
    if any(path.exists() for path in predecessor_outputs):
        raise FileExistsError("unexpected predecessor v1 audit output exists")
    audit_dir = evaluation / "audits-v1"
    token_output = audit_dir / "development-tokenizer-audit.json"
    hash_output = audit_dir / "checkpoint-hash-validation.json"
    receipt_output = audit_dir / "completed-cpu-audits.json"
    if any(path.exists() for path in (token_output, hash_output, receipt_output)):
        raise FileExistsError("completed CPU audit output already exists")
    train = ROOT / TRAIN
    config = read(train / "config.json")
    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU audits initialized CUDA")
    source = AutoTokenizer.from_pretrained(config["source"], local_files_only=True)
    target = AutoTokenizer.from_pretrained(config["target"], local_files_only=True)
    evaluator_validation = verify_training_with_evaluator(ROOT)
    predecessor_rejection = verify_predecessor_rejection(ROOT)
    supervisor_validation = bind_completed_supervisor_validation(
        admission, evaluator_validation
    )
    if torch.cuda.is_initialized():
        raise RuntimeError("evaluator CPU training verification initialized CUDA")
    token_result = tokenizer_audit(ROOT, admission, source, target)
    token_result["canonical_predecessor_rejection"] = predecessor_rejection
    write(token_output, token_result)
    done_path = train / "train/DONE.json"
    expected = read(done_path).get("checkpoint_sha256")
    expected_names = {f"step-{step:05d}.pt" for step in STEPS}
    if not isinstance(expected, dict) or set(expected) != expected_names:
        raise ValueError("candidate checkpoint manifest differs")
    checkpoints = []
    for name, expected_sha in sorted(expected.items()):
        path = train / "train/checkpoints" / name
        actual = digest(path)
        if actual != expected_sha:
            raise ValueError("candidate checkpoint payload differs: " + name)
        checkpoints.append({"file": name, "sha256": actual, "bytes": path.stat().st_size})
    selection_path = evaluation / "development/selection.json"
    selection = read(selection_path)
    selected = Path(selection["checkpoint"])
    if (
        selected.parent != train / "train/checkpoints"
        or selected.name not in expected
        or selection["checkpoint_sha256"] != expected[selected.name]
        or digest(selected) != selection["checkpoint_sha256"]
    ):
        raise ValueError("selected candidate checkpoint differs")
    checkpoint_result = {
        "schema_version": "scale72-lower-lr-adaptation-checkpoint-hash-validation/v1",
        "validation_passed": True, "cpu_only": True, "campaign": EVALUATION,
        "checkpoint_payloads_rehashed_on_original_host": True,
        "checkpoint_payloads_transferred": False, "checkpoint_count": len(checkpoints),
        "train_done_sha256": digest(done_path), "checkpoints": checkpoints,
        "selection_sha256": digest(selection_path), "selected_step": selection["step"],
        "selected_checkpoint_file": selected.name,
        "selected_checkpoint_sha256": selection["checkpoint_sha256"],
        "selection": {
            "step": selection["step"], "file": selected.name,
            "sha256": selection["checkpoint_sha256"],
        },
        "evaluator_training_validation": evaluator_validation,
        "completed_supervisor_validation": supervisor_validation,
    }
    write(hash_output, checkpoint_result)
    development = evaluation / "development"
    receipt = {
        "schema_version": "scale72-lower-lr-adaptation-completed-cpu-audits/v1",
        "validation_passed": True, "cpu_only": True, "campaign": EVALUATION,
        "supervisor_status_at_start": admission["status"], "time": time.time(),
        "tokenizer_audit_sha256": digest(token_output),
        "checkpoint_hash_audit_sha256": digest(hash_output),
        "development_supervisor_sha256": admission["development_receipt_sha256"],
        "development_exit_sha256": admission["development_exit_sha256"],
        "development_done_sha256": digest(development / "DONE.json"),
        "selection_sha256": digest(selection_path),
        "provenance_sha256": digest(evaluation / "provenance.json"),
        "training_supervisor_sha256": digest(ROOT / f"{TRAIN}-supervisor.json"),
        "preparation_audit_sha256": digest(train / "prepare/independent-audit.json"),
        "config_sha256": digest(train / "config.json"),
        "train_done_sha256": digest(done_path),
        "evaluation_source_manifest_sha256": admission["development_receipt"][
            "evaluation_source_manifest_sha256"
        ],
        "training_source_manifest_sha256": evaluator_validation[
            "training_source_manifest_sha256"
        ],
        "production_source_manifest_sha256": evaluator_validation[
            "production_source_manifest_sha256"
        ],
        "evaluator_sha256": evaluator_validation["evaluator_sha256"],
        "evaluator_training_validation_sha256": hash_json(evaluator_validation),
        "evaluator_training_provenance": evaluator_validation["returned_provenance"],
        "failed_v2_admission": evaluator_validation["failed_v2_admission"],
        "finite_frozen_checkpoint_state_verified": True,
        "canonical_predecessor_rejection": predecessor_rejection,
        "completed_supervisor_validation": supervisor_validation,
        "final_completed": admission["final_completed"],
        "final_supervisor_sha256": admission["final_receipt_sha256"],
        "script_sha256": digest(Path(__file__)),
        "source_version": Path(__file__).resolve().parent.name,
        "predecessor_v1_outputs_absent": True,
        "inherited_token_geometry_policy": token_result["inherited_token_geometry_policy"],
        "frozen_dataset_contents_transferred": False,
        "checkpoint_or_tensor_payloads_transferred": False,
    }
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU audits initialized CUDA")
    write(receipt_output, receipt)
    print(json.dumps({"validation_passed": True, "sha256": digest(receipt_output)}))


if __name__ == "__main__":
    main()
