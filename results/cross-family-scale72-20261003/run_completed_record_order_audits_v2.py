"""CPU-only token/provenance and checkpoint audit for record-order evaluation."""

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
import traceback
from typing import Any


ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
TRAIN = "record-order-v1"
EVALUATION = "record-order-evaluation-v2"
AUDIT_SOURCE = "completed-record-order-audit-src-v2"
AUDIT_FILES = {
    "run_completed_record_order_audits_v2.py",
    "run_completed_record_order_decode_audit_v2.py",
}
EVALUATION_MANIFEST_SHA256: str | None = "4455c86b3fd167582504d88b555eb682eeca9ec3175399d3155586c4938944e9"
TRAINING_MANIFEST_SHA256 = (
    "fc3d560b98b8cb164fdb7e1865c4cf3fe5f14d6267126e51b5d76a7f8bf5ef66"
)
PRODUCTION_MANIFEST_SHA256 = (
    "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6"
)
RUNTIME_RECOVERY: dict[str, Any] = {
    "artifact_sha256": {
        "record-order-evaluation-v1-deployment.json": "98b46c0a793c4cdbba52dcc9e3bbb3907adb48f45b5b99ffcb39b39387c0b7a3",
        "record-order-evaluation-v1-preflight-FAILED.json": "99474c6139a03efed53d1914ff7de65cf5110c28753206737f616c2dc763cf08",
        "record-order-evaluation-v1-preflight-reserved.json": "53e8465f2c54cde0387d5a6afa2ab59e95a110d2be678cc52ed2a73b842cd8bf",
    },
    "failure_error": "ModuleNotFoundError(\"No module named 'record_order_objective_v1'\")",
    "failure_stage": "cpu_preflight",
    "predecessor_campaign": "record-order-evaluation-v1",
    "predecessor_gpu_evaluation_started": False,
    "predecessor_source_manifest_sha256": "5b70c9697b8556ff4fcf876e84a8b6d20cb96f84debd2e6d05b8557ff02d9fbc",
    "schema_version": "scale72-record-order-runtime-recovery/v1",
    "training_reused_without_modification": True,
    "validation_passed": True,
}
STEPS = (0, 32, 64, 96, 128)
LENGTHS = (1024, 2048, 4096, 8192)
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
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
    ).hexdigest()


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
        or read(parent_audit_path).get("artifact_sha256", {}).get("paired_cases")
        != cases_sha
    ):
        raise ValueError("paired development cases differ from frozen V13 evidence")
    return {
        "cases_sha256": cases_sha,
        "parent_paired_cases_sha256": digest(parent_cases_path),
        "parent_independent_audit_sha256": digest(parent_audit_path),
    }


def verify_stale_source_metadata_precedent(
    cases_path: Path,
    case_ids: list[str],
    stored: list[int],
    actual: list[int],
    parent_audit_path: Path,
    parent_strict_audit_path: Path,
) -> dict[str, Any]:
    if not (len(case_ids) == len(stored) == len(actual)):
        raise ValueError("source metadata comparison geometry differs")
    stale = [
        case_id
        for case_id, old, current in zip(case_ids, stored, actual, strict=True)
        if old != current
    ]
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
    rows_path: Path,
    source_by_case: dict[str, int],
    target_by_case: dict[str, int],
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
        if (
            target_tokens != target_by_case[case_id]
            or suffix_tokens != suffix_by_case[case_id]
        ):
            raise ValueError("paired raw-row target/suffix geometry differs")
        if arm in SOURCE_CONTEXT_ARMS:
            if source_tokens != source_by_case[case_id]:
                raise ValueError("paired raw-row source geometry differs")
            if (
                row.get("target_input_tokens") != suffix_tokens
                or row.get("prefix_cache_tokens") != target_tokens
            ):
                raise ValueError("paired mapped/control cache geometry differs")
            source_context_rows += 1
        elif arm in NATIVE_CONTEXT_ARMS:
            if (
                source_tokens != 0
                or row.get("target_input_tokens") != target_tokens + suffix_tokens
                or row.get("prefix_cache_tokens") != 0
            ):
                raise ValueError("paired native geometry differs")
            zero_source_rows += 1
        elif arm == "split_native":
            if (
                source_tokens != 0
                or row.get("target_input_tokens") != suffix_tokens
                or row.get("prefix_cache_tokens") != target_tokens
            ):
                raise ValueError("paired split-native geometry differs")
            zero_source_rows += 1
        elif arm == "no_context":
            if (
                source_tokens != 0
                or row.get("prefix_cache_tokens") != 0
                or row.get("first_result_cache_tokens")
                != row.get("target_input_tokens")
            ):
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
        if (
            not path.resolve().is_relative_to(directory.resolve())
            or not path.is_file()
            or digest(path) != expected
        ):
            raise ValueError("immutable source file differs: " + name)
    return digest(manifest_path)


def verify_audit_source(root: Path) -> dict[str, Any]:
    directory = Path(__file__).resolve().parent
    if directory != root / AUDIT_SOURCE:
        raise ValueError("unexpected record-order completed-audit source directory")
    manifest_sha = verify_manifest(directory, AUDIT_FILES)
    return {
        "source_version": AUDIT_SOURCE,
        "source_manifest_sha256": manifest_sha,
        "audit_source_sha256": read(directory / "deployment-manifest.json")["files"],
    }


def production_teacher_forcing_packer(root: Path) -> tuple[Any, str]:
    directory = root / "src-v10"
    if verify_manifest(directory, set()) != PRODUCTION_MANIFEST_SHA256:
        raise ValueError("frozen production packer manifest differs")
    path = (
        directory / "research/router/research/real_kv_transfer/cross_family_training.py"
    )
    spec = importlib.util.spec_from_file_location(
        "record_order_audit_frozen_teacher_forcing", path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import frozen production teacher-forcing packer")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.pack_teacher_forcing, digest(path)


def verify_teacher_forcing_pair(
    packer: Any,
    tokenizer: Any,
    case: dict[str, Any],
    suffix: list[int],
    answer: list[int],
    wrong_answer: list[int],
    eos: int,
) -> None:
    """Check both factual contexts against the actual production CPU packer."""
    import torch

    if (
        not suffix
        or len(answer) != 1
        or len(wrong_answer) != 1
        or suffix + answer
        != list(
            tokenizer.encode(case["suffix"] + case["answer"], add_special_tokens=False)
        )
        or suffix + wrong_answer
        != list(
            tokenizer.encode(
                case["suffix"] + case["wrong_answer"], add_special_tokens=False
            )
        )
    ):
        raise ValueError("teacher-forcing original/wrong-answer boundary differs")
    packed = packer(
        tokenizer, [case, {**case, "answer": case["wrong_answer"]}], "cpu", eos
    )
    expected = {
        "input_ids": torch.tensor(
            [suffix + answer, suffix + wrong_answer], dtype=torch.long
        ),
        "attention_mask": torch.ones((2, len(suffix) + 1), dtype=torch.long),
        "labels": torch.tensor(
            [
                [-100] * (len(suffix) - 1) + answer + [eos],
                [-100] * (len(suffix) - 1) + wrong_answer + [eos],
            ],
            dtype=torch.long,
        ),
    }
    if not isinstance(packed, dict) or set(packed) != set(expected):
        raise ValueError("production teacher-forcing fields differ")
    for name, target in expected.items():
        actual = packed[name]
        if (
            not isinstance(actual, torch.Tensor)
            or actual.device.type != "cpu"
            or actual.dtype != torch.long
            or not torch.equal(actual, target)
        ):
            raise ValueError(
                "production teacher-forcing answer/EOS supervision differs: " + name
            )


def verify_runtime_recovery(root: Path) -> dict[str, Any]:
    """Rehash preserved CPU preflight failure receipts without opening prior data."""
    expected = RUNTIME_RECOVERY
    for name, expected_sha in expected["artifact_sha256"].items():
        if digest(root / name) != expected_sha:
            raise ValueError("runtime recovery receipt hash differs: " + name)
    previous = expected["predecessor_campaign"]
    deployment = read(root / f"{previous}-deployment.json")
    reserved = read(root / f"{previous}-preflight-reserved.json")
    failed = read(root / f"{previous}-preflight-FAILED.json")
    if (
        deployment.get("status") != "deployed"
        or deployment.get("source_manifest_sha256")
        != expected["predecessor_source_manifest_sha256"]
        or reserved.get("status") != "preflight_reserved"
        or failed.get("status") != "failed"
        or failed.get("error") != expected["failure_error"]
        or any(
            item.get("campaign") != previous
            or item.get("phase") != "preflight"
            or item.get("deployment_receipt_sha256")
            != expected["artifact_sha256"][f"{previous}-deployment.json"]
            or item.get("source_bindings", {}).get("evaluation_source_manifest_sha256")
            != expected["predecessor_source_manifest_sha256"]
            for item in (reserved, failed)
        )
        or any(
            reserved.get(key) != failed.get(key)
            for key in ("pid", "lock_inode", "started")
        )
    ):
        raise ValueError("runtime recovery failed-preflight lineage differs")
    forbidden = [root / previous, root / f"{previous}-preflight.json"]
    for stage in ("development", "final"):
        forbidden.extend(
            root / f"{previous}-{stage}{suffix}"
            for suffix in (
                "-launch-reserved.json",
                "-launch.json",
                "-launch-FAILED.json",
                "-supervisor.log",
                "-supervisor.json",
                "-FAILED.json",
                ".log",
                "-exit.json",
            )
        )
    if any(path.exists() for path in forbidden):
        raise ValueError(
            "runtime recovery requires v1 evaluation never to have started"
        )
    return json.loads(json.dumps(expected))


def require_runtime_recovery(proof: Any, expected: dict[str, Any]) -> None:
    if not isinstance(proof, dict) or hash_json(proof) != hash_json(expected):
        raise ValueError("runtime recovery proof differs")


def verify_training_with_evaluator(root: Path) -> dict[str, Any]:
    require_evaluation_pin()
    runtime_recovery = verify_runtime_recovery(root)
    evaluation_source = root / "record-order-evaluation-src-v2"
    training_source = root / "record-order-src-v1"
    evaluation_manifest = verify_manifest(
        evaluation_source,
        {
            "evaluate_record_order_v2.py",
            "supervise_record_order_evaluation_v2.py",
        },
    )
    training_manifest = verify_manifest(
        training_source,
        {
            "train_record_order_v1.py",
            "record_order_objective_v1.py",
            "neighbor_margin_objective_v1.py",
            "supervise_record_order_v1.py",
            "audit_record_order_preparation_v1.py",
            "policy.json",
            "independent-development-validation-lower-lr-v2.json",
            "dev-next-iteration-analysis-v12.md",
        },
    )
    production_manifest = verify_manifest(root / "src-v10", set())
    if (
        evaluation_manifest != EVALUATION_MANIFEST_SHA256
        or training_manifest != TRAINING_MANIFEST_SHA256
        or production_manifest != PRODUCTION_MANIFEST_SHA256
    ):
        raise ValueError("frozen record-order source manifest differs")
    evaluator_path = evaluation_source / "evaluate_record_order_v2.py"
    spec = importlib.util.spec_from_file_location(
        "record_order_evaluator_audited", evaluator_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import frozen record-order evaluator")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    supervisor_path = evaluation_source / "supervise_record_order_evaluation_v2.py"
    supervisor_spec = importlib.util.spec_from_file_location(
        "record_order_supervisor_audited", supervisor_path
    )
    if supervisor_spec is None or supervisor_spec.loader is None:
        raise RuntimeError("cannot import frozen record-order evaluation supervisor")
    supervisor = importlib.util.module_from_spec(supervisor_spec)
    supervisor_spec.loader.exec_module(supervisor)
    if (
        supervisor.ROOT != root
        or supervisor.SOURCE != evaluation_source
        or supervisor.TRAIN_SOURCE != training_source
        or supervisor.TRAIN_OUTPUT != root / TRAIN
        or supervisor.OUTPUT != root / EVALUATION
    ):
        raise ValueError("record-order evaluation supervisor campaign differs")
    preparation = supervisor.verify_training_preparation(training_manifest)
    config, checkpoints, provenance = evaluator.verify_training(root)
    require_runtime_recovery(provenance.get("runtime_recovery"), runtime_recovery)
    completed_training = supervisor.verify_completed_training(evaluator)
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
        "runtime_recovery": runtime_recovery,
        "finite_frozen_checkpoint_state_verified": True,
        "candidate": config["candidate"],
        "training_preparation": preparation,
        "completed_training": completed_training,
    }


def bind_completed_supervisor_validation(
    admission: dict[str, Any], current: dict[str, Any]
) -> dict[str, Any]:
    receipt = admission["development_receipt"]
    recorded = receipt.get("verified_training")
    if not isinstance(recorded, dict):
        raise ValueError("development supervisor lacks verified training evidence")
    expected_receipt_hashes = {
        "evaluation_source_manifest_sha256": current[
            "evaluation_source_manifest_sha256"
        ],
        "training_source_manifest_sha256": current["training_source_manifest_sha256"],
        "production_source_manifest_sha256": current[
            "production_source_manifest_sha256"
        ],
        "evaluator_sha256": current["evaluator_sha256"],
    }
    if any(
        receipt.get(name) != value for name, value in expected_receipt_hashes.items()
    ):
        raise ValueError("development supervisor source/evaluator provenance differs")
    expected_training = current["completed_training"]
    if recorded != expected_training:
        raise ValueError("development supervisor verified-training evidence differs")
    train_done = current["returned_provenance"].get("train_done_sha256")
    if (
        not isinstance(train_done, str)
        or recorded.get("train_done_sha256") != train_done
    ):
        raise ValueError("development supervisor train-DONE evidence differs")
    return {
        **expected_receipt_hashes,
        "verified_training_sha256": hash_json(recorded),
        "development_supervisor_sha256": admission["development_receipt_sha256"],
        "training_preparation_sha256": hash_json(current["training_preparation"]),
    }


def terminal_evaluation(root: Path = ROOT) -> dict[str, Any]:
    require_evaluation_pin()
    evaluation = root / EVALUATION
    development_receipt_path = root / f"{EVALUATION}-development-supervisor.json"
    development = read(development_receipt_path)
    status = development.get("status")
    if status not in {
        "development_rejected",
        "development_complete_independent_audit_pending",
    }:
        raise ValueError("development GPU timing is not terminal")
    completed = development.get("completed")
    exit_path = root / f"{EVALUATION}-development-exit.json"
    if (
        not isinstance(completed, list)
        or len(completed) != 1
        or completed[0].get("stage") != "development"
        or read(exit_path) != completed[0]
        or completed[0].get("done_sha256")
        != digest(evaluation / "development/DONE.json")
        or development.get("phase") != "development"
        or development.get("campaign") != EVALUATION
        or development.get("source_version") != "record-order-evaluation-src-v2"
        or development.get("evaluation_source_manifest_sha256")
        != EVALUATION_MANIFEST_SHA256
    ):
        raise ValueError("development supervisor receipt differs")
    expected_exit = 2 if status == "development_rejected" else 0
    if completed[0].get("exit_code") != expected_exit:
        raise ValueError("development terminal exit differs")
    final_paths = [evaluation / "final"] + [
        root / f"{EVALUATION}-final{suffix}"
        for suffix in (
            "-supervisor.json",
            "-exit.json",
            "-FAILED.json",
            ".log",
            "-supervisor.log",
            "-launch.json",
            "-launch-reserved.json",
            "-launch-FAILED.json",
        )
    ]
    if any(path.exists() for path in final_paths):
        raise ValueError("development-only CPU audit refuses final artifacts")
    return {
        "evaluation": evaluation,
        "development_receipt": development,
        "development_receipt_sha256": digest(development_receipt_path),
        "development_exit_sha256": digest(exit_path),
        "status": status,
        "final_completed": False,
        "final_receipt_sha256": None,
    }


def tokenizer_audit(
    root: Path, admission: dict[str, Any], source: Any, target: Any
) -> dict[str, Any]:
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
        or any(
            not isinstance(value, str) or len(value) != 64 for value in excluded_values
        )
    ):
        raise ValueError("historical exclusion set differs")
    excluded_set = set(excluded_values)
    target_model = Path(config["target"])
    generation_path = target_model / "generation_config.json"
    generation = read(generation_path)
    eos = first_generation_eos(generation)
    packer, packer_sha256 = production_teacher_forcing_packer(root)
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
        wrong_answer = list(
            target.encode(case["wrong_answer"], add_special_tokens=False)
        )
        if (
            len(src) != len(wrong_src)
            or len(tgt) != len(wrong_tgt)
            or len(answer) != 1
            or len(wrong_answer) != 1
            or case.get("target_prefix_tokens") != len(tgt)
            or tgt + suffix
            != list(
                target.encode(case["prefix"] + case["suffix"], add_special_tokens=False)
            )
            or wrong_tgt + suffix
            != list(
                target.encode(
                    case["wrong_prefix"] + case["suffix"], add_special_tokens=False
                )
            )
            or suffix + answer
            != list(
                target.encode(case["suffix"] + case["answer"], add_special_tokens=False)
            )
            or suffix + wrong_answer
            != list(
                target.encode(
                    case["suffix"] + case["wrong_answer"], add_special_tokens=False
                )
            )
        ):
            raise ValueError("paired token geometry differs")
        verify_teacher_forcing_pair(
            packer, target, case, suffix, answer, wrong_answer, eos
        )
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
        rows.append(
            [
                case_id,
                original,
                wrong,
                token_hash(src),
                token_hash(wrong_src),
                token_hash(tgt),
                token_hash(wrong_tgt),
                token_hash(suffix),
                token_hash(answer + [eos]),
                token_hash(wrong_answer + [eos]),
                bucket,
            ]
        )
    if length_counts != Counter({length: 64 for length in LENGTHS}):
        raise ValueError("paired per-length counts differ")
    source_metadata = verify_stale_source_metadata_precedent(
        cases_path,
        source_case_ids,
        stored_source_lengths,
        actual_source_lengths,
        root / "campaign-v13-development-tokenizer-audit.json",
        parent_audit_path,
    )
    raw_geometry = verify_paired_raw_geometry(
        evaluation / "development/paired-rows.jsonl",
        source_by_case,
        target_by_case,
        suffix_by_case,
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
    if not isinstance(data_hashes["data/final.json"], str) or any(
        inherited.get(name) != value for name, value in data_hashes.items()
    ):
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
    public_path, staging_path = (
        root / "public-model-manifest.json",
        root / "staging-DONE.json",
    )
    public = read(public_path)
    if read(staging_path).get("models") != public:
        raise ValueError("staged model bindings differ")
    model_hashes = {}
    for role, model, tokenizer in (
        ("source", Path(config["source"]), source),
        ("target", Path(config["target"]), target),
    ):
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
        model_hashes[role] = {
            "path": str(model),
            "files_sha256": files,
            "tokenizer_class": type(tokenizer).__name__,
        }
    return {
        "schema_version": "scale72-record-order-development-tokenizer-audit/v2",
        "validation_passed": True,
        "cpu_only": True,
        "campaign": EVALUATION,
        "case_count": len(cases),
        "questions_checked": len(cases),
        "unique_factual_identities": len(identities),
        **ancestry,
        "case_geometry_sha256": hash_json(rows),
        "identity_set_sha256": hash_json(sorted(identities)),
        "length_counts": {
            str(key): value for key, value in sorted(length_counts.items())
        },
        "source_token_ranges": {
            str(key): [min(value), max(value)] for key, value in source_lengths.items()
        },
        "target_token_ranges": {
            str(key): [min(value), max(value)] for key, value in target_lengths.items()
        },
        "answer_and_eos_supervision_checked": True,
        "wrong_answer_suffix_boundary_checked": True,
        "production_teacher_forcing_supervision_checked": True,
        "production_teacher_forcing_answer_eos_pairs_checked": 2 * len(cases),
        "production_teacher_forcing_packer_sha256": packer_sha256,
        **source_metadata,
        **raw_geometry,
        "supervised_eos_id": eos,
        "supervised_eos_generation_config_sha256": digest(generation_path),
        "supervised_eos_source": "target generation_config.json first eos_token_id",
        "historical_exclusions": len(excluded_values),
        "excluded_identities_sha256": digest(excluded_path),
        "frozen_evaluation_data_sha256": data_hashes,
        "config_sha256": digest(config_path),
        "adoption_sha256": digest(adoption_path),
        "preparation_token_audit_sha256": digest(preparation_path),
        "public_model_manifest_sha256": digest(public_path),
        "staging_done_sha256": digest(staging_path),
        "models": model_hashes,
        "dataset_text_or_token_arrays_emitted": False,
        "final_data_bytes_read": False,
        "final_data_bound_via_preparation_audit": True,
        "inherited_token_geometry_policy": {
            "schema_version": "scale72-record-order-token-geometry-policy/v2",
            "source_version": "completed-record-order-audit-src-v2",
            "original_v1_failed_condition": "case_source_token_count",
            "stale_metadata_case_count": len(cases),
            "frozen_paired_case_bytes_changed": False,
            "actual_source_geometry_recomputed": True,
            "actual_paired_raw_geometry_bound": True,
        },
    }


def require_evaluation_pin() -> None:
    if (
        not isinstance(EVALUATION_MANIFEST_SHA256, str)
        or re.fullmatch(r"[0-9a-f]{64}", EVALUATION_MANIFEST_SHA256) is None
    ):
        raise ValueError("frozen evaluation manifest pin is unresolved")


def verify_record_order_preparation(
    root: Path, config: dict[str, Any]
) -> dict[str, Any]:
    """Rehash private arrays in place and independently recount their aggregate geometry."""
    train = root / TRAIN
    prepared_path, audit_path = (
        train / "prepare/DONE.json",
        train / "prepare/independent-audit.json",
    )
    prepared, audit = read(prepared_path), read(audit_path)
    policy = read(root / "record-order-src-v1/policy.json")
    paths = {
        "record_order_augmentations_sha256": train
        / "prepare/record-order-augmentations.json",
        "record_order_augmentation_audit_sha256": train
        / "prepare/record-order-augmentation-audit.json",
        "neighbor_negatives_sha256": train / "prepare/neighbor-negatives.json",
        "neighbor_negative_audit_sha256": train
        / "prepare/neighbor-negative-audit.json",
    }
    hashes = {field: digest(path) for field, path in paths.items()}
    schedule_path = train / "prepare/schedule.json"
    schedule_hash = digest(schedule_path)
    policy_hash = hash_json(policy["augmentation"])
    if (
        config.get("schema_version") != "scale72-record-order/v1"
        or config.get("augmentation") != policy.get("augmentation")
        or prepared.get("augmentation") != policy.get("augmentation")
        or audit.get("validation_passed") is not True
        or audit.get("cpu_only") is not True
        or audit.get("cuda_initialized") is not False
        or audit.get("prepare_done_sha256") != digest(prepared_path)
        or audit.get("augmentation_policy_sha256") != policy_hash
        or any(
            record.get(field) != value
            for record in (config, prepared, audit)
            for field, value in hashes.items()
        )
        or any(
            record.get("config_sha256") != digest(train / "config.json")
            for record in (prepared, audit)
        )
        or any(
            record.get("schedule_sha256") != schedule_hash
            for record in (prepared, audit)
        )
        or schedule_hash != policy.get("neighbor_margin_schedule_sha256")
    ):
        raise ValueError("record-order private-array preparation bindings differ")
    schedule = read(schedule_path)
    records = read(paths["record_order_augmentations_sha256"])
    negatives = read(paths["neighbor_negatives_sha256"])
    aggregate = read(paths["record_order_augmentation_audit_sha256"])
    negative = read(paths["neighbor_negative_audit_sha256"])
    context_order = [
        "original",
        "counterfactual",
        "permuted",
        "permuted_counterfactual",
    ]
    if (
        not isinstance(schedule, list)
        or not isinstance(records, list)
        or not isinstance(negatives, list)
        or len(schedule) != 128
        or len(records) != 128
        or len(negatives) != 512
        or [row.get("update") for row in records] != list(range(1, 129))
        or [row.get("update") for row in schedule] != list(range(1, 129))
    ):
        raise ValueError("record-order private-array coverage differs")
    for item, record in zip(schedule, records, strict=True):
        permutation, draws = record.get("permutation"), record.get("permutation_draws")
        base_hash = hashlib.sha256(item["base_id"].encode()).hexdigest()
        if (
            record.get("base_id_sha256") != base_hash
            or record.get("original_identity") != item["case"]["original_identity"]
            or record.get("wrong_identity") != item["case"]["wrong_identity"]
            or record.get("assigned_length") != item["assigned_length"]
            or record.get("context_order") != context_order
            or record.get("questions_per_context") != 8
            or record.get("supervised_tokens_per_context") != 16
            or not isinstance(permutation, list)
            or len(permutation) != 8
            or any(type(index) is not int for index in permutation)
            or sorted(permutation) != list(range(8))
            or any(index == original for index, original in enumerate(permutation))
            or any(
                right == left + 1 for left, right in zip(permutation, permutation[1:])
            )
            or type(draws) is not int
            or not 1 <= draws <= 100000
            or record.get("permutation_sha256") != hash_json(permutation)
        ):
            raise ValueError("record-order private permutation geometry differs")
        for field, original in (
            ("source_tokens", item["case"]["source_tokens"]),
            ("target_tokens", item["case"]["target_prefix_tokens"]),
        ):
            values = record.get(field)
            if (
                not isinstance(values, list)
                or len(values) != 4
                or any(
                    type(value) is not int or value <= 0 or value != original
                    for value in values
                )
            ):
                raise ValueError("record-order private token geometry differs")
        offset = (item["update"] - 1) * 4
        for context, row in zip(
            context_order, negatives[offset : offset + 4], strict=True
        ):
            if (
                row.get("update") != item["update"]
                or row.get("base_id_sha256") != base_hash
                or row.get("context") != context
                or type(row.get("eligible_count")) is not int
                or not 1 <= row["eligible_count"] <= 7
                or type(row.get("skipped_first_count")) is not int
                or row["skipped_first_count"] != 1
                or type(row.get("skipped_same_color_count")) is not int
                or row["skipped_same_color_count"] != 7 - row["eligible_count"]
            ):
                raise ValueError("record-order private negative geometry differs")
    counts = {
        "updates": 128,
        "total_contexts": 512,
        "questions": 4096,
        "supervised_tokens": 8192,
        "unique_base_ids": len({row["base_id_sha256"] for row in records}),
        "unique_factual_identities": len(
            {
                row[key]
                for row in records
                for key in ("original_identity", "wrong_identity")
            }
        ),
    }
    augmentation_claims = {
        **counts,
        "schema_version": "scale72-record-order-augmentation-audit/v1",
        "cpu_only": True,
        "augmentation_seed": 202610052,
        "records_per_context": 8,
        "fixed_positions": 0,
        "preserved_directed_adjacencies": 0,
        "non_fact_bytes_preserved": True,
        "qa_mapping_preserved": True,
        "source_target_token_geometry_preserved": True,
        "permutation_draws": {
            "min": min(row["permutation_draws"] for row in records),
            "max": max(row["permutation_draws"] for row in records),
        },
        "augmentation_records_sha256": hash_json(records),
        "record_order_augmentations_sha256": hashes[
            "record_order_augmentations_sha256"
        ],
        "development_or_final_text_used": False,
        "captures_persisted": False,
    }
    negative_claims = {
        "total_contexts": 512,
        "updates": 128,
        "context_counts": {name: 128 for name in context_order},
        "eligible_pairs": sum(row["eligible_count"] for row in negatives),
        "skipped_first": 512,
        "skipped_same_color": sum(row["skipped_same_color_count"] for row in negatives),
        "min_eligible_per_context": min(row["eligible_count"] for row in negatives),
        "max_eligible_per_context": max(row["eligible_count"] for row in negatives),
        "contexts_without_eligible_pairs": 0,
        "distinct_string_token_collisions": 0,
        "negative_records_sha256": hash_json(negatives),
        "neighbor_negatives_sha256": hashes["neighbor_negatives_sha256"],
        "cpu_only": True,
        "development_or_final_text_used": False,
        "schema_version": "scale72-neighbor-margin-negative-audit/v1",
    }
    if (
        counts["unique_base_ids"] != 128
        or counts["unique_factual_identities"] != 256
        or any(
            aggregate.get(key) != value or type(aggregate.get(key)) is not type(value)
            for key, value in augmentation_claims.items()
        )
        or any(
            negative.get(key) != value or type(negative.get(key)) is not type(value)
            for key, value in negative_claims.items()
        )
        or audit.get("augmentation_records_sha256") != hash_json(records)
        or audit.get("negative_records_sha256") != hash_json(negatives)
    ):
        raise ValueError("record-order private-array aggregates differ")
    return {
        "schema_version": "scale72-record-order-augmentation-rehash/v1",
        "validation_passed": True,
        "cpu_only": True,
        "private_arrays_rehashed_on_original_host": True,
        "private_arrays_transferred": False,
        "private_arrays_emitted": False,
        "final_data_bytes_read": False,
        **hashes,
        "schedule_sha256": schedule_hash,
        "augmentation_policy_sha256": policy_hash,
        "config_sha256": digest(train / "config.json"),
        "prepare_done_sha256": digest(prepared_path),
        "preparation_audit_sha256": digest(audit_path),
        **counts,
        "context_order": context_order,
        "permutations_checked": 128,
        "fixed_positions": 0,
        "preserved_directed_adjacencies": 0,
        "augmentation_records_sha256": hash_json(records),
        "negative_records_sha256": hash_json(negatives),
    }


def run_completed_audits(
    root: Path,
    admission: dict[str, Any],
    source_binding: dict[str, Any],
    reservation: Path,
) -> dict[str, Any]:
    evaluation = admission["evaluation"]
    audit_dir = evaluation / "audits-v2"
    token_output = audit_dir / "development-tokenizer-audit.json"
    hash_output = audit_dir / "checkpoint-hash-validation.json"
    receipt_output = audit_dir / "completed-cpu-audits.json"
    train = root / TRAIN
    config = read(train / "config.json")
    augmentation_validation = verify_record_order_preparation(root, config)
    runtime_recovery = verify_runtime_recovery(root)
    require_runtime_recovery(
        read(evaluation / "provenance.json").get("runtime_recovery"), runtime_recovery
    )
    neighbor_negatives = train / "prepare/neighbor-negatives.json"
    neighbor_negative_audit = train / "prepare/neighbor-negative-audit.json"
    if (
        config.get("schema_version") != "scale72-record-order/v1"
        or config.get("neighbor_negatives_sha256") != digest(neighbor_negatives)
        or config.get("neighbor_negative_audit_sha256")
        != digest(neighbor_negative_audit)
        or read(neighbor_negative_audit).get("contexts_without_eligible_pairs") != 0
        or read(neighbor_negative_audit).get("distinct_string_token_collisions") != 0
    ):
        raise ValueError("record-order negative preparation binding differs")
    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]
    import torch

    if torch.cuda.is_initialized():
        raise RuntimeError("CPU audits initialized CUDA")
    source = AutoTokenizer.from_pretrained(config["source"], local_files_only=True)
    target = AutoTokenizer.from_pretrained(config["target"], local_files_only=True)
    evaluator_validation = verify_training_with_evaluator(root)
    require_runtime_recovery(
        evaluator_validation.get("runtime_recovery"), runtime_recovery
    )
    supervisor_validation = bind_completed_supervisor_validation(
        admission, evaluator_validation
    )
    if torch.cuda.is_initialized():
        raise RuntimeError("evaluator CPU training verification initialized CUDA")
    token_result = tokenizer_audit(root, admission, source, target)
    token_result["record_order_training_preparation"] = evaluator_validation[
        "training_preparation"
    ]
    token_result["record_order_augmentation_validation"] = augmentation_validation
    token_result["runtime_recovery"] = runtime_recovery
    token_result.update(source_binding, attempt_reservation_sha256=digest(reservation))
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
        checkpoints.append(
            {"file": name, "sha256": actual, "bytes": path.stat().st_size}
        )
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
        "schema_version": "scale72-record-order-checkpoint-hash-validation/v2",
        "validation_passed": True,
        "cpu_only": True,
        "campaign": EVALUATION,
        "checkpoint_payloads_rehashed_on_original_host": True,
        "checkpoint_payloads_transferred": False,
        "checkpoint_count": len(checkpoints),
        "train_done_sha256": digest(done_path),
        "checkpoints": checkpoints,
        "selection_sha256": digest(selection_path),
        "selected_step": selection["step"],
        "selected_checkpoint_file": selected.name,
        "selected_checkpoint_sha256": selection["checkpoint_sha256"],
        "selection": {
            "step": selection["step"],
            "file": selected.name,
            "sha256": selection["checkpoint_sha256"],
        },
        "evaluator_training_validation": evaluator_validation,
        "completed_supervisor_validation": supervisor_validation,
        "record_order_augmentation_validation": augmentation_validation,
        "runtime_recovery": runtime_recovery,
        **source_binding,
        "attempt_reservation_sha256": digest(reservation),
    }
    write(hash_output, checkpoint_result)
    development = evaluation / "development"
    receipt = {
        "schema_version": "scale72-record-order-completed-cpu-audits/v2",
        "validation_passed": True,
        "cpu_only": True,
        "campaign": EVALUATION,
        "supervisor_status_at_start": admission["status"],
        "time": time.time(),
        "tokenizer_audit_sha256": digest(token_output),
        "checkpoint_hash_audit_sha256": digest(hash_output),
        "development_supervisor_sha256": admission["development_receipt_sha256"],
        "development_exit_sha256": admission["development_exit_sha256"],
        "development_done_sha256": digest(development / "DONE.json"),
        "selection_sha256": digest(selection_path),
        "provenance_sha256": digest(evaluation / "provenance.json"),
        "training_supervisor_sha256": digest(root / f"{TRAIN}-supervisor.json"),
        "preparation_audit_sha256": digest(train / "prepare/independent-audit.json"),
        "neighbor_negatives_sha256": digest(neighbor_negatives),
        "neighbor_negative_audit_sha256": digest(neighbor_negative_audit),
        "objective_policy_sha256": hash_json(config["objective_policy"]),
        "augmentation_policy_sha256": hash_json(config["augmentation"]),
        "record_order_augmentations_sha256": augmentation_validation[
            "record_order_augmentations_sha256"
        ],
        "record_order_augmentation_audit_sha256": augmentation_validation[
            "record_order_augmentation_audit_sha256"
        ],
        "record_order_augmentation_validation": augmentation_validation,
        "runtime_recovery": runtime_recovery,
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
        "finite_frozen_checkpoint_state_verified": True,
        "record_order_training_preparation": evaluator_validation[
            "training_preparation"
        ],
        "completed_supervisor_validation": supervisor_validation,
        "final_completed": admission["final_completed"],
        "final_data_bytes_read": False,
        "final_supervisor_sha256": admission["final_receipt_sha256"],
        "script_sha256": digest(Path(__file__)),
        "source_version": Path(__file__).resolve().parent.name,
        "legacy_root_level_audit_outputs_absent": True,
        "inherited_token_geometry_policy": token_result[
            "inherited_token_geometry_policy"
        ],
        "frozen_dataset_contents_transferred": False,
        "checkpoint_or_tensor_payloads_transferred": False,
    }
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU audits initialized CUDA")
    if (
        verify_audit_source(root) != source_binding
        or terminal_evaluation(root) != admission
    ):
        raise ValueError(
            "audit source or terminal development evidence changed during CPU audit"
        )
    if verify_record_order_preparation(root, config) != augmentation_validation:
        raise ValueError("record-order private preparation changed during CPU audit")
    if verify_runtime_recovery(root) != runtime_recovery:
        raise ValueError("runtime recovery changed during CPU audit")
    receipt.update(source_binding, attempt_reservation_sha256=digest(reservation))
    write(receipt_output, receipt)
    return receipt


def main() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU audits require CUDA_VISIBLE_DEVICES empty")
    lock = (ROOT / "h100-campaign.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    admission = terminal_evaluation(ROOT)
    source_binding = verify_audit_source(ROOT)
    evaluation = admission["evaluation"]
    audit_dir = evaluation / "audits-v2"
    reservation = audit_dir / "completed-cpu-audits-RESERVED.json"
    failure = audit_dir / "completed-cpu-audits-FAILED.json"
    forbidden = [
        evaluation / name
        for name in (
            "development-tokenizer-audit.json",
            "checkpoint-hash-validation-v1.json",
            "completed-cpu-audits.json",
            "generated-token-decode-audit-v1.json",
        )
    ] + [
        audit_dir / name
        for name in (
            "development-tokenizer-audit.json",
            "checkpoint-hash-validation.json",
            "completed-cpu-audits.json",
            "completed-cpu-audits-RESERVED.json",
            "completed-cpu-audits-FAILED.json",
        )
    ]
    if any(path.exists() for path in forbidden):
        raise FileExistsError(
            "completed CPU audit already attempted; preserve all evidence"
        )
    started = {
        "schema_version": "scale72-record-order-cpu-audit-attempt/v2",
        "status": "reserved",
        "campaign": EVALUATION,
        "cpu_only": True,
        "pid": os.getpid(),
        "started": time.time(),
        **source_binding,
        "development_supervisor_sha256": admission["development_receipt_sha256"],
        "lock_inode": os.fstat(lock.fileno()).st_ino,
    }
    write(reservation, started)
    try:
        run_completed_audits(ROOT, admission, source_binding, reservation)
        print(
            json.dumps(
                {
                    "validation_passed": True,
                    "sha256": digest(audit_dir / "completed-cpu-audits.json"),
                }
            )
        )
    except BaseException as exc:
        write(
            failure,
            {
                **started,
                "status": "failed",
                "finished": time.time(),
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    main()
