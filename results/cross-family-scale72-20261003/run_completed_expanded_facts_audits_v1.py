"""CPU-only token/provenance and checkpoint audit for expanded-facts evaluation."""

from __future__ import annotations
from collections import Counter
import fcntl
import argparse
from contextlib import contextmanager
import random
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import time
import sys
from typing import Any, Iterator

sys.dont_write_bytecode = True
ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
TRAIN = "expanded-facts-v1"
EVALUATION = "expanded-facts-evaluation-v1"
AUDIT_SOURCE = "completed-expanded-facts-audit-src-v1"
AUDIT_FILES = {
    "run_completed_expanded_facts_audits_v1.py",
    "run_completed_expanded_facts_decode_audit_v1.py",
}
TRAINING_MANIFEST_SHA256 = (
    "2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d"
)
TRAINING_POLICY_SHA256 = (
    "88a831a77866a538a1b5e6a242cf7ad0016e8c0984e44669773478a23a99ff03"
)
PREPARER_SHA256 = "526936d386d01ef6175d7aa78d07c9fb34d55e08208dc56070e7703f8ad32c7d"
PREPARATION_AUDITOR_SHA256 = (
    "f17508eeb65d3d6c99a9c55afcae1e5c8a0e16758dc08ff8bd227d8fdea79b2c"
)
MACHINE_SHA256 = "02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251"
EVALUATION_MANIFEST_SHA256: str | None = (
    "d9a79e658128c45d30eb6d66d928b7465dd17eb163ea62a422ffa983e26d2128"
)
EVALUATOR_SHA256: str | None = (
    "eb7d24f62c372b61dca9267aa5aeaa068c2746225474bb791b0e0b3b94c523a2"
)
EVALUATION_SUPERVISOR_SHA256: str | None = (
    "b5e52683191d912384219a88bb2fd6163e84c1ce7a4098981fda4747f060caa8"
)
CONFIG_SHA256: str | None = (
    "8500fad33f853f4480bc009a8cc34079d3a4e6c0e16cd2e21f9bb7d9abfcf1dd"
)
TRAIN_DONE_SHA256: str | None = (
    "67788263f74a529f0074b7763c1c5d168695da89095c649603ecdaaf020da524"
)
CHECKPOINT_SHA256: dict[str, str | None] = {
    "step-00000.pt": "98c81b9346a094b091bb262bd2dbfbd2eb8d124d13dfe983893945f1a1b4e21c",
    "step-00128.pt": "9027ed70c790ab3ac624c08c50b1fe8e39f3ab7c1af7e66c8cf6d2aaa77f52fe",
    "step-00256.pt": "315091c912b3af01d31628e1baa330a04890409d7b91c47758c3f2c3c53f3fd3",
    "step-00384.pt": "d6f03bba085f611f434e4fabfee25946bb2c44c0934d564bfca98c3b195922f8",
    "step-00512.pt": "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2",
}
TRAINING_PROOF_SHA256: dict[str, str | None] = {
    "training-identity-registry-v1/DONE.json": "8be4c834cb8673314864dc25d866c0c4dfb070545639c28b2825ce2d158318bf",
    "expanded-facts-v1/prepare/DONE.json": "74b0b54341003c9663d697bbd6b5e2526aa9edf6b7baef784f49873557c89581",
    "expanded-facts-v1/prepare/independent-audit.json": "732dc13731405c1d97351c24e56ca963d6c430505f8f3c70be9ea4b526d26195",
    "expanded-facts-v1/smoke/DONE.json": "224674027ccabeb652101604354b8e64623667eb8d234dcbd0583b3f53638722",
    "expanded-facts-v1-supervisor.json": "71c3edabebf98ef0cdebcf97f7fec282112796717ff9be578063df1836fa5845",
    "expanded-facts-v1-registry-exit.json": "ecfb6d2f37ab91269f2f3a20cd445b4f2abefc8b2ba635b40072e6a4b3c129d0",
    "expanded-facts-v1-prepare-exit.json": "b0def0fde10ef3665572d107c4bdd6982cf0def66755f6f8d34a9b8173dd34c7",
    "expanded-facts-v1-audit-exit.json": "07df5f42d0bd12bc01aec9106caf6f2359a1a6fed8b23e706a5dc33e81f48589",
    "expanded-facts-v1-smoke-exit.json": "80b4bfa2095234f930cba4f6696f789d67d3b5c5d7a546cecd072bb87c435893",
    "expanded-facts-v1-train-exit.json": "edfce4c8cb4482c4dbe7c5f94934ed3416bdf6269d856a1db358cc51cf83cd22",
}
DEVELOPMENT_SHA256: dict[str, str | None] = {
    "expanded-facts-evaluation-v1-development-supervisor.json": "21c1506f71e06a48165fa83c2ceb52c4120942e404e7a7b75ae8ecf5d22709d0",
    "expanded-facts-evaluation-v1-development-exit.json": "30badf977702e1bd125bb7c4170a0c95a83e163b7c6d8863d184feeb4843a6db",
    "expanded-facts-evaluation-v1/development/DONE.json": "3be3637a2eb3cd58cba5aeebf5874bd6c24f20adeee12a2151e9d566b5726f65",
    "expanded-facts-evaluation-v1/development/paired-rows.jsonl": "5b01d6d9a85cb90e52787377496158714b6cfb8fb26b94f24cb7d505141bff37",
    "expanded-facts-evaluation-v1/provenance.json": "8ec5f9d5211a8127bf3de3a1fd53386d458560cd2d8e5f6a22f53f83f62ae1af",
}
TRAINING_FILES = {
    "prepare_expanded_facts_v1.py",
    "build_expanded_facts_policy_v1.py",
    "build_training_identity_registry_v1.py",
    "audit_expanded_facts_preparation_v1.py",
    "train_expanded_facts_v1.py",
    "supervise_expanded_facts_v1.py",
    "policy.json",
    "dev-next-iteration-analysis-v15.md",
    "independent-early-layer-validation.json",
}
ARTIFACTS = {
    "schedule_sha256": "schedule.json",
    "additions_sha256": "additions.json",
    "record_order_augmentations_sha256": "record-order-augmentations.json",
    "record_order_augmentation_audit_sha256": "record-order-augmentation-audit.json",
    "hardest_color_negatives_sha256": "hardest-color-negatives.json",
    "hardest_color_negative_audit_sha256": "hardest-color-negative-audit.json",
}
CONTEXT_ORDER = ["original", "counterfactual", "permuted", "permuted_counterfactual"]
COUNTS = {
    "schedule_rows": 512,
    "unique_base_ids": 512,
    "unique_factual_identities": 1024,
    "retained_bases": 128,
    "added_bases": 384,
    "contexts_per_update": 4,
    "questions_per_update": 32,
    "supervised_tokens_per_update": 64,
    "total_contexts": 2048,
    "total_questions": 16384,
    "total_supervised_tokens": 32768,
    "assigned_length_counts": {str(length): 128 for length in (1024, 2048, 4096, 8192)},
}
PRODUCTION_MANIFEST_SHA256 = (
    "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6"
)

STEPS = (0, 128, 256, 384, 512)
LENGTHS = (1024, 2048, 4096, 8192)
SOURCE_CONTEXT_ARMS = {"dense", "sparse", "wrong_source", "source_zero", "target_zero"}
NATIVE_CONTEXT_ARMS = {"native", "wrong_native"}
FACT = re.compile("The (\\w+) box is (\\w+)\\.")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def hash_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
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
    if not len(case_ids) == len(stored) == len(actual):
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
        or (parent_audit.get("cpu_only") is not True)
        or (parent_audit.get("case_count") != len(case_ids))
        or (parent_audit.get("cases_sha256") != digest(cases_path))
        or (parent_audit.get("stale_case_source_metadata_ids") != stale)
    ):
        raise ValueError("stale source metadata differs from successful V13 CPU audit")
    return {
        "stale_case_source_metadata_count": len(stale),
        "stale_case_source_metadata_ids_sha256": hash_json(stale),
        "parent_post_timing_tokenizer_audit_sha256": parent_audit_sha,
        "source_metadata_policy": "Actual source tokens and hashes are recomputed; known stale serialized source_tokens are retained as immutable V13 evidence and matched to its successful CPU audit.",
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
        case_id, arm = (row.get("case"), row.get("arm"))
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
            path.resolve() != path
            or directory.resolve() != directory
            or Path(name).is_absolute()
            or ".." in Path(name).parts
            or not path.is_file()
            or digest(path) != expected
        ):
            raise ValueError("immutable source file differs: " + name)
    return digest(manifest_path)


def verify_audit_source(root: Path) -> dict[str, Any]:
    directory = Path(__file__).resolve().parent
    if directory != root / AUDIT_SOURCE:
        raise ValueError("unexpected expanded completed-audit source directory")
    manifest_sha = verify_manifest(directory, AUDIT_FILES)
    require(
        set(path.name for path in directory.iterdir())
        == AUDIT_FILES | {"deployment-manifest.json"},
        "completed audit source inventory differs",
    )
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
    return (module.pack_teacher_forcing, digest(path))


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
        or (
            suffix + answer
            != list(
                tokenizer.encode(
                    case["suffix"] + case["answer"], add_special_tokens=False
                )
            )
        )
        or (
            suffix + wrong_answer
            != list(
                tokenizer.encode(
                    case["suffix"] + case["wrong_answer"], add_special_tokens=False
                )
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
            or (not torch.equal(actual, target))
        ):
            raise ValueError(
                "production teacher-forcing answer/EOS supervision differs: " + name
            )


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
        (receipt.get(name) != value for name, value in expected_receipt_hashes.items())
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
    verify_completed_pins(root)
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
        or (read(exit_path) != completed[0])
        or (
            completed[0].get("done_sha256")
            != digest(evaluation / "development/DONE.json")
        )
        or (development.get("phase") != "development")
        or (development.get("campaign") != EVALUATION)
        or (development.get("source_version") != "expanded-facts-evaluation-src-v1")
        or (
            development.get("evaluation_source_manifest_sha256")
            != EVALUATION_MANIFEST_SHA256
        )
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
    if any((path.exists() for path in final_paths)):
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
    config, parent_config = (read(config_path), read(parent / "config.json"))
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
            (
                not isinstance(value, str) or len(value) != 64
                for value in excluded_values
            )
        )
    ):
        raise ValueError("historical exclusion set differs")
    excluded_set = set(excluded_values)
    target_model = Path(config["target"])
    generation_path = target_model / "generation_config.json"
    generation = read(generation_path)
    eos = first_generation_eos(generation)
    packer, packer_sha256 = production_teacher_forcing_packer(root)
    rows, identities = ([], set())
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
        original, wrong = (identity(case["prefix"]), identity(case["wrong_prefix"]))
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
            or (len(wrong_answer) != 1)
            or (case.get("target_prefix_tokens") != len(tgt))
            or (
                tgt + suffix
                != list(
                    target.encode(
                        case["prefix"] + case["suffix"], add_special_tokens=False
                    )
                )
            )
            or (
                wrong_tgt + suffix
                != list(
                    target.encode(
                        case["wrong_prefix"] + case["suffix"], add_special_tokens=False
                    )
                )
            )
            or (
                suffix + answer
                != list(
                    target.encode(
                        case["suffix"] + case["answer"], add_special_tokens=False
                    )
                )
            )
            or (
                suffix + wrong_answer
                != list(
                    target.encode(
                        case["suffix"] + case["wrong_answer"], add_special_tokens=False
                    )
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
        "data/final.json": inherited.get("data/final.json"),
    }
    if not isinstance(data_hashes["data/final.json"], str) or any(
        (inherited.get(name) != value for name, value in data_hashes.items())
    ):
        raise ValueError("frozen evaluation data bindings differ")
    preparation_path = parent / "prepare/independent-tokenizer-audit.json"
    preparation = read(preparation_path)
    if (
        preparation.get("validation_passed") is not True
        or preparation.get("gpu_used") is not False
        or preparation.get("total_frozen_rows_checked") != 1104
        or (preparation.get("historical_exclusions") != len(excluded_values))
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
        "schema_version": "scale72-expanded-facts-development-tokenizer-audit/v1",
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
            "schema_version": "scale72-expanded-facts-token-geometry-policy/v1",
            "source_version": "completed-expanded-facts-audit-src-v1",
            "predecessor_tokenizer_audit_sha256": digest(
                root / "campaign-v13-development-tokenizer-audit.json"
            ),
            "stale_metadata_case_count": len(cases),
            "frozen_paired_case_bytes_changed": False,
            "actual_source_geometry_recomputed": True,
            "actual_paired_raw_geometry_bound": True,
        },
    }


def run_completed_audits(
    root: Path,
    admission: dict[str, Any],
    source_binding: dict[str, Any],
    reservation: Path,
) -> dict[str, Any]:
    require_cpu_admission(root)
    evaluation = admission["evaluation"]
    audit_dir = evaluation / "audits-v1"
    token_output = audit_dir / "development-tokenizer-audit.json"
    hash_output = audit_dir / "checkpoint-hash-validation.json"
    receipt_output = audit_dir / "completed-cpu-audits.json"
    train = root / TRAIN
    config = read(train / "config.json")
    augmentation_validation = verify_expanded_preparation(root, config)
    hardest_color_negatives = train / "prepare/hardest-color-negatives.json"
    hardest_color_negative_audit = train / "prepare/hardest-color-negative-audit.json"
    if (
        config.get("schema_version") != "scale72-expanded-facts/v1"
        or config.get("hardest_color_negatives_sha256")
        != digest(hardest_color_negatives)
        or config.get("hardest_color_negative_audit_sha256")
        != digest(hardest_color_negative_audit)
        or (
            read(hardest_color_negative_audit).get(
                "contexts_without_eligible_questions"
            )
            != 0
        )
        or (
            read(hardest_color_negative_audit).get("distinct_string_token_collisions")
            != 0
        )
    ):
        raise ValueError("expanded negative preparation binding differs")
    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]
    import torch

    if torch.cuda.is_initialized():
        raise RuntimeError("CPU audits initialized CUDA")
    source = AutoTokenizer.from_pretrained(config["source"], local_files_only=True)
    target = AutoTokenizer.from_pretrained(config["target"], local_files_only=True)
    evaluator_validation = verify_training_with_evaluator(root)
    supervisor_validation = bind_completed_supervisor_validation(
        admission, evaluator_validation
    )
    if torch.cuda.is_initialized():
        raise RuntimeError("evaluator CPU training verification initialized CUDA")
    token_result = tokenizer_audit(root, admission, source, target)
    token_result["expanded_facts_training_preparation"] = evaluator_validation[
        "training_preparation"
    ]
    token_result["expanded_training_preparation_validation"] = augmentation_validation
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
        or (digest(selected) != selection["checkpoint_sha256"])
    ):
        raise ValueError("selected candidate checkpoint differs")
    checkpoint_result = {
        "schema_version": "scale72-expanded-facts-checkpoint-hash-validation/v1",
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
        "expanded_training_preparation_validation": augmentation_validation,
        **source_binding,
        "attempt_reservation_sha256": digest(reservation),
    }
    write(hash_output, checkpoint_result)
    development = evaluation / "development"
    receipt = {
        "schema_version": "scale72-expanded-facts-completed-cpu-audits/v1",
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
        "hardest_color_negatives_sha256": digest(hardest_color_negatives),
        "hardest_color_negative_audit_sha256": digest(hardest_color_negative_audit),
        "objective_policy_sha256": hash_json(config["objective_policy"]),
        "augmentation_policy_sha256": hash_json(config["augmentation"]),
        "record_order_augmentations_sha256": augmentation_validation[
            "record_order_augmentations_sha256"
        ],
        "record_order_augmentation_audit_sha256": augmentation_validation[
            "record_order_augmentation_audit_sha256"
        ],
        "expanded_training_preparation_validation": augmentation_validation,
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
        "expanded_facts_training_preparation": evaluator_validation[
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
    if verify_expanded_preparation(root, config) != augmentation_validation:
        raise ValueError("expanded private preparation changed during CPU audit")
    require_cpu_admission(root)
    receipt.update(source_binding, attempt_reservation_sha256=digest(reservation))
    write(receipt_output, receipt)
    return receipt


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def exact(actual: Any, expected: Any, message: str) -> None:
    require(
        json.dumps(actual, sort_keys=True, allow_nan=False)
        == json.dumps(expected, sort_keys=True, allow_nan=False),
        message,
    )


def unresolved_pins() -> list[str]:
    pins = {
        "evaluation_manifest": EVALUATION_MANIFEST_SHA256,
        "evaluator": EVALUATOR_SHA256,
        "evaluation_supervisor": EVALUATION_SUPERVISOR_SHA256,
        "config": CONFIG_SHA256,
        "train_done": TRAIN_DONE_SHA256,
        **CHECKPOINT_SHA256,
        **TRAINING_PROOF_SHA256,
        **DEVELOPMENT_SHA256,
    }
    missing = [
        name
        for name, value in pins.items()
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
    ]
    expected_training = {
        "training-identity-registry-v1/DONE.json",
        f"{TRAIN}/prepare/DONE.json",
        f"{TRAIN}/prepare/independent-audit.json",
        f"{TRAIN}/smoke/DONE.json",
        f"{TRAIN}-supervisor.json",
        *{
            f"{TRAIN}-{stage}-exit.json"
            for stage in ("registry", "prepare", "audit", "smoke", "train")
        },
    }
    expected_development = {
        f"{EVALUATION}-development-supervisor.json",
        f"{EVALUATION}-development-exit.json",
        f"{EVALUATION}/development/DONE.json",
        f"{EVALUATION}/development/paired-rows.jsonl",
        f"{EVALUATION}/provenance.json",
    }
    if set(CHECKPOINT_SHA256) != {f"step-{step:05d}.pt" for step in STEPS}:
        missing.append("checkpoint_inventory")
    if (
        set(TRAINING_PROOF_SHA256) != expected_training
        or set(DEVELOPMENT_SHA256) != expected_development
    ):
        missing.append("terminal_pin_inventory")
    return sorted(missing)


def require_evaluation_pin() -> None:
    missing = unresolved_pins()
    require(
        not missing, "expanded completed audit pins unresolved: " + ", ".join(missing)
    )


def verify_completed_pins(root: Path) -> None:
    require_evaluation_pin()
    paths = {
        f"{TRAIN}/config.json": CONFIG_SHA256,
        f"{TRAIN}/train/DONE.json": TRAIN_DONE_SHA256,
        **TRAINING_PROOF_SHA256,
        **DEVELOPMENT_SHA256,
        **{
            f"{TRAIN}/train/checkpoints/{name}": value
            for name, value in CHECKPOINT_SHA256.items()
        },
    }
    for relative, wanted in paths.items():
        path = root / relative
        require(
            path.resolve() == path and digest(path) == wanted,
            "actual completed input pin differs: " + relative,
        )
    exact(
        read(root / TRAIN / "train/DONE.json").get("checkpoint_sha256"),
        CHECKPOINT_SHA256,
        "checkpoint map differs",
    )


def require_cpu_admission(root: Path) -> int:
    require(root == ROOT and root.resolve() == root, "canonical original host required")
    require(
        Path(sys.executable).absolute() == ROOT / "runtime-v2/bin/python",
        "pinned CPU interpreter required",
    )
    require(
        digest(Path("/etc/machine-id")) == MACHINE_SHA256,
        "original host identity differs",
    )
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU phase requires hidden CUDA"
    )
    torch = sys.modules.get("torch")
    require(
        torch is None or not torch.cuda.is_initialized(), "CPU phase initialized CUDA"
    )
    value = os.environ.get("EXPANDED_FACTS_LOCK_FD", "")
    require(value.isdecimal(), "inherited campaign lock required")
    descriptor = int(value)
    actual, expected = os.fstat(descriptor), (root / "h100-campaign.lock").stat()
    require(
        (actual.st_dev, actual.st_ino) == (expected.st_dev, expected.st_ino),
        "lock inode differs",
    )
    with (root / "h100-campaign.lock").open("a+") as probe:
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
            raise ValueError("campaign lock is not held")
    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return actual.st_ino


@contextmanager
def cpu_lock(root: Path) -> Iterator[int]:
    # Check pins before creating a lock file or any runtime output in this draft.
    require_evaluation_pin()
    require(root == ROOT and root.resolve() == root, "canonical original host required")
    prior = os.environ.get("EXPANDED_FACTS_LOCK_FD")
    if prior is not None:
        yield require_cpu_admission(root)
        require_cpu_admission(root)
        return
    with (root / "h100-campaign.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.environ["EXPANDED_FACTS_LOCK_FD"] = str(lock.fileno())
        try:
            yield require_cpu_admission(root)
            require_cpu_admission(root)
        finally:
            os.environ.pop("EXPANDED_FACTS_LOCK_FD", None)


def load_bound(path: Path, wanted: str | None, name: str) -> Any:
    require(
        path.resolve() == path and isinstance(wanted, str) and digest(path) == wanted,
        "bound source differs",
    )
    cached = sys.modules.get(name)
    if cached is not None:
        require(
            Path(getattr(cached, "__file__", "")).resolve() == path
            and Path(
                getattr(getattr(cached, "__spec__", None), "origin", "") or ""
            ).resolve()
            == path,
            "cached source origin differs",
        )
        return cached
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, "bound source loader missing")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(
        Path(module.__file__ or "").resolve() == path and digest(path) == wanted,
        "bound source origin changed",
    )
    return module


def expanded_preparer(root: Path) -> Any:
    directory = root / "expanded-facts-src-v1"
    require(
        verify_manifest(directory, TRAINING_FILES) == TRAINING_MANIFEST_SHA256,
        "expanded training manifest differs",
    )
    require(
        set(path.name for path in directory.iterdir())
        == TRAINING_FILES | {"deployment-manifest.json"},
        "expanded training directory inventory differs",
    )
    return load_bound(
        directory / "prepare_expanded_facts_v1.py",
        PREPARER_SHA256,
        "_expanded_postrun_preparer",
    )


def verify_training_with_evaluator(root: Path) -> dict[str, Any]:
    require_evaluation_pin()
    require_cpu_admission(root)
    verify_completed_pins(root)
    evaluation_source = root / "expanded-facts-evaluation-src-v1"
    training_source = root / "expanded-facts-src-v1"
    evaluation_manifest = verify_manifest(
        evaluation_source,
        {"evaluate_expanded_facts_v1.py", "supervise_expanded_facts_evaluation_v1.py"},
    )
    training_manifest = verify_manifest(training_source, TRAINING_FILES)
    production_manifest = verify_manifest(root / "src-v10", set())
    require(
        evaluation_manifest == EVALUATION_MANIFEST_SHA256
        and training_manifest == TRAINING_MANIFEST_SHA256
        and production_manifest == PRODUCTION_MANIFEST_SHA256,
        "immutable execution manifest differs",
    )
    evaluator_path = evaluation_source / "evaluate_expanded_facts_v1.py"
    evaluator = load_bound(
        evaluator_path, EVALUATOR_SHA256, "_expanded_postrun_evaluator"
    )
    supervisor = load_bound(
        evaluation_source / "supervise_expanded_facts_evaluation_v1.py",
        EVALUATION_SUPERVISOR_SHA256,
        "_expanded_postrun_supervisor",
    )
    require(
        supervisor.ROOT == root
        and supervisor.SOURCE == evaluation_source
        and supervisor.TRAIN_SOURCE == training_source
        and supervisor.TRAIN_OUTPUT == root / TRAIN
        and supervisor.OUTPUT == root / EVALUATION,
        "evaluation supervisor campaign differs",
    )
    exact(
        evaluator.TRAINING_CHECKPOINT_SHA256,
        CHECKPOINT_SHA256,
        "evaluator checkpoint pins differ",
    )
    exact(
        evaluator.TRAINING_PROOF_SHA256,
        TRAINING_PROOF_SHA256,
        "evaluator terminal pins differ",
    )
    require(
        evaluator.TRAINING_CONFIG_SHA256 == CONFIG_SHA256
        and evaluator.TRAINING_DONE_SHA256 == TRAIN_DONE_SHA256,
        "evaluator training pins differ",
    )
    preparation = supervisor.verify_training_preparation(training_manifest)
    config, checkpoints, provenance = evaluator.verify_training(root)
    completed = supervisor.verify_completed_training(evaluator)
    expected = [
        root / TRAIN / "train/checkpoints" / f"step-{step:05d}.pt" for step in STEPS
    ]
    require(
        checkpoints == expected
        and config.get("candidate") == TRAIN
        and config.get("updates") == 512,
        "verified expanded checkpoint set differs",
    )
    require_cpu_admission(root)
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
        "training_preparation": preparation,
        "completed_training": completed,
    }


def permutation_record(identity_sha: str) -> tuple[list[int], int]:
    require(
        isinstance(identity_sha, str)
        and re.fullmatch(r"[0-9a-f]{64}", identity_sha) is not None,
        "invalid permutation identity",
    )
    rng = random.Random(
        int.from_bytes(
            hashlib.sha256(
                f"record-order-v1:202610052:{identity_sha}".encode("ascii")
            ).digest(),
            "big",
        )
    )
    for draw in range(1, 100001):
        permutation = list(range(8))
        rng.shuffle(permutation)
        if all(slot != old for slot, old in enumerate(permutation)) and all(
            right != left + 1 for left, right in zip(permutation, permutation[1:])
        ):
            return permutation, draw
    raise ValueError("no permutation within frozen bound")


def permute(prefix: str, permutation: list[int]) -> str:
    spans = list(FACT.finditer(prefix))
    require(
        len(spans) == 8 and len({match.group(1) for match in spans}) == 8,
        "private fact-span geometry differs",
    )
    parts, end = [], 0
    for slot, span in enumerate(spans):
        parts.extend((prefix[end : span.start()], spans[permutation[slot]].group()))
        end = span.end()
    return "".join(parts) + prefix[end:]


def verify_training_identity_hashes(
    root: Path,
    schedule: list[dict[str, Any]],
    records: list[dict[str, Any]],
    negatives: list[dict[str, Any]],
) -> dict[str, Any]:
    events = [
        json.loads(line)
        for line in (root / TRAIN / "train/events.jsonl").read_text().splitlines()
        if line
    ]
    coverage = read(root / TRAIN / "train/coverage.json")
    require(
        len(events) == len(coverage) == 512, "hashed training identity count differs"
    )
    winner = max(
        (item for item in schedule if item["assigned_length"] == 8192),
        key=lambda item: max(records[item["update"] - 1]["target_tokens"]),
    )
    projections, smoke_expected = [], None
    for item, record, event, covered in zip(
        schedule, records, events, coverage, strict=True
    ):
        names = [
            item["case"]["id"],
            item["counterfactual"]["id"],
            item["case"]["id"] + "-record-order",
            item["case"]["id"] + "-record-order-counterfactual",
        ]
        hashes = [hashlib.sha256(value.encode()).hexdigest() for value in names]
        expected = {
            "step": item["update"],
            "base_id_sha256": hashlib.sha256(item["base_id"].encode()).hexdigest(),
            "case_id_sha256": hashes[0],
            "counterfactual_case_id_sha256": hashes[1],
            "context_id_sha256": hashes,
        }
        exact(
            {key: event.get(key) for key in expected},
            expected,
            "hashed training identity differs",
        )
        exact(
            covered,
            {
                "step": item["update"],
                "base_id_sha256": expected["base_id_sha256"],
                "assigned_length": item["assigned_length"],
                "contexts": 4,
                "questions": 32,
                "supervised_tokens": 64,
            },
            "hashed training coverage differs",
        )
        require(
            not {"base_id", "case_id", "counterfactual_case_id", "context_ids"}
            & set(event)
            and event.get("augmentation_record_sha256") == hash_json(record)
            and event.get("metrics", {}).get("eligible_questions") == 32
            and event["metrics"].get("total_negatives")
            == sum(
                row["total_negatives"]
                for row in negatives[(item["update"] - 1) * 4 : item["update"] * 4]
            ),
            "live candidate identity/count differs",
        )
        projections.append(expected)
        if item["update"] == winner["update"]:
            smoke_expected = {
                key: value for key, value in expected.items() if key != "step"
            }
    smoke = read(root / TRAIN / "smoke/result.json")
    require(isinstance(smoke_expected, dict), "smoke identity is missing")
    assert isinstance(smoke_expected, dict)
    exact(
        {key: smoke.get(key) for key in smoke_expected},
        smoke_expected,
        "hashed smoke identity differs",
    )
    require(
        type(smoke.get("selected_update")) is int
        and smoke["selected_update"] == winner["update"]
        and smoke.get("selection_rule")
        == "largest_8k_max_target_tokens_then_earliest_update"
        and not {"base_id", "case_id", "counterfactual_case_id", "context_ids"}
        & set(smoke),
        "smoke selection differs",
    )
    return {
        "hashed_training_identities_checked": True,
        "training_identity_rows": 512,
        "training_identities_sha256": hash_json(projections),
        "hashed_smoke_identities_checked": True,
        "smoke_identity_sha256": hash_json(smoke_expected),
        "smoke_selected_update": winner["update"],
        "smoke_selection_rule": smoke["selection_rule"],
        "private_training_ids_emitted": False,
    }


def verify_expanded_preparation(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    require_evaluation_pin()
    require_cpu_admission(root)
    preparer = expanded_preparer(root)
    policy_path = root / "expanded-facts-src-v1/policy.json"
    require(
        digest(policy_path) == TRAINING_POLICY_SHA256, "expanded policy hash differs"
    )
    # Read-only admission; the exclusive pre-training auditor must never be rerun.
    bound, audit = preparer.load_prepared(root, root / TRAIN, policy_path)
    exact(bound, config, "expanded preparation config differs")
    folder = root / TRAIN / "prepare"
    prepared = read(folder / "DONE.json")
    registry_done = read(root / "training-identity-registry-v1/DONE.json")
    hashes = {field: digest(folder / filename) for field, filename in ARTIFACTS.items()}
    expected = {
        "schema_version": "scale72-expanded-facts-preparation-audit/v1",
        "candidate": TRAIN,
        "validation_passed": True,
        "cpu_only": True,
        "cuda_initialized": False,
        **COUNTS,
        **hashes,
        "config_sha256": digest(root / TRAIN / "config.json"),
        "policy_sha256": digest(policy_path),
        "prepare_done_sha256": digest(folder / "DONE.json"),
        "source_manifest_sha256": TRAINING_MANIFEST_SHA256,
        "auditor_sha256": PREPARATION_AUDITOR_SHA256,
        "retained_prefix_unchanged": True,
        "normalized_config_comparison_passed": True,
        "final_data_bytes_read": False,
        "private_payloads_exported": False,
        "model_parameters_loaded": False,
        "registry_sha256": config["registry_sha256"],
        "registry_done_sha256": config["registry_done_sha256"],
        "registry_projection_independently_reconstructed": True,
        "final_identities_covered_by_test_superset": True,
        "additions_independently_regenerated": True,
        "schedule_independently_reconstructed": True,
        "all_context_boundaries_checked": True,
        "production_answer_eos_packing_checked": True,
        "nongold_candidate_sets_independently_reconstructed": True,
        "distinct_string_token_collisions": 0,
    }
    exact(
        {key: audit.get(key) for key in expected},
        expected,
        "independent expanded preparation proof differs",
    )
    for record in (config, prepared):
        exact(
            {key: record.get(key) for key in hashes},
            hashes,
            "prepared artifact bindings differ",
        )
    require(
        digest(root / "training-identity-registry-v1/registry.json")
        == config["registry_sha256"]
        and digest(root / "training-identity-registry-v1/DONE.json")
        == config["registry_done_sha256"],
        "registry hash differs",
    )
    registry = read(root / "training-identity-registry-v1/registry.json")
    require(
        isinstance(registry, list)
        and len(registry) == len(set(registry)) == 1428
        and registry == sorted(registry)
        and all(
            isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
            for value in registry
        ),
        "private registry shape differs",
    )
    schedule, additions, records, negatives = (
        read(folder / ARTIFACTS[key])
        for key in (
            "schedule_sha256",
            "additions_sha256",
            "record_order_augmentations_sha256",
            "hardest_color_negatives_sha256",
        )
    )
    require(
        len(schedule) == len(records) == 512
        and len(additions) == 384
        and len(negatives) == 2048,
        "expanded private product differs",
    )
    exact(
        [item.get("update") for item in schedule],
        list(range(1, 513)),
        "schedule updates differ",
    )
    exact(
        [item.get("update") for item in records],
        list(range(1, 513)),
        "permutation updates differ",
    )
    require(
        len({item["base_id"] for item in schedule}) == 512, "unique base count differs"
    )
    exact(
        dict(Counter(str(item["assigned_length"]) for item in schedule)),
        COUNTS["assigned_length_counts"],
        "length counts differ",
    )
    require(
        len(
            {
                item["case"][key]
                for item in schedule
                for key in ("original_identity", "wrong_identity")
            }
        )
        == 1024,
        "unique factual count differs",
    )
    seen = set(registry)
    for case in additions:
        for prefix, key in (
            ("prefix", "original_identity"),
            ("wrong_prefix", "wrong_identity"),
        ):
            current = identity(case[prefix])
            require(
                current == case[key] and current not in seen,
                "addition identity exclusion differs",
            )
            seen.add(current)
    exact(
        sorted(row["base_id"] for row in additions),
        sorted(row["base_id"] for row in schedule[128:]),
        "addition schedule bases differ",
    )
    for item, record in zip(schedule, records, strict=True):
        require(
            type(item.get("update")) is int
            and type(item.get("assigned_length")) is int,
            "invalid schedule integer",
        )
        permutation, draws = permutation_record(item["case"]["original_identity"])
        exact(
            record.get("permutation"), permutation, "deterministic permutation differs"
        )
        exact(record.get("permutation_draws"), draws, "permutation draw count differs")
        exact(
            record.get("permutation_sha256"),
            hash_json(permutation),
            "permutation digest differs",
        )
        base = hashlib.sha256(item["base_id"].encode()).hexdigest()
        expected_record = {
            "base_id_sha256": base,
            "assigned_length": item["assigned_length"],
            "original_identity": item["case"]["original_identity"],
            "wrong_identity": item["case"]["wrong_identity"],
            "context_order": CONTEXT_ORDER,
            "questions_per_context": 8,
            "supervised_tokens_per_context": 16,
        }
        exact(
            {key: record.get(key) for key in expected_record},
            expected_record,
            "permutation metadata differs",
        )
        for field, source_key in (
            ("source_tokens", "source_tokens"),
            ("target_tokens", "target_prefix_tokens"),
        ):
            wanted = item["case"][source_key]
            require(
                isinstance(record.get(field), list)
                and len(record[field]) == 4
                and all(
                    type(value) is int and value == wanted and value > 0
                    for value in record[field]
                ),
                "context geometry differs",
            )
        for field, key in (
            ("context_prefix_sha256", "prefix"),
            ("context_wrong_prefix_sha256", "wrong_prefix"),
        ):
            prefixes = [item["case"][key], item["counterfactual"][key]]
            prefixes += [
                permute(prefixes[0], permutation),
                permute(prefixes[1], permutation),
            ]
            exact(
                record.get(field),
                [hashlib.sha256(text.encode()).hexdigest() for text in prefixes],
                "context text hashes differ",
            )
        for context, negative in zip(
            CONTEXT_ORDER,
            negatives[(item["update"] - 1) * 4 : item["update"] * 4],
            strict=True,
        ):
            expected_negative = {
                "update": item["update"],
                "context": context,
                "base_id_sha256": base,
                "eligible_count": 8,
            }
            exact(
                {key: negative.get(key) for key in expected_negative},
                expected_negative,
                "negative identity/order differs",
            )
            require(
                type(negative.get("min_negatives")) is int
                and 1 <= negative["min_negatives"] <= 7
                and type(negative.get("max_negatives")) is int
                and negative["max_negatives"] == negative["min_negatives"]
                and type(negative.get("total_negatives")) is int
                and negative["total_negatives"] == 8 * negative["min_negatives"]
                and isinstance(negative.get("ordered_candidates_sha256"), str)
                and re.fullmatch(r"[0-9a-f]{64}", negative["ordered_candidates_sha256"])
                is not None,
                "negative count/hash geometry differs",
            )
    retained = {
        "retained_schedule_sha256": "schedule.json",
        "retained_augmentations_sha256": "record-order-augmentations.json",
        "retained_negatives_sha256": "hardest-color-negatives.json",
    }
    prior = root / "hardest-record-color-v1/prepare"
    for key, name in retained.items():
        require(
            config.get(key) == digest(prior / name),
            "retained predecessor artifact hash differs",
        )
    exact(
        schedule[:128],
        read(prior / "schedule.json"),
        "retained schedule prefix differs",
    )
    exact(
        records[:128],
        read(prior / "record-order-augmentations.json"),
        "retained permutation prefix differs",
    )
    exact(
        negatives[:512],
        read(prior / "hardest-color-negatives.json"),
        "retained negative prefix differs",
    )
    aggregate, negative = (
        read(folder / "record-order-augmentation-audit.json"),
        read(folder / "hardest-color-negative-audit.json"),
    )
    expected_aggregate = {
        "schema_version": "scale72-record-order-augmentation-audit/v1",
        "cpu_only": True,
        "augmentation_seed": 202610052,
        "updates": 512,
        "total_contexts": 2048,
        "questions": 16384,
        "supervised_tokens": 32768,
        "unique_base_ids": 512,
        "unique_factual_identities": 1024,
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
    exact(aggregate, expected_aggregate, "permutation aggregate differs")
    expected_negative = {
        "schema_version": "scale72-hardest-record-color-negative-audit/v1",
        "cpu_only": True,
        "total_contexts": 2048,
        "updates": 512,
        "context_counts": {name: 512 for name in CONTEXT_ORDER},
        "eligible_questions": 16384,
        "total_negatives": sum(row["total_negatives"] for row in negatives),
        "min_negatives": min(row["min_negatives"] for row in negatives),
        "max_negatives": max(row["max_negatives"] for row in negatives),
        "min_eligible_per_context": 8,
        "max_eligible_per_context": 8,
        "contexts_without_eligible_questions": 0,
        "distinct_string_token_collisions": 0,
        "negative_records_sha256": hash_json(negatives),
        "hardest_color_negatives_sha256": hashes["hardest_color_negatives_sha256"],
        "development_or_final_text_used": False,
    }
    exact(negative, expected_negative, "negative aggregate differs")
    exact(
        {key: audit.get(key) for key in ("eligible_questions", "total_negatives")},
        {key: negative[key] for key in ("eligible_questions", "total_negatives")},
        "audited candidate totals differ",
    )
    exact(
        [audit.get("minimum_negatives"), audit.get("maximum_negatives")],
        [negative["min_negatives"], negative["max_negatives"]],
        "audited candidate range differs",
    )
    disclosure = {}
    for prefix, receipt in (("registry", registry_done), ("preparation_audit", audit)):
        for split, field in (
            ("development", "held_out_development_file_bytes_read_for_exclusion"),
            ("test", "held_out_test_file_bytes_read_for_exclusion"),
        ):
            value = receipt.get(field)
            require(
                type(value) is int and value > 0,
                "held-out exclusion byte disclosure differs",
            )
            disclosure[f"{prefix}_{split}_bytes_read_for_exclusion"] = value
        for field, wanted in {
            "held_out_text_materialized_by_json_parser": True,
            "held_out_text_fields_inspected": False,
            "held_out_identities_used_only_for_exclusion": True,
            "held_out_based_ranking": False,
            "training_on_held_out_examples": False,
            "final_data_bytes_read": False,
            "final_file_bytes_read": 0,
        }.items():
            exact(
                receipt.get(field), wanted, "held-out registry use disclosure differs"
            )
    identities = verify_training_identity_hashes(root, schedule, records, negatives)
    return {
        "schema_version": "scale72-expanded-facts-preparation-rehash/v1",
        "validation_passed": True,
        "cpu_only": True,
        "config_sha256": digest(root / TRAIN / "config.json"),
        "policy_sha256": digest(policy_path),
        "training_source_manifest_sha256": TRAINING_MANIFEST_SHA256,
        "prepare_done_sha256": digest(folder / "DONE.json"),
        "preparation_audit_sha256": digest(folder / "independent-audit.json"),
        "registry_sha256": config["registry_sha256"],
        "registry_done_sha256": config["registry_done_sha256"],
        **hashes,
        **{key: config[key] for key in retained},
        "retained_schedule_rows": 128,
        "retained_augmentation_rows": 128,
        "retained_negative_rows": 512,
        "retained_prefix_unchanged": True,
        **COUNTS,
        "context_order": CONTEXT_ORDER,
        "augmentation_policy_sha256": hash_json(config["augmentation"]),
        "objective_policy_sha256": hash_json(config["objective_policy"]),
        "augmentation_records_sha256": hash_json(records),
        "negative_records_sha256": hash_json(negatives),
        **{
            key: negative[key]
            for key in (
                "eligible_questions",
                "total_negatives",
                "min_negatives",
                "max_negatives",
            )
        },
        "permutations_checked": 512,
        "fixed_positions": 0,
        "preserved_directed_adjacencies": 0,
        "normalized_config_comparison_passed": True,
        **identities,
        "registry_identities": 1428,
        "registry_projection_previously_audited": True,
        "final_identities_covered_by_test_superset": True,
        **disclosure,
        "held_out_text_materialized_by_json_parser": True,
        "held_out_text_fields_inspected_for_exclusion": False,
        "held_out_identities_used_only_for_exclusion": True,
        "postrun_registry_projection_rerun": False,
        "postrun_preparation_audit_rerun": False,
        "private_arrays_rehashed_on_original_host": True,
        "private_arrays_transferred": False,
        "private_arrays_emitted": False,
        "final_data_bytes_read": False,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    with cpu_lock(root) as inode:
        admission = terminal_evaluation(root)
        source_binding = verify_audit_source(root)
        evaluation = admission["evaluation"]
        folder = evaluation / "audits-v1"
        reservation = folder / "completed-cpu-audits-RESERVED.json"
        failure = folder / "completed-cpu-audits-FAILED.json"
        forbidden = [
            evaluation / name
            for name in (
                "development-tokenizer-audit.json",
                "checkpoint-hash-validation-v1.json",
                "completed-cpu-audits.json",
                "generated-token-decode-audit-v1.json",
            )
        ]
        forbidden += [
            folder / name
            for name in (
                "development-tokenizer-audit.json",
                "checkpoint-hash-validation.json",
                "completed-cpu-audits.json",
                reservation.name,
                failure.name,
            )
        ]
        require(
            not any(path.exists() for path in forbidden),
            "CPU audit already attempted; preserve all evidence",
        )
        started = {
            "schema_version": "scale72-expanded-facts-cpu-audit-attempt/v1",
            "status": "reserved",
            "campaign": EVALUATION,
            "cpu_only": True,
            "pid": os.getpid(),
            "started": time.time(),
            **source_binding,
            "development_supervisor_sha256": admission["development_receipt_sha256"],
            "lock_inode": inode,
        }
        write(reservation, started)
        try:
            run_completed_audits(root, admission, source_binding, reservation)
            require_cpu_admission(root)
            print(
                json.dumps(
                    {
                        "validation_passed": True,
                        "sha256": digest(folder / "completed-cpu-audits.json"),
                    }
                )
            )
        except BaseException as error:
            write(
                failure,
                {
                    **started,
                    "status": "failed",
                    "finished": time.time(),
                    "error_type": type(error).__name__,
                    "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
                },
            )
            raise


if __name__ == "__main__":
    main()
