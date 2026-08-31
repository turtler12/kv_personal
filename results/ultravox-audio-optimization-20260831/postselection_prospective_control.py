#!/usr/bin/env python3
"""Fail-closed control plane for post-development Ultravox promotion.

``freeze`` reads development summaries and artifacts only. It selects no more than
one unambiguous, gate-passing candidate per profile and creates immutable,
hash-bound promotion records. ``execute`` requires the exact lock hash, creates a
fresh run directory, materializes the preregistered metadata-only 192-row manifest,
and invokes the existing evaluator, official scorer, and latency runner once per
locked candidate. A started execution is intentionally not resumable.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

LOCK_SCHEMA = "ultravox-postselection-prospective-lock/v1"
PROMOTION_SCHEMA = "ultravox-voicebench-candidate-promotion/v1"
STATE_SCHEMA = "ultravox-postselection-prospective-execution/v1"
BASELINE_SCHEMA = "ultravox-audio-overnight-selection/v1"
FALLBACK_SCHEMA = "ultravox-audio-development-fallback-selection/v1"
FALLBACK_SEAL_SCHEMA = "ultravox-audio-development-fallback-baseline/v1"
FALLBACK_OUTCOME_SCHEMA = "ultravox-audio-development-fallback-outcome/v1"
MANIFEST_SCHEMA = "ultravox-audio-prospective-sample/v1"
RUN_SCHEMA = "ultravox-voicebench-prospective-run/v1"
SCORE_SCHEMA = "ultravox-voicebench-official-scores/v1"
LATENCY_SCHEMA = "ultravox-multi-length-three-arm-latency/v1"
EXECUTION_CONFIRMATION = "RUN_LOCKED_ULTRAVOX_PROSPECTIVE_ONCE"
PROSPECTIVE_LEASE_RESERVATION_BYTES = 16 * 1024**3
EVALUATOR_CONFIRMATION = "OPEN_FROZEN_VOICEBENCH_ROWS_ONCE"
DATASET_ID = "hlt-lab/voicebench"
DATASET_REVISION = "b02edcef1330480be3a11bd6f7434ac32f05ad08"
SELECTION_PREFIX = "ultravox-audio-20260831-v1"
SUBSETS = ("mmsu", "bbh", "ifeval")
ROWS_PER_SUBSET = 64
TOKEN_LENGTHS = (16, 64, 128, 256)
WARMUPS = 3
REPETITIONS = 12
SMALL_MAPPER_SHA256 = "a4450f3628b31f47aaf0209717bd14c10a40f3fee5a756293cc53e0a90282cfa"

PROFILE_SPECS: dict[str, dict[str, Any]] = {
    "70b-to-8b": {
        "summary_key": "70b_to_8b",
        "baseline_correct": 56,
        "arms": ["native70", "native8", "transfer70to8"],
        "models": {
            "source": {
                "model": "fixie-ai/ultravox-v0_5-llama-3_3-70b",
                "revision": "adbc4202680235e7d9b7666a5a6de3e666c36eec",
            },
            "target": {
                "model": "fixie-ai/ultravox-v0_5-llama-3_1-8b",
                "revision": "94aa77f70ca548e669ea61f737e159b2fddbb7f7",
            },
        },
        "checkpoint_name": "checkpoint.pt",
    },
    "8b-to-1b": {
        "summary_key": "8b_to_1b",
        "baseline_correct": 22,
        "arms": ["native8", "native1", "transferred8to1"],
        "models": {
            "source": {
                "model": "fixie-ai/ultravox-v0_5-llama-3_1-8b",
                "revision": "94aa77f70ca548e669ea61f737e159b2fddbb7f7",
            },
            "target": {
                "model": "fixie-ai/ultravox-v0_5-llama-3_2-1b",
                "revision": "b95bec8ab291eeb04b5cd600dd473377f6b79026",
            },
        },
        "checkpoint_name": "best.pt",
    },
}

FALLBACK_RUN_CONFIG: dict[str, Any] = {
    "development_only": True,
    "parallel_lanes": {
        "gpu0_70b_to_8b": {
            "phase": "train-task-aligned-eval",
            "train_rows": [0, 319],
            "validation_rows": [320, 383],
            "task_aligned_cycles": 1,
            "effective_training_steps": 320,
            "checkpoint_gate_interval_steps": 80,
            "rollout_steps": 4,
            "learning_rate": 0.0003,
            "minimum_learning_rate": 0.00003,
            "warmup_steps": 8,
            "weight_decay": 0.01,
            "native_8b_anchor_weight": 0.05,
            "teacher_aux_weight": 0.1,
            "residual_scale": 0.3,
            "seed": 20260831,
        },
        "gpu1_8b_to_1b": {
            "objective": "full_vocab_ce",
            "rank": 8,
            "epochs": 5,
            "patience": 2,
            "learning_rate": 0.0003,
            "weight_decay": 0.0001,
            "gradient_accumulation": 8,
            "max_gradient_norm": 1.0,
            "stability_anchor_weight": 0.01,
            "max_invalid_output_rate": 0.0,
            "minimum_accuracy_gain_from_ridge": 0.015625,
            "max_new_tokens": 16,
            "seed": 20260831,
        },
    },
    "prospective_final_opened": False,
}

FALLBACK_OUTPUT_NAMES = {
    "70b-to-8b": "70b-8b-task-aligned-full-train",
    "8b-to-1b": "8b-1b-r8-full-vocab-ce",
}

TOOL_PATHS = {
    "materializer": "research/kv-transfer/ultravox_audio/freeze_voicebench_sample.py",
    "evaluator": "research/kv-transfer/ultravox_audio/evaluate_prospective_voicebench.py",
    "scorer": "research/kv-transfer/ultravox_audio/score_prospective_voicebench.py",
    "latency": "research/router/research/real_kv_transfer/ultravox_multi_length_latency.py",
    "evaluation_plan": "results/ultravox-audio-optimization-20260831/EVALUATION_PLAN.json",
    "evaluation_amendment": "results/ultravox-audio-optimization-20260831/EVALUATION_AMENDMENT_001.json",
    "lease_helper": "results/ultravox-audio-optimization-20260831/gpu_dual_lease.py",
    "control": "results/ultravox-audio-optimization-20260831/postselection_prospective_control.py",
    "shell": "results/ultravox-audio-optimization-20260831/run_postselection_prospective.sh",
}


class FailClosed(RuntimeError):
    """A prerequisite or immutable contract was not satisfied."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_sha(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise FailClosed(f"{label} must be a lowercase SHA-256")
    return value


def load_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except FileNotFoundError as error:
        raise FailClosed(f"missing {label}: {path}") from error
    except json.JSONDecodeError as error:
        raise FailClosed(f"invalid JSON for {label}: {path}") from error
    if not isinstance(value, dict):
        raise FailClosed(f"{label} must be a JSON object: {path}")
    return value


def write_new_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    with path.open("x") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def exact_file(path: Path, expected: Any, label: str) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FailClosed(f"missing {label}: {resolved}")
    expected_sha = require_sha(expected, f"{label} hash")
    observed = sha256(resolved)
    if observed != expected_sha:
        raise FailClosed(f"{label} hash mismatch: {resolved}")
    return {"path": str(resolved), "sha256": observed, "bytes": resolved.stat().st_size}


def directory_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_dir():
        return []
    return [
        {
            "path": str(item.resolve()),
            "bytes": item.stat().st_size,
            "sha256": sha256(item),
        }
        for item in sorted(path.rglob("*"))
        if item.is_file()
    ]


def pinned_model(profile: str, role: str) -> str:
    model = PROFILE_SPECS[profile]["models"][role]
    return f"{model['model']}@{model['revision']}"


def require_subset(
    actual: Mapping[str, Any], expected: Mapping[str, Any], label: str
) -> None:
    mismatched = [key for key, value in expected.items() if actual.get(key) != value]
    if mismatched:
        raise FailClosed(f"{label} mismatch: {', '.join(sorted(mismatched))}")


def checkpoint_metadata(path: Path, label: str) -> dict[str, Any]:
    try:
        import torch

        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
        raise FailClosed(f"cannot safely read {label} metadata") from error
    if not isinstance(payload, dict):
        raise FailClosed(f"{label} is not a checkpoint object")
    return payload


def validate_large_fallback_contract(
    *,
    validation_path: Path,
    validation: Mapping[str, Any],
    sample: Mapping[str, Any],
    residual: Path,
    mapper_sha: str,
    teacher_sha: str,
) -> dict[str, Any]:
    output_dir = validation_path.parent.resolve()
    config_path = output_dir / "config.json"
    config = load_object(config_path, "70b-to-8b fallback persisted configuration")
    expected_config = {
        "output_dir": str(output_dir),
        "steps": 80,
        "rollout_steps": 4,
        "lr": 0.0003,
        "min_lr": 0.00003,
        "warmup_steps": 8,
        "weight_decay": 0.01,
        "native_anchor_weight": 0.05,
        "residual_scale": 0.3,
        "seed": 20260831,
        "device": "cuda:0",
        "task_aligned_cycles": 1,
        "teacher_aux_weight": 0.1,
        "base_mode": "ridge",
        "feature_mode": "mapper_source_base",
        "residual_kind": "gated",
        "key_rank": 4,
        "value_rank": 64,
        "source_layers": 80,
        "target_layers": 32,
        "kv_heads": 8,
        "head_dim": 128,
        "train_indices": [0, 319],
        "validation_indices": [320, 383],
        "forbidden_final_indices": [384, 454],
        "objective": "task_aligned",
    }
    require_subset(
        config, expected_config, "70b-to-8b fallback persisted configuration"
    )
    campaign_root = Path(str(config.get("campaign_root", ""))).expanduser().resolve()
    mapper_path = Path(str(config.get("mapper_path", ""))).expanduser().resolve()
    teacher_dir = Path(str(config.get("teacher_dir", ""))).expanduser().resolve()
    data_path = Path(str(config.get("data_path", ""))).expanduser().resolve()
    source_cache = Path(str(config.get("source_cache_dir", ""))).expanduser().resolve()
    if (
        campaign_root != output_dir.parent.parent
        or source_cache != campaign_root / "source-70b-nf4-openbookqa-dev"
    ):
        raise FailClosed("70b-to-8b fallback campaign or source-cache path mismatch")
    exact_file(mapper_path, mapper_sha, "70b-to-8b fallback configured mapper")
    exact_file(
        teacher_dir / "manifest.json",
        teacher_sha,
        "70b-to-8b fallback configured teacher",
    )
    data_record = (
        {
            "path": str(data_path),
            "sha256": sha256(data_path),
            "bytes": data_path.stat().st_size,
        }
        if data_path.is_file()
        else None
    )
    if data_record is None:
        raise FailClosed("70b-to-8b fallback configured development data is missing")

    mapper_digest = sample.get("mapper_digest")
    mapper_k = config.get("mapper_k")
    input_dim = config.get("residual_input_dim")
    if (
        not isinstance(mapper_digest, str)
        or not mapper_digest
        or not isinstance(mapper_k, int)
        or isinstance(mapper_k, bool)
        or mapper_k <= 0
        or input_dim != 128 * (mapper_k + 1)
    ):
        raise FailClosed("70b-to-8b fallback mapper geometry metadata is invalid")
    training = validation.get("configuration")
    if not isinstance(training, dict):
        raise FailClosed("70b-to-8b fallback validation omitted training configuration")
    expected_training = {
        "base_mode": "ridge",
        "feature_mode": "mapper_source_base",
        "residual_kind": "gated",
        "key_rank": 4,
        "value_rank": 64,
        "source_layers": 80,
        "target_layers": 32,
        "kv_heads": 8,
        "head_dim": 128,
        "train_indices": [0, 319],
        "validation_indices": [320, 383],
        "forbidden_final_indices": [384, 454],
        "steps": 320,
        "rollout_steps": 4,
        "lr": 0.0003,
        "min_lr": 0.00003,
        "warmup_steps": 8,
        "weight_decay": 0.01,
        "native_8b_anchor_weight": 0.05,
        "residual_scale": 0.3,
        "mapper_k": mapper_k,
        "residual_input_dim": input_dim,
        "seed": 20260831,
        "objective": "task_aligned",
        "task_aligned_cycles": 1,
        "teacher_aux_weight": 0.1,
        "checkpoint_policy": (
            "every_80_steps: stop <=54/64, added invalid outputs, nonfinite, or "
            "<57/64 with <5% teacher-KL improvement"
        ),
    }
    require_subset(
        training, expected_training, "70b-to-8b fallback validation configuration"
    )
    require_subset(
        validation,
        {
            "schema_version": "ultravox-gated-residual-validation/v1",
            "status": "complete",
            "split": {
                "train": [0, 319],
                "validation": [320, 383],
                "final_384_454_opened": False,
            },
            "source_pin": pinned_model("70b-to-8b", "source"),
            "target_pin": pinned_model("70b-to-8b", "target"),
            "mapper_path": str(mapper_path),
            "mapper_digest": mapper_digest,
            "mapper_sha256": mapper_sha,
            "checkpoint_path": str(residual),
            "checkpoint_sha256": sha256(residual),
        },
        "70b-to-8b fallback validation pins",
    )
    checkpoint = checkpoint_metadata(residual, "70b-to-8b fallback checkpoint")
    require_subset(
        checkpoint,
        {
            "format_version": "real-kv-residual-rollout-checkpoint-v5",
            "step": 320,
            "base_mode": "ridge",
            "feature_mode": "mapper_source_base",
            "mapper_path": str(mapper_path),
            "mapper_digest": mapper_digest,
            "source_device": "frozen_teacher_artifacts",
            "target_device": "cuda:0",
            "objective": "task_aligned",
            "source_teacher_pin": pinned_model("70b-to-8b", "source"),
            "target_decoder_pin": pinned_model("70b-to-8b", "target"),
            "native_8b_anchor_weight": 0.05,
            "residual_scale": 0.3,
            "training_config": training,
            "architecture": {
                "kind": "gated",
                "layers": 32,
                "heads": 8,
                "head_dim": 128,
                "input_dim": input_dim,
                "rank": 64,
                "key_rank": 4,
                "value_rank": 64,
            },
        },
        "70b-to-8b fallback checkpoint metadata",
    )
    return {
        "config": {"path": str(config_path), "sha256": sha256(config_path)},
        "development_data": data_record,
    }


def validate_small_fallback_contract(
    *,
    summary_path: Path,
    summary: Mapping[str, Any],
    validation: Mapping[str, Any],
    residual: Path,
    mapper_sha: str,
) -> dict[str, Any]:
    output_dir = summary_path.parent.resolve()
    manifest_path = output_dir / "run_manifest.json"
    manifest = load_object(manifest_path, "8b-to-1b fallback run manifest")
    if any(summary.get(key) != value for key, value in manifest.items()):
        raise FailClosed("8b-to-1b fallback summary differs from its run manifest")
    config = manifest.get("config")
    if not isinstance(config, dict):
        raise FailClosed("8b-to-1b fallback run manifest omitted configuration")
    campaign_root = output_dir.parent.parent
    mapper_path = Path(str(config.get("mapper_path", ""))).expanduser().resolve()
    data_path = Path(str(config.get("data_path", ""))).expanduser().resolve()
    expected_config = {
        "model_path": str(campaign_root / "patched-1b"),
        "source_root": str(campaign_root / "target-8b-openbookqa-dev"),
        "mapper_path": str(mapper_path),
        "output_dir": str(output_dir),
        "device": "cuda:0",
        "epochs": 5,
        "rank": 8,
        "learning_rate": 0.0003,
        "weight_decay": 0.0001,
        "gradient_accumulation": 8,
        "max_grad_norm": 1.0,
        "patience": 2,
        "max_new_tokens": 16,
        "seed": 20260831,
        "objective": "full_vocab_ce",
        "nonchoice_margin": 0.0,
        "stability_anchor_weight": 0.01,
        "max_invalid_rate": 0.0,
        "min_promotion_accuracy_gain": 1 / 64,
        "pair_key": "v05",
    }
    require_subset(config, expected_config, "8b-to-1b fallback persisted configuration")
    exact_file(mapper_path, mapper_sha, "8b-to-1b fallback configured mapper")
    if not data_path.is_file():
        raise FailClosed("8b-to-1b fallback configured development data is missing")
    require_subset(
        manifest,
        {
            "format_version": "ultravox-8b-to-1b-residual-run-v1",
            "train_indices": [0, 319],
            "validation_indices": [320, 383],
            "final_test_access": "forbidden; no final-test CLI or code path exists",
            "mapper_path": str(mapper_path),
            "mapper_sha256": mapper_sha,
            "pair": "v05",
            "source_pin": pinned_model("8b-to-1b", "source"),
            "target_pin": pinned_model("8b-to-1b", "target"),
            "objective": {
                "name": "full_vocab_ce",
                "nonchoice_margin": 0.0,
                "stability_anchor_weight": 0.01,
            },
            "promotion_bounds": {
                "max_invalid_rate": 0.0,
                "min_accuracy_gain_from_ridge": 1 / 64,
                "patience_epochs": 2,
            },
            "architecture": {
                "kind": "mlp",
                "layers": 16,
                "heads": 8,
                "head_dim": 64,
                "rank": 8,
                "initialization": "exact-zero output projections",
            },
        },
        "8b-to-1b fallback run manifest",
    )
    mapper_digest = manifest.get("mapper_digest")
    if not isinstance(mapper_digest, str) or not mapper_digest:
        raise FailClosed("8b-to-1b fallback mapper digest is missing")
    expected_checkpoint_config = {
        **config,
        "train_indices": [0, 319],
        "validation_indices": [320, 383],
        "epoch": summary.get("best_epoch"),
        "validation": {
            key: value for key, value in validation.items() if key != "results"
        },
    }
    checkpoint = checkpoint_metadata(residual, "8b-to-1b fallback checkpoint")
    require_subset(
        checkpoint,
        {
            "format_version": "real-kv-residual-rollout-checkpoint-v5",
            "step": summary.get("best_step"),
            "base_mode": "ridge",
            "feature_mode": "base",
            "mapper_path": str(mapper_path),
            "mapper_digest": mapper_digest,
            "target_device": "cuda:0",
            "objective": "full_vocab_ce",
            "source_teacher_pin": pinned_model("8b-to-1b", "source"),
            "target_decoder_pin": pinned_model("8b-to-1b", "target"),
            "native_8b_anchor_weight": 0.01,
            "residual_scale": 1.0,
            "training_config": expected_checkpoint_config,
            "architecture": {
                "kind": "mlp",
                "layers": 16,
                "heads": 8,
                "head_dim": 64,
                "input_dim": 64,
                "rank": 8,
                "key_rank": 8,
                "value_rank": 8,
            },
        },
        "8b-to-1b fallback checkpoint metadata",
    )
    return {
        "run_manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path)},
        "development_data": {
            "path": str(data_path),
            "sha256": sha256(data_path),
            "bytes": data_path.stat().st_size,
        },
    }


def is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def candidate_gate(profile: str, candidate: Mapping[str, Any]) -> bool:
    if candidate.get("stable") is not True:
        return False
    correct = candidate.get("correct")
    if not isinstance(correct, int) or isinstance(correct, bool):
        return False
    if profile == "70b-to-8b":
        if correct > 56:
            return True
        residual_kl = candidate.get("mean_residual_source_teacher_kl")
        ridge_kl = candidate.get("mean_ridge_source_teacher_kl")
        return (
            correct == 56
            and is_number(residual_kl)
            and is_number(ridge_kl)
            and residual_kl < ridge_kl
        )
    return correct > 22


def candidate_rank(profile: str, candidate: Mapping[str, Any]) -> tuple[int, float]:
    correct = int(candidate["correct"])
    tie_name = (
        "mean_residual_source_teacher_kl"
        if profile == "70b-to-8b"
        else "choice_cross_entropy"
    )
    tie_value = candidate.get(tie_name)
    if not is_number(tie_value):
        raise FailClosed(f"promotable {profile} candidate lacks finite {tie_name}")
    return correct, -float(tie_value)


def validate_candidate_artifact(
    profile: str, candidate: Mapping[str, Any]
) -> dict[str, Any]:
    name = candidate.get("name")
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise FailClosed(f"invalid {profile} candidate name")
    path = Path(str(candidate.get("path", ""))).expanduser().resolve()
    if path.parent.name != name:
        raise FailClosed(f"{profile} candidate artifact is outside its named directory")
    artifact = exact_file(
        path, candidate.get("sha256"), f"{profile} candidate artifact"
    )
    payload = load_object(path, f"{profile} candidate artifact")
    correct = candidate.get("correct")
    evidence = [artifact]
    origin = candidate.get("origin", "baseline")
    if profile == "70b-to-8b":
        if payload.get("count") != 64 or payload.get("residual_correct") != correct:
            raise FailClosed(
                "70b-to-8b candidate does not contain a complete matching 64-row gate"
            )
        rows = payload.get("rows")
        if not isinstance(rows, list) or len(rows) != 64:
            raise FailClosed("70b-to-8b candidate gate rows are incomplete")
        observed_stable = all(
            isinstance(row, dict)
            and row.get("residual_predicted") in {"A", "B", "C", "D"}
            and isinstance(row.get("residual_output"), str)
            and bool(row["residual_output"].strip())
            for row in rows
        )
        if (
            candidate.get("stable") is not observed_stable
            or candidate.get("mean_residual_source_teacher_kl")
            != payload.get("mean_residual_source_teacher_kl")
            or candidate.get("mean_ridge_source_teacher_kl")
            != payload.get("mean_ridge_source_teacher_kl")
        ):
            raise FailClosed(
                "70b-to-8b summary fields disagree with candidate artifact"
            )
        sample_manifest = path.parent / "sample_manifest.json"
        sample_payload = load_object(sample_manifest, "70b-to-8b sample manifest")
        expected_objective = (
            "task_aligned" if origin == "development_fallback" else "teacher_kl"
        )
        if (
            sample_payload.get("train") != list(range(320))
            or sample_payload.get("validation") != list(range(320, 384))
            or sample_payload.get("forbidden_final") != [384, 454]
            or sample_payload.get("objective") != expected_objective
        ):
            raise FailClosed(
                "70b-to-8b candidate changed its development-only split or objective"
            )
        mapper_sha = require_sha(
            sample_payload.get("mapper_sha256"), "candidate mapper hash"
        )
        teacher_sha = require_sha(
            sample_payload.get("teacher_manifest_sha256"),
            "candidate teacher manifest hash",
        )
        evidence.append(
            {
                "path": str(sample_manifest),
                "sha256": sha256(sample_manifest),
                "bytes": sample_manifest.stat().st_size,
            }
        )
        residual = path.parent / "checkpoint.pt"
    else:
        accuracy = payload.get("best_validation_actual_greedy_accuracy")
        epoch = payload.get("best_epoch")
        if (
            not is_number(accuracy)
            or round(float(accuracy) * 64) != correct
            or not isinstance(epoch, int)
        ):
            raise FailClosed("8b-to-1b summary does not reproduce its promotion gate")
        validation = path.parent / f"validation-epoch-{epoch:03d}.json"
        validation_payload = load_object(validation, "8b-to-1b selected validation")
        rows = validation_payload.get("results")
        stable_rows = (
            all(isinstance(row, dict) and not row.get("invalid_output") for row in rows)
            if isinstance(rows, list) and origin == "development_fallback"
            else all(
                isinstance(row, dict)
                and row.get("predicted") in {"A", "B", "C", "D"}
                and isinstance(row.get("output"), str)
                and bool(row["output"].strip())
                for row in rows
            )
            if isinstance(rows, list)
            else False
        )
        if (
            validation_payload.get("count") != 64
            or not isinstance(rows, list)
            or len(rows) != 64
        ):
            raise FailClosed(
                "8b-to-1b selected validation is not a complete 64-row gate"
            )
        if (
            candidate.get("stable") is not stable_rows
            or candidate.get("best_epoch") != epoch
            or candidate.get("choice_cross_entropy")
            != payload.get("best_validation_choice_cross_entropy")
        ):
            raise FailClosed(
                "8b-to-1b summary fields disagree with candidate artifacts"
            )
        if origin == "development_fallback":
            bounds = payload.get("promotion_bounds")
            objective = payload.get("objective")
            observed_invalid_rate = validation_payload.get("invalid_output_rate")
            if (
                not isinstance(bounds, dict)
                or not isinstance(objective, dict)
                or objective.get("name") != "full_vocab_ce"
                or bounds.get("max_invalid_rate") != 0.0
                or bounds.get("min_accuracy_gain_from_ridge") != 1 / 64
                or candidate.get("invalid_output_rate") != observed_invalid_rate
            ):
                raise FailClosed(
                    "8b-to-1b fallback objective or promotion bounds changed"
                )
            if observed_invalid_rate != 0.0 or any(
                row.get("invalid_output") is not False for row in rows
            ):
                raise FailClosed(
                    "8b-to-1b fallback invalid-output observations violate its zero bound"
                )
        evidence.append(
            {
                "path": str(validation),
                "sha256": sha256(validation),
                "bytes": validation.stat().st_size,
            }
        )
        mapper_sha = require_sha(payload.get("mapper_sha256"), "candidate mapper hash")
        if payload.get("train_indices") != [0, 319] or payload.get(
            "validation_indices"
        ) != [320, 383]:
            raise FailClosed("8b-to-1b candidate changed its frozen development split")
        teacher_sha = None
        best_checkpoint = (
            Path(str(payload.get("best_checkpoint", ""))).expanduser().resolve()
        )
        residual = path.parent / "best.pt"
        if best_checkpoint != residual.resolve():
            raise FailClosed(
                "8b-to-1b summary does not bind the expected best checkpoint"
            )
    if not residual.is_file():
        raise FailClosed(f"missing promoted residual checkpoint: {residual}")
    fallback_contract = None
    if origin == "development_fallback":
        if profile == "70b-to-8b":
            fallback_contract = validate_large_fallback_contract(
                validation_path=path,
                validation=payload,
                sample=sample_payload,
                residual=residual.resolve(),
                mapper_sha=mapper_sha,
                teacher_sha=teacher_sha,
            )
            config_record = fallback_contract["config"]
        else:
            fallback_contract = validate_small_fallback_contract(
                summary_path=path,
                summary=payload,
                validation=validation_payload,
                residual=residual.resolve(),
                mapper_sha=mapper_sha,
            )
            config_record = fallback_contract["run_manifest"]
        config_path = Path(config_record["path"])
        evidence.append(
            {
                "path": str(config_path),
                "sha256": config_record["sha256"],
                "bytes": config_path.stat().st_size,
            }
        )
    return {
        "name": name,
        "origin": origin,
        "selection": dict(candidate),
        "selection_evidence": evidence,
        "mapper_sha256": mapper_sha,
        "teacher_manifest_sha256": teacher_sha,
        "fallback_contract": fallback_contract,
        "residual": {
            "path": str(residual.resolve()),
            "sha256": sha256(residual),
            "bytes": residual.stat().st_size,
        },
    }


def choose_unambiguous(
    profile: str, section: Mapping[str, Any]
) -> dict[str, Any] | None:
    candidates = section.get("candidates")
    if not isinstance(candidates, list) or not all(
        isinstance(item, dict) for item in candidates
    ):
        raise FailClosed(f"{profile} candidates must be a list of objects")
    if section.get("complete_candidates") != len(candidates):
        raise FailClosed(f"{profile} complete candidate count is inconsistent")
    names = [item.get("name") for item in candidates]
    if any(not isinstance(name, str) for name in names) or len(set(names)) != len(
        names
    ):
        raise FailClosed(f"{profile} candidate names are missing or duplicated")
    for candidate in candidates:
        name = str(candidate["name"])
        path = Path(str(candidate.get("path", ""))).expanduser().resolve()
        if path.parent.name != name:
            raise FailClosed(
                f"{profile} candidate artifact is outside its named directory"
            )
        validate_candidate_artifact(profile, candidate)
        gate = candidate_gate(profile, candidate)
        if candidate.get("promotable") is not gate:
            raise FailClosed(
                f"{profile} candidate promotion flag disagrees with frozen gates"
            )
        correct = candidate.get("correct")
        if not isinstance(correct, int) or isinstance(correct, bool):
            raise FailClosed(f"{profile} candidate correct count is invalid")
        accuracy = candidate.get("accuracy")
        if not is_number(accuracy) or not math.isclose(
            float(accuracy), correct / 64, abs_tol=1e-12
        ):
            raise FailClosed(
                f"{profile} candidate accuracy does not match 64-row correct count"
            )
    eligible = [item for item in candidates if item.get("promotable") is True]
    winner = section.get("winner")
    if not eligible:
        if winner is not None:
            raise FailClosed(
                f"{profile} summary names a winner without a promotable candidate"
            )
        return None
    ranked = [(candidate_rank(profile, item), item) for item in eligible]
    best_rank = max(rank for rank, _item in ranked)
    best = [item for rank, item in ranked if rank == best_rank]
    if len(best) != 1:
        raise FailClosed(f"ambiguous {profile} winners share rank {best_rank}")
    if winner != best[0]:
        raise FailClosed(
            f"{profile} published winner differs from recomputed frozen winner"
        )
    return best[0]


def validate_baseline_summary(path: Path) -> dict[str, Any]:
    summary = load_object(path, "baseline selection summary")
    if summary.get("schema_version") != BASELINE_SCHEMA:
        raise FailClosed("unexpected baseline summary schema")
    if (
        summary.get("selection_only") is not True
        or summary.get("prospective_final_opened") is not False
    ):
        raise FailClosed("baseline summary is not sealed development-only evidence")
    if summary.get("waves_complete") is not True:
        raise FailClosed("baseline development waves are incomplete")
    for profile, spec in PROFILE_SPECS.items():
        section = summary.get(spec["summary_key"])
        if not isinstance(section, dict):
            raise FailClosed(f"baseline summary is missing {profile}")
        if (
            section.get("expected_candidates") != 2
            or section.get("complete_candidates") != 2
        ):
            raise FailClosed(
                f"baseline {profile} did not complete its frozen two-candidate gate"
            )
        if section.get("baseline_correct") != spec["baseline_correct"]:
            raise FailClosed(f"baseline {profile} threshold changed")
    return summary


def validate_selection_summary(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    summary = load_object(path, "development selection summary")
    schema = summary.get("schema_version")
    if schema == BASELINE_SCHEMA:
        return validate_baseline_summary(path), {
            "kind": "baseline",
            "path": str(path.resolve()),
            "sha256": sha256(path),
        }
    if schema != FALLBACK_SCHEMA:
        raise FailClosed(
            "selection summary is neither the baseline nor fallback schema"
        )
    if (
        summary.get("selection_only") is not True
        or summary.get("prospective_final_opened") is not False
    ):
        raise FailClosed("fallback summary is not sealed development-only evidence")
    if summary.get("fallback_wave_complete") is not True:
        raise FailClosed("fallback wave lacks bounded outcomes")
    fallback_root = path.resolve().parent
    run_config_path = fallback_root / "run-config.json"
    run_config = load_object(run_config_path, "fallback run configuration")
    if run_config != FALLBACK_RUN_CONFIG:
        raise FailClosed("fallback run configuration differs from the registered lanes")
    run_config_record = {
        "path": str(run_config_path),
        "sha256": sha256(run_config_path),
        "bytes": run_config_path.stat().st_size,
    }
    seal_ref = summary.get("baseline_seal")
    if not isinstance(seal_ref, dict):
        raise FailClosed("fallback summary omitted its baseline seal")
    seal_path = Path(str(seal_ref.get("path", ""))).expanduser().resolve()
    seal_record = exact_file(
        seal_path, seal_ref.get("sha256"), "fallback baseline seal"
    )
    seal = load_object(seal_path, "fallback baseline seal")
    if (
        seal.get("schema_version") != FALLBACK_SEAL_SCHEMA
        or seal.get("selection_only") is not True
        or seal.get("prospective_final_opened") is not False
        or set(seal.get("stalled_pairs", [])) != {"70b_to_8b", "8b_to_1b"}
        or seal.get("decision") != "run_parallel_fallback"
    ):
        raise FailClosed("fallback baseline seal contract mismatch")
    baseline_ref = seal.get("baseline_summary")
    if not isinstance(baseline_ref, dict):
        raise FailClosed("fallback seal omitted baseline summary provenance")
    baseline_path = Path(str(baseline_ref.get("path", ""))).expanduser().resolve()
    baseline_record = exact_file(
        baseline_path, baseline_ref.get("sha256"), "sealed baseline summary"
    )
    baseline = validate_baseline_summary(baseline_path)
    stalled_pairs = [
        key for key in ("70b_to_8b", "8b_to_1b") if baseline[key].get("winner") is None
    ]
    if (
        set(stalled_pairs) != {"70b_to_8b", "8b_to_1b"}
        or seal.get("stalled_pairs") != stalled_pairs
    ):
        raise FailClosed(
            "fallback seal does not reproduce the jointly stalled baseline"
        )
    if (
        Path(str(seal.get("baseline_run_root", ""))).resolve()
        != Path(str(baseline.get("run_root", ""))).resolve()
    ):
        raise FailClosed("fallback seal baseline run root mismatch")
    for field in (
        "selected_nf4_mapper",
        "small_pair_mapper",
        "teacher_manifest",
        "development_data",
    ):
        record = seal.get(field)
        if not isinstance(record, dict):
            raise FailClosed(f"fallback seal omitted {field}")
        exact_file(Path(str(record.get("path", ""))), record.get("sha256"), field)
    teacher_record = seal["teacher_manifest"]
    teacher_payload = load_object(
        Path(str(teacher_record["path"])), "sealed teacher manifest"
    )
    if teacher_payload.get("indices") != [0, 383]:
        raise FailClosed("fallback teacher manifest is not bounded to rows 0-383")
    expected_artifacts = {
        key: [
            {
                "name": candidate["name"],
                "path": str(Path(candidate["path"]).resolve()),
                "sha256": candidate["sha256"],
            }
            for candidate in baseline[key]["candidates"]
        ]
        for key in ("70b_to_8b", "8b_to_1b")
    }
    if seal.get("candidate_artifacts") != expected_artifacts:
        raise FailClosed("fallback seal candidate set differs from sealed baseline")
    verified_outcomes: dict[str, dict[str, Any]] = {}
    for profile, spec in PROFILE_SPECS.items():
        section = summary.get(spec["summary_key"])
        if not isinstance(section, dict):
            raise FailClosed(f"fallback summary is missing {profile}")
        if (
            section.get("minimum_baseline_candidates") != 2
            or section.get("registered_candidate_capacity") != "unbounded"
        ):
            raise FailClosed(f"fallback {profile} registration contract changed")
        if section.get("baseline_correct") != spec["baseline_correct"]:
            raise FailClosed(f"fallback {profile} threshold changed")
        candidates = section.get("candidates")
        if (
            not isinstance(candidates, list)
            or section.get("complete_candidates") != len(candidates)
            or len(candidates) < 2
        ):
            raise FailClosed(f"fallback {profile} candidate set is incomplete")
        baseline_candidates = [
            dict(candidate, origin="baseline")
            for candidate in baseline[spec["summary_key"]]["candidates"]
        ]
        if candidates[:2] != baseline_candidates or any(
            candidate.get("origin") != "development_fallback"
            for candidate in candidates[2:]
            if isinstance(candidate, dict)
        ):
            raise FailClosed(
                f"fallback {profile} does not preserve the sealed baseline set"
            )
        fallback_candidates = candidates[2:]
        if len(fallback_candidates) > 1:
            raise FailClosed(
                f"fallback {profile} registered more than its one fixed lane"
            )
        expected_output = (fallback_root / FALLBACK_OUTPUT_NAMES[profile]).resolve()
        for candidate in fallback_candidates:
            candidate_path = Path(str(candidate.get("path", ""))).expanduser().resolve()
            if candidate_path.parent != expected_output:
                raise FailClosed(
                    f"fallback {profile} candidate is outside its registered output"
                )
        candidate_file = expected_output / (
            "validation.json" if profile == "70b-to-8b" else "summary.json"
        )
        if bool(fallback_candidates) is not candidate_file.is_file():
            raise FailClosed(
                f"fallback {profile} candidate set disagrees with its persisted output"
            )
        expected_mapper = seal[
            "selected_nf4_mapper" if profile == "70b-to-8b" else "small_pair_mapper"
        ]["sha256"]
        for candidate in candidates:
            reconciled = validate_candidate_artifact(profile, candidate)
            if reconciled["mapper_sha256"] != expected_mapper:
                raise FailClosed(
                    f"fallback {profile} candidate changed its sealed mapper"
                )
            if (
                profile == "70b-to-8b"
                and reconciled["teacher_manifest_sha256"] != teacher_record["sha256"]
            ):
                raise FailClosed(
                    "fallback 70b-to-8b candidate changed its sealed teacher manifest"
                )
            fallback_contract = reconciled.get("fallback_contract")
            fallback_data = (
                fallback_contract.get("development_data", {})
                if isinstance(fallback_contract, dict)
                else {}
            )
            if candidate.get("origin") == "development_fallback" and (
                not isinstance(fallback_contract, dict)
                or Path(str(fallback_data.get("path", ""))).resolve()
                != Path(str(seal["development_data"]["path"])).resolve()
                or fallback_data.get("sha256") != seal["development_data"]["sha256"]
            ):
                raise FailClosed(
                    f"fallback {profile} candidate changed its sealed development data"
                )
        outcome = section.get("fallback_outcome")
        if (
            not isinstance(outcome, dict)
            or outcome.get("schema_version") != FALLBACK_OUTCOME_SCHEMA
            or outcome.get("lane") != spec["summary_key"]
            or outcome.get("bounded_outcome") is not True
            or outcome.get("development_rows_only") is not True
            or outcome.get("prospective_final_opened") is not False
        ):
            raise FailClosed(f"fallback {profile} outcome is not bounded and sealed")
        output_dir = Path(str(outcome.get("output_dir", ""))).expanduser().resolve()
        if output_dir != expected_output:
            raise FailClosed(
                f"fallback {profile} outcome changed its registered output"
            )
        if outcome.get("artifacts") != directory_records(output_dir):
            raise FailClosed(f"fallback {profile} outcome artifact seal is incomplete")
        state = outcome.get("state")
        exit_code = outcome.get("exit_code")
        if state == "complete":
            if (
                exit_code != 0
                or outcome.get("reason") is not None
                or not candidate_file.is_file()
            ):
                raise FailClosed(f"fallback {profile} complete outcome is inconsistent")
        elif state == "bounded_early_stop":
            marker = load_object(
                output_dir / "early-stop.json", f"fallback {profile} early stop"
            )
            if (
                not isinstance(exit_code, int)
                or isinstance(exit_code, bool)
                or exit_code == 0
                or marker.get("status") != "stopped"
                or not marker.get("stop_reason")
                or outcome.get("reason") != marker.get("stop_reason")
            ):
                raise FailClosed(
                    f"fallback {profile} early-stop outcome is inconsistent"
                )
        else:
            raise FailClosed(f"fallback {profile} outcome state is not bounded")
        verified_outcomes[profile] = dict(outcome)
    provenance = {
        "kind": "fallback",
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "baseline_seal": seal_record,
        "baseline_summary": baseline_record,
        "fallback_run_config": run_config_record,
        "fallback_outcomes": verified_outcomes,
    }
    return summary, provenance


def validate_governance(repo: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    paths = {name: (repo / relative).resolve() for name, relative in TOOL_PATHS.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FailClosed("missing pinned campaign files: " + ", ".join(missing))
    plan = load_object(paths["evaluation_plan"], "evaluation plan")
    amendment = load_object(paths["evaluation_amendment"], "evaluation amendment")
    if amendment.get("parent_plan", {}).get("sha256") != sha256(
        paths["evaluation_plan"]
    ):
        raise FailClosed("evaluation amendment does not bind the current parent plan")
    latency = amendment.get("latency", {})
    scoring = amendment.get("quality_scoring", {})
    if (
        latency.get("output_lengths") != list(TOKEN_LENGTHS)
        or latency.get("warmups") != WARMUPS
        or latency.get("repetitions") != REPETITIONS
    ):
        raise FailClosed(
            "governing latency amendment is not the required 3x12 four-length contract"
        )
    if not isinstance(scoring.get("commit"), str) or not isinstance(
        scoring.get("files"), dict
    ):
        raise FailClosed("governing amendment lacks pinned official scorer provenance")
    prospective = plan.get("prospective_nightly_final", {})
    if (
        prospective.get("primary_subsets") != list(SUBSETS)
        or prospective.get("rows_per_subset") != ROWS_PER_SUBSET
    ):
        raise FailClosed(
            "evaluation plan is not the preregistered 192-row primary sample"
        )
    records = {
        name: {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}
        for name, path in paths.items()
    }
    return {
        "evaluation_plan": records["evaluation_plan"],
        "evaluation_amendment": records["evaluation_amendment"],
        "official_scorer": {
            "repository": scoring.get("repository"),
            "commit": scoring.get("commit"),
            "source_sha256": scoring.get("files"),
        },
    }, records


def freeze(args: argparse.Namespace) -> dict[str, Any]:
    repo = args.repo.expanduser().resolve()
    summary_path = args.selection_summary.expanduser().resolve()
    summary, summary_provenance = validate_selection_summary(summary_path)
    governance, sources = validate_governance(repo)
    mappers = {
        "70b-to-8b": args.mapper_70b_to_8b.expanduser().resolve(),
        "8b-to-1b": args.mapper_8b_to_1b.expanduser().resolve(),
    }
    selected: dict[str, dict[str, Any]] = {}
    promotion_payloads: dict[str, dict[str, Any]] = {}
    for profile, spec in PROFILE_SPECS.items():
        section = summary[spec["summary_key"]]
        winner = choose_unambiguous(profile, section)
        if winner is None:
            continue
        candidate = validate_candidate_artifact(profile, winner)
        mapper_path = mappers[profile]
        if not mapper_path.is_file():
            raise FailClosed(f"missing {profile} mapper: {mapper_path}")
        mapper_sha = sha256(mapper_path)
        if mapper_sha != candidate["mapper_sha256"]:
            raise FailClosed(f"{profile} mapper does not match the selected candidate")
        if profile == "8b-to-1b" and mapper_sha != SMALL_MAPPER_SHA256:
            raise FailClosed(
                "8b-to-1b mapper does not match the evaluator's frozen hash"
            )
        mapper = {
            "path": str(mapper_path),
            "sha256": mapper_sha,
            "bytes": mapper_path.stat().st_size,
        }
        candidate["mapper"] = mapper
        promotion_payloads[profile] = {
            "schema_version": PROMOTION_SCHEMA,
            "status": "promoted",
            "frozen_at_utc": utc_now(),
            "profile": profile,
            "arms": spec["arms"],
            "models": spec["models"],
            "candidate_name": candidate["name"],
            "candidate_origin": candidate["origin"],
            "selection_summary_sha256": summary_provenance["sha256"],
            "selection_artifact_sha256": candidate["selection_evidence"][0]["sha256"],
            "mapper_sha256": mapper_sha,
            "residual_sha256": candidate["residual"]["sha256"],
            "development_gate": {
                "correct": winner["correct"],
                "accuracy": winner.get("accuracy"),
                "stable": winner["stable"],
                "baseline_correct": spec["baseline_correct"],
                "tie_breaker": (
                    {
                        "mean_residual_source_teacher_kl": winner.get(
                            "mean_residual_source_teacher_kl"
                        ),
                        "mean_ridge_source_teacher_kl": winner.get(
                            "mean_ridge_source_teacher_kl"
                        ),
                    }
                    if profile == "70b-to-8b"
                    else {"choice_cross_entropy": winner.get("choice_cross_entropy")}
                ),
            },
            "prospective_content_opened": False,
        }
        selected[profile] = candidate
    if not selected:
        raise FailClosed(
            "no profile has an unambiguous candidate that passes frozen development gates"
        )

    lock_dir = args.lock_dir.expanduser().resolve()
    if lock_dir.exists():
        raise FileExistsError(f"refusing to reuse lock directory: {lock_dir}")
    baseline_path = Path(
        summary_provenance.get("baseline_summary", summary_provenance)["path"]
    )
    freeze_marker = baseline_path.with_name("prospective-promotion-freeze.json")
    try:
        write_new_json(
            freeze_marker,
            {
                "schema_version": "ultravox-postselection-promotion-freeze/v1",
                "status": "selection_consumed_before_prospective_materialization",
                "frozen_at_utc": utc_now(),
                "baseline_summary": {
                    "path": str(baseline_path),
                    "sha256": sha256(baseline_path),
                },
                "selection_summary": summary_provenance,
                "profiles": sorted(selected),
                "intended_lock_dir": str(lock_dir),
                "prospective_content_opened": False,
            },
        )
    except FileExistsError as error:
        raise FailClosed(
            "this baseline campaign has already minted a promotion lock"
        ) from error
    lock_dir.mkdir(parents=True, exist_ok=False)
    promotion_records: dict[str, dict[str, Any]] = {}
    for profile, payload in promotion_payloads.items():
        path = lock_dir / f"promotion-{profile}.json"
        write_new_json(path, payload)
        promotion_records[profile] = {
            "path": str(path),
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        }
        selected[profile]["promotion_record"] = promotion_records[profile]
    lock = {
        "schema_version": LOCK_SCHEMA,
        "status": "locked_before_prospective_materialization",
        "locked_at_utc": utc_now(),
        "selection_summary": summary_provenance,
        "selection_freeze": {
            "path": str(freeze_marker),
            "sha256": sha256(freeze_marker),
        },
        "governance": governance,
        "source_files": sources,
        "profiles": selected,
        "profile_count": len(selected),
        "prospective": {
            "materialized": False,
            "content_opened": False,
            "dataset": {"id": DATASET_ID, "revision": DATASET_REVISION},
            "subsets": list(SUBSETS),
            "rows_per_subset": ROWS_PER_SUBSET,
            "row_count": ROWS_PER_SUBSET * len(SUBSETS),
            "selection_prefix": SELECTION_PREFIX,
        },
        "latency_contract": {
            "arms": ["native_small", "transfer", "native_large"],
            "lengths": list(TOKEN_LENGTHS),
            "warmups": WARMUPS,
            "repetitions": REPETITIONS,
            "candidate_scope": (
                "locked mapper plus residual checkpoint; residual compute included "
                "in transfer timing"
            ),
        },
    }
    lock_path = lock_dir / "promotion-lock.json"
    write_new_json(lock_path, lock)
    lock_sha = sha256(lock_path)
    sidecar = lock_dir / "promotion-lock.json.sha256"
    with sidecar.open("x") as handle:
        handle.write(f"{lock_sha}  promotion-lock.json\n")
        handle.flush()
        os.fsync(handle.fileno())
    result = {"lock": str(lock_path), "sha256": lock_sha, "profiles": sorted(selected)}
    print(json.dumps(result, sort_keys=True))
    return result


def verify_lock(lock_path: Path, expected_sha: str) -> dict[str, Any]:
    lock_path = lock_path.expanduser().resolve()
    expected_sha = require_sha(expected_sha, "promotion lock hash")
    if sha256(lock_path) != expected_sha:
        raise FailClosed("promotion lock hash mismatch")
    lock = load_object(lock_path, "promotion lock")
    if (
        lock.get("schema_version") != LOCK_SCHEMA
        or lock.get("status") != "locked_before_prospective_materialization"
    ):
        raise FailClosed("promotion lock schema or status mismatch")
    prospective = lock.get("prospective")
    if (
        not isinstance(prospective, dict)
        or prospective.get("materialized") is not False
        or prospective.get("content_opened") is not False
    ):
        raise FailClosed("promotion lock was not created before prospective access")
    profiles = lock.get("profiles")
    if (
        not isinstance(profiles, dict)
        or not profiles
        or len(profiles) > 2
        or set(profiles) - set(PROFILE_SPECS)
    ):
        raise FailClosed("promotion lock must contain one or two known profiles")
    if lock.get("profile_count") != len(profiles):
        raise FailClosed("promotion lock profile count mismatch")
    for _name, record in lock.get("source_files", {}).items():
        exact_file(
            Path(str(record.get("path", ""))),
            record.get("sha256"),
            "locked source file",
        )
    summary = lock.get("selection_summary", {})
    exact_file(
        Path(str(summary.get("path", ""))),
        summary.get("sha256"),
        "locked selection summary",
    )
    if summary.get("kind") == "fallback":
        for key in ("baseline_seal", "baseline_summary", "fallback_run_config"):
            record = summary.get(key)
            if not isinstance(record, dict):
                raise FailClosed(f"locked fallback provenance omitted {key}")
            exact_file(
                Path(str(record.get("path", ""))),
                record.get("sha256"),
                f"locked fallback {key}",
            )
        outcomes = summary.get("fallback_outcomes")
        if not isinstance(outcomes, dict) or set(outcomes) != set(PROFILE_SPECS):
            raise FailClosed("locked fallback outcome provenance is incomplete")
        for profile, outcome in outcomes.items():
            if not isinstance(outcome, dict) or not isinstance(
                outcome.get("artifacts"), list
            ):
                raise FailClosed(f"locked fallback {profile} outcome is malformed")
            for artifact in outcome["artifacts"]:
                if not isinstance(artifact, dict):
                    raise FailClosed(f"locked fallback {profile} artifact is malformed")
                exact_file(
                    Path(str(artifact.get("path", ""))),
                    artifact.get("sha256"),
                    f"locked fallback {profile} artifact",
                )
    freeze_ref = lock.get("selection_freeze", {})
    freeze_path = Path(str(freeze_ref.get("path", "")))
    exact_file(freeze_path, freeze_ref.get("sha256"), "selection freeze marker")
    freeze_marker = load_object(freeze_path, "selection freeze marker")
    if (
        freeze_marker.get("schema_version")
        != "ultravox-postselection-promotion-freeze/v1"
        or freeze_marker.get("status")
        != "selection_consumed_before_prospective_materialization"
        or freeze_marker.get("selection_summary") != summary
        or freeze_marker.get("profiles") != sorted(profiles)
        or Path(str(freeze_marker.get("intended_lock_dir", ""))).resolve()
        != lock_path.parent
        or freeze_marker.get("prospective_content_opened") is not False
    ):
        raise FailClosed("selection freeze marker does not match the promotion lock")
    for profile, candidate in profiles.items():
        spec = PROFILE_SPECS[profile]
        exact_file(
            Path(candidate["mapper"]["path"]),
            candidate["mapper"]["sha256"],
            f"{profile} mapper",
        )
        exact_file(
            Path(candidate["residual"]["path"]),
            candidate["residual"]["sha256"],
            f"{profile} residual",
        )
        for evidence in candidate["selection_evidence"]:
            exact_file(
                Path(evidence["path"]),
                evidence["sha256"],
                f"{profile} selection evidence",
            )
        fallback_contract = candidate.get("fallback_contract")
        if isinstance(fallback_contract, dict):
            development_data = fallback_contract.get("development_data")
            if not isinstance(development_data, dict):
                raise FailClosed(
                    f"{profile} fallback contract omitted development data"
                )
            exact_file(
                Path(str(development_data.get("path", ""))),
                development_data.get("sha256"),
                f"{profile} fallback development data",
            )
        promotion_ref = candidate.get("promotion_record", {})
        exact_file(
            Path(str(promotion_ref.get("path", ""))),
            promotion_ref.get("sha256"),
            f"{profile} promotion record",
        )
        promotion = load_object(
            Path(promotion_ref["path"]), f"{profile} promotion record"
        )
        expected = {
            "schema_version": PROMOTION_SCHEMA,
            "status": "promoted",
            "profile": profile,
            "arms": spec["arms"],
            "models": spec["models"],
            "mapper_sha256": candidate["mapper"]["sha256"],
            "residual_sha256": candidate["residual"]["sha256"],
        }
        if any(promotion.get(key) != value for key, value in expected.items()):
            raise FailClosed(
                f"{profile} promotion record no longer authorizes its exact candidate"
            )
    return lock


def row_selection_sha(subset: str, identity: str) -> str:
    return hashlib.sha256(
        f"{SELECTION_PREFIX}|{subset}|{identity}".encode()
    ).hexdigest()


def validate_manifest(path: Path) -> tuple[dict[str, Any], str]:
    manifest = load_object(path, "prospective manifest")
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA
        or manifest.get("content_opened") is not False
        or manifest.get("metadata_only") is not True
    ):
        raise FailClosed(
            "prospective manifest is not the metadata-only preregistered schema"
        )
    if (
        manifest.get("dataset_id") != DATASET_ID
        or manifest.get("dataset_revision") != DATASET_REVISION
        or manifest.get("selection_prefix") != SELECTION_PREFIX
    ):
        raise FailClosed("prospective manifest dataset or selection rule changed")
    if manifest.get("rows_per_subset") != ROWS_PER_SUBSET or set(
        manifest.get("subsets", {})
    ) != set(SUBSETS):
        raise FailClosed(
            "prospective manifest is not exactly the committed 192-row subset contract"
        )
    identities: list[str] = []
    for subset in SUBSETS:
        section = manifest["subsets"][subset]
        rows = section.get("selected_rows")
        if not isinstance(rows, list) or len(rows) != ROWS_PER_SUBSET:
            raise FailClosed(
                f"prospective manifest does not contain exactly 64 {subset} rows"
            )
        for row in rows:
            identity = row.get("identity") if isinstance(row, dict) else None
            if not isinstance(identity, str) or not identity.startswith(f"{subset}/"):
                raise FailClosed(f"invalid {subset} row identity")
            if row.get("selection_sha256") != row_selection_sha(subset, identity):
                raise FailClosed(
                    f"{subset} row violates the preregistered selection function"
                )
            identities.append(identity)
    if len(identities) != 192 or len(set(identities)) != 192:
        raise FailClosed("prospective manifest identities are incomplete or duplicated")
    return manifest, sha256(path)


def validate_runtime_compatibility(lock: Mapping[str, Any]) -> None:
    """Require reviewed profile-aware evaluator and latency capabilities."""

    latency = Path(lock["source_files"]["latency"]["path"])
    latency_tree = ast.parse(latency.read_text(), filename=str(latency))
    latency_capability = [
        node.value.value
        for node in latency_tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name)
            and target.id == "LATENCY_RESIDUAL_PROFILE_SCHEMA"
            for target in node.targets
        )
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    ]
    latency_functions = {
        node.name: node
        for node in latency_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    parse = latency_functions.get("parse_args")
    run = latency_functions.get("run")
    transfer = latency_functions.get("_transfer_trial")
    cli_flags = {
        call.args[0].value
        for call in ast.walk(parse) if parse is not None
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "add_argument"
        and call.args
        and isinstance(call.args[0], ast.Constant)
        and isinstance(call.args[0].value, str)
    }
    run_calls = [
        node
        for node in ast.walk(run) if run is not None
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    residual_preflight = [
        node.lineno for node in run_calls if node.func.id == "load_validated_residual"
    ]
    data_access = [node.lineno for node in run_calls if node.func.id == "_load_audio"]
    timed_residual_calls = [
        node
        for node in ast.walk(transfer) if transfer is not None
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_apply_residual"
    ]
    if (
        latency_capability != ["ultravox-latency-residual-profiles/v1"]
        or not {"--mapper-sha256", "--residual", "--residual-sha256"}.issubset(
            cli_flags
        )
        or len(residual_preflight) != 1
        or len(data_access) != 1
        or residual_preflight[0] >= data_access[0]
        or len(timed_residual_calls) != 1
    ):
        raise FailClosed(
            "locked latency runner lacks reviewed profile-aware residual support"
        )

    if "8b-to-1b" not in lock["profiles"]:
        return
    evaluator = Path(lock["source_files"]["evaluator"]["path"])
    tree = ast.parse(evaluator.read_text(), filename=str(evaluator))
    capability = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name)
            and target.id == "PROSPECTIVE_RESIDUAL_PROFILE_SCHEMA"
            for target in node.targets
        )
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    ]
    loaders = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "_load_residual"
    ]
    run_finals = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "run_final"
    ]
    if len(loaders) != 1 or len(run_finals) != 1:
        raise FailClosed("locked evaluator has an ambiguous residual-loader contract")
    parameters = {argument.arg for argument in loaders[0].args.args}
    parameters.update(argument.arg for argument in loaders[0].args.kwonlyargs)
    profile_calls = [
        node
        for node in ast.walk(run_finals[0])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_load_residual"
        and any(
            keyword.arg == "campaign"
            and isinstance(keyword.value, ast.Name)
            and keyword.value.id == "campaign"
            for keyword in node.keywords
        )
    ]
    if (
        capability != ["ultravox-prospective-residual-profiles/v1"]
        or "campaign" not in parameters
        or len(profile_calls) != 1
    ):
        raise FailClosed(
            "locked evaluator lacks the reviewed profile-aware 8b-to-1b residual "
            "capability; refusing before prospective manifest materialization"
        )


def validate_official_checkout(lock: Mapping[str, Any], checkout: Path) -> None:
    official = lock.get("governance", {}).get("official_scorer", {})
    expected_commit = official.get("commit")
    source_hashes = official.get("source_sha256")
    if not isinstance(expected_commit, str) or not isinstance(source_hashes, dict):
        raise FailClosed("promotion lock lacks official scorer provenance")
    try:
        completed = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise FailClosed("cannot verify the official VoiceBench checkout") from error
    if completed.stdout.strip() != expected_commit:
        raise FailClosed("official VoiceBench checkout commit mismatch")
    for relative, expected_sha in source_hashes.items():
        if not isinstance(relative, str):
            raise FailClosed("official scorer path is not a string")
        exact_file(
            checkout / relative,
            expected_sha,
            f"official scorer source {relative}",
        )


def process_parent_pid(pid: int, label: str) -> int:
    try:
        completed = subprocess.run(
            ["ps", "-o", "ppid=", "-p", str(pid)],
            check=True,
            capture_output=True,
            text=True,
        )
        parent = int(completed.stdout.strip())
    except (OSError, subprocess.CalledProcessError, TypeError, ValueError) as error:
        raise FailClosed(f"cannot verify {label} parent process") from error
    if parent <= 0:
        raise FailClosed(f"invalid {label} parent process")
    return parent


def validate_active_lease(
    lock: Mapping[str, Any], ready_path: Path, guard_pid: int
) -> dict[str, Any]:
    ready_path = ready_path.expanduser().resolve()
    record = load_object(ready_path, "active dual-GPU lease")
    lease_pid = record.get("pid")
    owner_pgid = record.get("owner_pgid")
    parent_pid = record.get("parent_pid")
    # The lease handoff protocol replaced the original single allocation field
    # with explicit initial/current fields.  At this pre-worker boundary the
    # current allocation must still be the one-byte sentinel.  Retain support
    # for already reviewed legacy readiness records, but fail closed if either
    # schema reports any larger live reservation.
    legacy_allocation = record.get("allocation_bytes_per_gpu")
    initial_allocation = record.get("allocation_initial_bytes_per_gpu")
    current_allocation = record.get("allocation_current_bytes_per_gpu")
    allocation_contract_valid = (
        legacy_allocation == 1
        if legacy_allocation is not None
        else initial_allocation == PROSPECTIVE_LEASE_RESERVATION_BYTES
        and current_allocation == PROSPECTIVE_LEASE_RESERVATION_BYTES
    )
    if (
        record.get("devices") != [0, 1]
        or not allocation_contract_valid
        or not isinstance(lease_pid, int)
        or lease_pid <= 0
        or owner_pgid != os.getpgrp()
        or parent_pid != os.getppid()
        or owner_pgid != parent_pid
    ):
        raise FailClosed("active dual-GPU lease ancestry or device contract mismatch")
    if not isinstance(guard_pid, int) or isinstance(guard_pid, bool) or guard_pid <= 0:
        raise FailClosed("continuous lease guard PID is invalid")
    if guard_pid in {lease_pid, parent_pid, os.getpid()}:
        raise FailClosed("continuous lease guard must be a distinct witness process")
    try:
        os.kill(lease_pid, 0)
        os.kill(guard_pid, 0)
    except OSError as error:
        raise FailClosed(
            "dual-GPU lease or continuous guard process is not alive"
        ) from error
    try:
        lease_pgid = os.getpgid(lease_pid)
        guard_pgid = os.getpgid(guard_pid)
    except OSError as error:
        raise FailClosed("cannot verify lease and guard process groups") from error
    lease_parent = process_parent_pid(lease_pid, "dual-GPU lease")
    guard_parent = process_parent_pid(guard_pid, "continuous lease guard")
    if lease_pgid != owner_pgid or lease_parent != parent_pid:
        raise FailClosed("live dual-GPU lease process ancestry mismatch")
    if guard_pgid != owner_pgid or guard_parent != parent_pid:
        raise FailClosed("continuous lease guard process ancestry mismatch")
    helper = lock.get("source_files", {}).get("lease_helper")
    if not isinstance(helper, dict):
        raise FailClosed("promotion lock omitted the dual-GPU lease helper")
    exact_file(Path(str(helper.get("path", ""))), helper.get("sha256"), "lease helper")
    return record


def resolve_python_executable(path: Path) -> str:
    """Return an executable path without dereferencing a virtualenv symlink."""
    expanded = path.expanduser()
    argument = str(expanded)
    candidate = (
        shutil.which(argument)
        if not expanded.is_absolute()
        else os.path.abspath(argument)
    )
    if candidate is None or not Path(candidate).is_file():
        raise FailClosed(f"Python executable not found: {argument}")
    return candidate


def consume_lock_once(lock_path: Path, lock_sha: str, run_root: Path) -> Path:
    consumption = lock_path.with_name("promotion-lock.consumed.json")
    try:
        write_new_json(
            consumption,
            {
                "schema_version": "ultravox-postselection-lock-consumption/v1",
                "status": "consumed_before_manifest_materialization",
                "consumed_at_utc": utc_now(),
                "lock": {"path": str(lock_path), "sha256": lock_sha},
                "run_root": str(run_root),
                "owner_pid": os.getpid(),
                "owner_pgid": os.getpgrp(),
            },
        )
    except FileExistsError as error:
        raise FailClosed(
            "promotion lock has already been consumed; refusing every second run root"
        ) from error
    return consumption


def update_state(path: Path, state: dict[str, Any]) -> None:
    state["updated_at_utc"] = utc_now()
    atomic_json(path, state)


def run_command(
    command: Sequence[str], *, cwd: Path, env: Mapping[str, str], log_path: Path
) -> None:
    with log_path.open("x") as log:
        completed = subprocess.run(
            list(command),
            cwd=cwd,
            env=dict(env),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if completed.returncode != 0:
        raise FailClosed(
            f"command failed with exit {completed.returncode}; see {log_path}"
        )


def phase(
    state_path: Path,
    state: dict[str, Any],
    name: str,
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    log_path: Path,
) -> None:
    if any(item.get("name") == name for item in state["phases"]):
        raise FailClosed(f"refusing to launch phase more than once: {name}")
    record = {
        "name": name,
        "status": "started",
        "started_at_utc": utc_now(),
        "command": list(command),
        "log": str(log_path),
    }
    state["phases"].append(record)
    update_state(state_path, state)
    try:
        run_command(command, cwd=cwd, env=env, log_path=log_path)
    except BaseException:
        record["status"] = "failed"
        record["finished_at_utc"] = utc_now()
        update_state(state_path, state)
        raise
    record["status"] = "completed"
    record["finished_at_utc"] = utc_now()
    update_state(state_path, state)


def validate_evaluation(
    output_dir: Path, profile: str, candidate: Mapping[str, Any], manifest_sha: str
) -> None:
    result = load_object(output_dir / "RESULT.json", f"{profile} prospective result")
    spec = PROFILE_SPECS[profile]
    if (
        result.get("schema_version") != RUN_SCHEMA
        or result.get("status") != "completed"
    ):
        raise FailClosed(f"{profile} prospective evaluation did not complete")
    if (
        result.get("manifest", {}).get("sha256") != manifest_sha
        or result.get("contract", {}).get("profile") != profile
        or result.get("contract", {}).get("arms") != spec["arms"]
    ):
        raise FailClosed(f"{profile} prospective result contract mismatch")
    actual = result.get("candidate", {})
    if (
        actual.get("mapper_sha256") != candidate["mapper"]["sha256"]
        or actual.get("residual_sha256") != candidate["residual"]["sha256"]
    ):
        raise FailClosed(f"{profile} prospective result used a different candidate")
    promotion = actual.get("promotion")
    if profile == "70b-to-8b":
        if promotion is not None:
            raise FailClosed(
                "70b-to-8b evaluator unexpectedly changed its direct-candidate contract"
            )
    elif (
        not isinstance(promotion, dict)
        or promotion.get("sha256") != candidate["promotion_record"]["sha256"]
    ):
        raise FailClosed("8b-to-1b evaluator did not bind the locked promotion record")
    rows_path = output_dir / "rows.jsonl"
    if not rows_path.is_file() or result.get("rows_jsonl_sha256") != sha256(rows_path):
        raise FailClosed(f"{profile} generated row artifact hash mismatch")
    with rows_path.open() as handle:
        count = sum(1 for line in handle if line.strip())
    if count != 192:
        raise FailClosed(
            f"{profile} prospective evaluation did not emit exactly 192 rows"
        )


def validate_score(
    path: Path, profile: str, candidate: Mapping[str, Any], manifest_sha: str
) -> None:
    score = load_object(path, f"{profile} official scores")
    spec = PROFILE_SPECS[profile]
    if (
        score.get("schema_version") != SCORE_SCHEMA
        or score.get("manifest_sha256") != manifest_sha
    ):
        raise FailClosed(f"{profile} official score identity mismatch")
    if score.get("contract", {}).get("arms") != spec["arms"]:
        raise FailClosed(f"{profile} official scorer arm semantics mismatch")
    scored_candidate = score.get("candidate", {})
    if (
        scored_candidate.get("mapper_sha256") != candidate["mapper"]["sha256"]
        or scored_candidate.get("residual_sha256") != candidate["residual"]["sha256"]
    ):
        raise FailClosed(f"{profile} official scores refer to a different candidate")
    if len(score.get("rows", [])) != 192:
        raise FailClosed(f"{profile} official scores are incomplete")


def validate_latency(path: Path, profile: str, candidate: Mapping[str, Any]) -> None:
    result = load_object(path, f"{profile} latency result")
    contract = result.get("contract", {})
    integrity = result.get("integrity", {})
    if (
        result.get("schema_version") != LATENCY_SCHEMA
        or result.get("status") != "complete"
    ):
        raise FailClosed(f"{profile} latency run did not complete")
    if contract.get("profile") != profile or contract.get("arms") != [
        "native_small",
        "transfer",
        "native_large",
    ]:
        raise FailClosed(f"{profile} latency arm semantics mismatch")
    if (
        contract.get("generated_token_lengths") != list(TOKEN_LENGTHS)
        or contract.get("warmups_per_arm_and_length") != WARMUPS
        or contract.get("repetitions_per_arm_and_length") != REPETITIONS
        or contract.get("transfer_residual_enabled") is not True
        or contract.get("residual_compute_included_in_transfer_timing") is not True
    ):
        raise FailClosed(f"{profile} latency replication contract mismatch")
    pins = result.get("pins", {})
    if pins.get("mapper_file_sha256") != candidate["mapper"]["sha256"]:
        raise FailClosed(f"{profile} latency run used a different mapper")
    if pins.get("residual_file_sha256") != candidate["residual"]["sha256"]:
        raise FailClosed(f"{profile} latency run used a different residual")
    metadata = pins.get("residual_metadata")
    expected_geometry = (32, 8, 128) if profile == "70b-to-8b" else (16, 8, 64)
    mapper_digest = metadata.get("mapper_digest") if isinstance(metadata, dict) else None
    if (
        not isinstance(metadata, dict)
        or metadata.get("format_version")
        != "real-kv-residual-rollout-checkpoint-v5"
        or metadata.get("base_mode") != "ridge"
        or metadata.get("source_teacher_pin") != pinned_model(profile, "source")
        or metadata.get("target_decoder_pin") != pinned_model(profile, "target")
        or not isinstance(mapper_digest, str)
        or len(mapper_digest) != 64
        or any(character not in "0123456789abcdef" for character in mapper_digest)
        or tuple(
            metadata.get("architecture", {}).get(field)
            for field in ("layers", "heads", "head_dim")
        )
        != expected_geometry
    ):
        raise FailClosed(f"{profile} latency residual provenance mismatch")
    if (
        integrity.get("actual_warmup_trial_count") != 36
        or integrity.get("actual_measured_trial_count") != 144
        or integrity.get("all_forced_token_counts_exact") is not True
        or integrity.get("all_summary_cells_present") is not True
    ):
        raise FailClosed(f"{profile} latency matrix is incomplete")


def execute(args: argparse.Namespace) -> dict[str, Any]:
    lock_path = args.lock.expanduser().resolve()
    lock = verify_lock(lock_path, args.lock_sha256)
    if args.execute_final != EXECUTION_CONFIRMATION:
        raise FailClosed(f"--execute-final must equal {EXECUTION_CONFIRMATION!r}")
    validate_runtime_compatibility(lock)
    repo = Path(lock["source_files"]["evaluator"]["path"]).parents[3]
    data_root = args.data_root.expanduser().resolve()
    audio = args.latency_audio_file.expanduser().resolve()
    checkout = args.voicebench_checkout.expanduser().resolve()
    if not data_root.is_dir() or not audio.is_file() or not checkout.is_dir():
        raise FailClosed(
            "data root, non-prospective latency audio, and VoiceBench checkout must exist"
        )
    validate_official_checkout(lock, checkout)
    try:
        audio.relative_to(data_root)
    except ValueError:
        pass
    else:
        raise FailClosed(
            "latency audio must be outside the prospective VoiceBench data root"
        )
    python = resolve_python_executable(args.python)
    run_root = args.run_root.expanduser().resolve()
    if run_root.exists():
        raise FileExistsError(f"refusing to reuse run root: {run_root}")
    lease = validate_active_lease(lock, args.lease_ready, args.lease_guard_pid)
    consumption = consume_lock_once(lock_path, args.lock_sha256, run_root)
    run_root.mkdir(parents=True, exist_ok=False)
    state_path = run_root / "execution-state.json"
    state: dict[str, Any] = {
        "schema_version": STATE_SCHEMA,
        "status": "started_non_resumable",
        "started_at_utc": utc_now(),
        "lock": {"path": str(lock_path), "sha256": args.lock_sha256},
        "lock_consumption": {
            "path": str(consumption),
            "sha256": sha256(consumption),
        },
        "gpu_lease": lease,
        "phases": [],
        "prospective_content_opened": False,
    }
    write_new_json(state_path, state)
    env = dict(os.environ)
    research_path = str(repo / "research")
    env["PYTHONPATH"] = research_path + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    manifest_path = run_root / "voicebench-192-manifest.json"
    materializer = lock["source_files"]["materializer"]["path"]
    try:
        command = [
            python,
            materializer,
            "--data-root",
            str(data_root),
            "--output",
            str(manifest_path),
        ]
        phase(
            state_path,
            state,
            "materialize-manifest",
            command,
            cwd=repo,
            env=env,
            log_path=run_root / "materialize-manifest.log",
        )
        _manifest, manifest_sha = validate_manifest(manifest_path)
        state["manifest"] = {
            "path": str(manifest_path),
            "sha256": manifest_sha,
            "row_count": 192,
        }
        update_state(state_path, state)

        for profile in ("70b-to-8b", "8b-to-1b"):
            if profile not in lock["profiles"]:
                continue
            candidate = lock["profiles"][profile]
            evaluation_dir = run_root / f"evaluation-{profile}"
            evaluator = lock["source_files"]["evaluator"]["path"]
            evaluation_command = [
                python,
                evaluator,
                "--manifest",
                str(manifest_path),
                "--data-root",
                str(data_root),
                "--profile",
                profile,
                "run",
                "--execute-final",
                EVALUATOR_CONFIRMATION,
                "--manifest-sha256",
                manifest_sha,
                "--mapper",
                candidate["mapper"]["path"],
                "--mapper-sha256",
                candidate["mapper"]["sha256"],
                "--residual",
                candidate["residual"]["path"],
                "--residual-sha256",
                candidate["residual"]["sha256"],
                "--output-dir",
                str(evaluation_dir),
            ]
            if profile == "8b-to-1b":
                evaluation_command.extend(
                    [
                        "--promotion-record",
                        candidate["promotion_record"]["path"],
                        "--promotion-record-sha256",
                        candidate["promotion_record"]["sha256"],
                    ]
                )
            if args.local_files_only:
                evaluation_command.append("--local-files-only")
            state["prospective_content_opened"] = True
            phase(
                state_path,
                state,
                f"evaluate-{profile}",
                evaluation_command,
                cwd=repo,
                env=env,
                log_path=run_root / f"evaluate-{profile}.log",
            )
            validate_evaluation(evaluation_dir, profile, candidate, manifest_sha)

            score_path = run_root / f"official-scores-{profile}.json"
            scorer = lock["source_files"]["scorer"]["path"]
            score_command = [
                python,
                scorer,
                "--result-dir",
                str(evaluation_dir),
                "--profile",
                profile,
                "--voicebench-checkout",
                str(checkout),
                "--expected-manifest-sha256",
                manifest_sha,
                "--expected-mapper-sha256",
                candidate["mapper"]["sha256"],
                "--expected-residual-sha256",
                candidate["residual"]["sha256"],
                "--output",
                str(score_path),
            ]
            if profile == "8b-to-1b":
                score_command.extend(
                    [
                        "--expected-promotion-record-sha256",
                        candidate["promotion_record"]["sha256"],
                    ]
                )
            phase(
                state_path,
                state,
                f"score-{profile}",
                score_command,
                cwd=repo,
                env=env,
                log_path=run_root / f"score-{profile}.log",
            )
            validate_score(score_path, profile, candidate, manifest_sha)

            latency_path = run_root / f"latency-{profile}.json"
            latency_command = [
                python,
                "-m",
                "router.research.real_kv_transfer.ultravox_multi_length_latency",
                "--audio-file",
                str(audio),
                "--mapper",
                candidate["mapper"]["path"],
                "--mapper-sha256",
                candidate["mapper"]["sha256"],
                "--residual",
                candidate["residual"]["path"],
                "--residual-sha256",
                candidate["residual"]["sha256"],
                "--output",
                str(latency_path),
                "--profile",
                profile,
                "--lengths",
                *map(str, TOKEN_LENGTHS),
                "--warmups",
                str(WARMUPS),
                "--repetitions",
                str(REPETITIONS),
            ]
            if args.local_files_only:
                latency_command.append("--local-files-only")
            phase(
                state_path,
                state,
                f"latency-{profile}",
                latency_command,
                cwd=repo,
                env=env,
                log_path=run_root / f"latency-{profile}.log",
            )
            validate_latency(latency_path, profile, candidate)
        state["status"] = "completed"
        state["completed_at_utc"] = utc_now()
        state["outputs"] = {
            "manifest": {"path": str(manifest_path), "sha256": manifest_sha},
            "profiles": {
                profile: {
                    "evaluation": str(run_root / f"evaluation-{profile}"),
                    "official_scores": str(
                        run_root / f"official-scores-{profile}.json"
                    ),
                    "latency": str(run_root / f"latency-{profile}.json"),
                }
                for profile in lock["profiles"]
            },
        }
        update_state(state_path, state)
    except BaseException as error:
        state["status"] = "failed_closed_non_resumable"
        state["failure"] = {"type": type(error).__name__, "message": str(error)}
        update_state(state_path, state)
        raise
    result = {
        "state": str(state_path),
        "status": state["status"],
        "profiles": sorted(lock["profiles"]),
    }
    print(json.dumps(result, sort_keys=True))
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze_parser = subparsers.add_parser(
        "freeze", help="freeze development winners without prospective access"
    )
    freeze_parser.add_argument("--repo", type=Path, required=True)
    freeze_parser.add_argument("--selection-summary", type=Path, required=True)
    freeze_parser.add_argument("--mapper-70b-to-8b", type=Path, required=True)
    freeze_parser.add_argument("--mapper-8b-to-1b", type=Path, required=True)
    freeze_parser.add_argument("--lock-dir", type=Path, required=True)

    execute_parser = subparsers.add_parser(
        "execute", help="irreversibly materialize and run each locked candidate once"
    )
    execute_parser.add_argument("--lock", type=Path, required=True)
    execute_parser.add_argument("--lock-sha256", required=True)
    execute_parser.add_argument("--data-root", type=Path, required=True)
    execute_parser.add_argument("--voicebench-checkout", type=Path, required=True)
    execute_parser.add_argument("--latency-audio-file", type=Path, required=True)
    execute_parser.add_argument("--run-root", type=Path, required=True)
    execute_parser.add_argument("--lease-ready", type=Path, required=True)
    execute_parser.add_argument("--lease-guard-pid", type=int, required=True)
    execute_parser.add_argument("--python", type=Path, default=Path(sys.executable))
    execute_parser.add_argument("--local-files-only", action="store_true")
    execute_parser.add_argument("--execute-final", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "freeze":
        freeze(args)
    else:
        execute(args)


if __name__ == "__main__":
    main()
