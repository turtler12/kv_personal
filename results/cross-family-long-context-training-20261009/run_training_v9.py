"""Fail-closed runner for one long-context mapper-training budget.

The supervisor owns host selection, source upload, and lock acquisition.  This
worker accepts only inherited descriptors, verifies all preparation and parent
bindings before CUDA initialization, and creates a new immutable output tree.
V9 isolates the separately deployed public preparation helper namespace so its
ordinary imports cannot change the later capacity-qualification source origin.
Training arms validate all 64 prepared bases, then use the first eight bases in
their immutable prepared-file order; smoke arms continue to use one base.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import stat
import sys
import time
from typing import Any, Callable, Mapping

import torch
import canonical_mapper
import attention_recompute_v1 as attention_recompute
import long_context_runtime_v7 as runtime_v7
import verify_training_capacity_v4 as capacity_verifier

from router.research.real_kv_transfer.cross_family_alignment_fast import token_overlap_plan  # pyright: ignore[reportMissingImports]
from router.research.real_kv_transfer.cross_family_multigpu import _model_input_device  # pyright: ignore[reportMissingImports]
from router.research.real_kv_transfer.cross_family_training import pack_teacher_forcing  # pyright: ignore[reportMissingImports]
from router.research.real_kv_transfer.cross_family_prefill import pairs  # pyright: ignore[reportMissingImports]

from long_context_runtime_v7 import (
    LongContextRuntime,
    QuestionBatch,
    capture_training_pair_cpu,
    contiguous_rebalanced_qwen_device_map,
    verify_vjp_runtime,
    streamed_four_context_update,
)
verify_training_capacity = capacity_verifier.verify_training_capacity
verify_training_capacity_compatibility = capacity_verifier.verify_training_capacity_compatibility


SCHEMA = "scale72-long-context-training-run/v9"
PREPARATION_SCHEMA = "scale72-long-context-preparation/v1"
PREPARATION_CONFIG_SCHEMA = "scale72-long-context-preparation-config/v4"
FRESHNESS_SCHEMA = "scale72-long-context-original-host-freshness/v1"
PARENT_SHA256 = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
PARENT_BYTES = 2814780726
PARENT_SOURCE_HOST = "ubuntu@209.20.157.40"
PARENT_DESTINATION_HOST = "ubuntu@82.70.210.241"
PARENT_SOURCE_PATH = "/home/ubuntu/cross-family-scale72-20261003/expanded-facts-v1/train/checkpoints/step-00512.pt"
PARENT_DESTINATION_PATH = "/home/ubuntu/cross-family-long-context-training-20261009/selected-parent-v1/step-00512.pt"
USER_APPROVAL_SHA256 = "ceac5b09a090b88fbd00aa9b0cc268506f94d43dd5bca3adb542164ed207bb1d"
TRANSFER_RECEIPT_SHA256: str | None = "1b8aea76771de1ff768dee038f5cc55cd33b0ffb1444c0fdebc6f7ada4b441ac"
PARENT_AUTHORIZED_SOURCE_MANIFEST_SHA256 = "046693ee164ff2e629dfaa69e2ad0253e90bdb75ac2d7ad83d396e610d6cfb27"
CAPACITY_RUNNER_SHA256: str | None = "a9fce41a83bf8f7814855b5e9117f93bb16cce42d4a549c31c5ad663b21d4882"
CAPACITY_SOURCE_MANIFEST_SHA256: str | None = "dacaa9ec955980e9f347eb4e8feb8100fe1944b18f5fa471403cc568a35f2858"
CANONICAL_QUALIFICATION_DONE_SHA256 = "d13f7b00a96dd3f2c1e31e58541c45a8d98b47886d6a58e4e711d62ffeced644"
A100_MACHINE_SHA256 = "897db150b007660a26b6bb3b8820c1ba7773755bbcdbe5bd90fd8306b63a8718"
BUDGETS = (8192, 16384, 32768, 49152, 65536)
TRAIN_AVAILABLE_BASES = 64
TRAIN_EFFECTIVE_UPDATES = 8
GPU_IDS = tuple(range(8))
NUMERICAL_SEED = 202610090
PARENT_FIELDS = {"state_dict", "step", "source", "target", "rank", "alignment", "config"}
TRAINABLE_FIELDS = {"down", "up"}
ATTENTION_COUNTERS = {
    "wrapper_calls": 2880,
    "masked_calls": 2560,
    "delegated_calls": 320,
    "checkpointed_calls": 2560,
    "kernel_forward_calls": 2560,
    "kernel_recompute_calls": 2560,
}
RUNTIME_SOURCE_FILES = {
    "run_training_v9.py",
    "verify_training_capacity_v4.py",
    "canonical_mapper.py",
    "long_context_runtime_v7.py",
    "long_context_runtime_v6.py",
    "attention_recompute_v1.py",
    "cross_family_alignment_fast.py",
    "cross_family_multigpu.py",
    "cross_family_training.py",
    "cross_family_prefill.py",
}
PUBLIC_MANIFEST_SHA256 = "3afe5d99b403a36af77a8e0c7e5709091bc4543a9f30d329a2b38109020b20ea"
MODEL_IDENTITIES = {
    "source": ("NousResearch/Meta-Llama-3.1-8B-Instruct", "d10aef7999a2b5ba950ab3974312feeedbfe0b77"),
    "target": ("Qwen/Qwen2.5-72B-Instruct", "1793d8dc84ca3da170f80213bdb82b082f9a65c0"),
}
RUNTIME_VERSIONS = {
    "torch": "2.7.0",
    "transformers": "4.57.3",
    "accelerate": "1.14.0",
    "huggingface_hub": "0.36.0",
    "numpy": "1.26.4",
    "pillow": "11.3.0",
    "scipy": "1.15.3",
    "scikit-learn": "1.7.2",
    "jinja2": "3.1.6",
}
SPLITS = {
    "smoke": {"seed": 2026101201, "bases": 2},
    "train": {"seed": 2026101202, "bases": 64},
    "development": {"seed": 2026101203, "bases": 64},
    "final": {"seed": 2026101204, "bases": 64},
}
TARGET_RUNTIME_CONFIG = {
    "max_position_embeddings": 65536,
    "rope_scaling": {
        "type": "yarn",
        "factor": 2.0,
        "original_max_position_embeddings": 32768,
    },
}
ALLOCATOR_ENVIRONMENT = "PYTORCH_CUDA_ALLOC_CONF"
ALLOCATOR_VALUE = "expandable_segments:True"
EXECUTION_POLICY = {
    "environment": ALLOCATOR_ENVIRONMENT,
    "value": ALLOCATOR_VALUE,
    "bf16_reduced_precision_reduction": True,
    "empty_cache_between_budgets": False,
}
HISTORICAL_FRESHNESS_POLICY = {
    "required_original_host_audit": True,
    "expected_excluded_identities": 2326,
    "historical_union_sha256": "bfbe5510baeee746808e4496e9f94404ca7c48c1e6799e27ea18850caf616aac",
    "extension_generation_audit_sha256": "50c262591e18259d13fdab57e5c17cb648a8a040d660221b34510dc63bb9a0f4",
}
V4_SOURCE_FILES = {
    "prepare_campaign_v4.py", "freshness_preflight_candidates.py", "freshness_preflight_original_host.py",
    "prepare_campaign.py", "prepare_cases.py", "cross_family_prefill.py",
}
ISOLATED_PREPARER_MODULES = tuple(sorted(Path(name).stem for name in V4_SOURCE_FILES))
V4_SELECTION_POLICY = {
    "required_original_host_audit": True,
    "expected_excluded_identities": 2326,
    "historical_union_sha256": "bfbe5510baeee746808e4496e9f94404ca7c48c1e6799e27ea18850caf616aac",
    "extension_generation_audit_sha256": "50c262591e18259d13fdab57e5c17cb648a8a040d660221b34510dc63bb9a0f4",
    "required_preflight_selection": True,
    "selection_is_outcome_independent": True,
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_bytes())


def hash_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _is_positive_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and value > 0
    )


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def write_new_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(
            (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        )
    path.chmod(0o400)


def verify_runtime_versions(
    *,
    python_version: tuple[int, int, int] | None = None,
    version_getter: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Verify the pinned A100 software environment without initializing CUDA."""

    selected_python = python_version or tuple(sys.version_info[:3])
    get_version = version_getter or importlib.metadata.version
    packages = {name: get_version(name) for name in RUNTIME_VERSIONS}
    if selected_python[:2] != (3, 10) or packages != RUNTIME_VERSIONS:
        raise RuntimeError("pinned A100 runtime versions differ")
    if torch.cuda.is_initialized():
        raise RuntimeError("runtime-version admission initialized CUDA")
    return {
        "python": ".".join(str(part) for part in selected_python),
        "packages": packages,
        "cuda_initialized": False,
    }


def verify_execution_policy(*, before_cuda: bool = False) -> dict[str, Any]:
    """Require the capacity-qualified allocator and unchanged BF16 policy."""

    if (
        os.environ.get(ALLOCATOR_ENVIRONMENT) != ALLOCATOR_VALUE
        or torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is not True
        or (before_cuda and torch.cuda.is_initialized())
    ):
        raise RuntimeError("allocator/BF16 execution policy differs")
    return dict(EXECUTION_POLICY)


def _is_model_weight(relative: str) -> bool:
    return (
        relative.endswith((".safetensors", ".bin"))
        or relative.endswith((".safetensors.index.json", ".bin.index.json"))
    )


def verify_public_model_inventory(
    public_manifest: Path, config: Mapping[str, Any]
) -> dict[str, Any]:
    """Rehash the complete pinned public inventory before model construction."""

    if sha(public_manifest) != PUBLIC_MANIFEST_SHA256:
        raise ValueError("pinned historical public model manifest differs")
    manifest = read_json(public_manifest)
    if not isinstance(manifest, dict) or set(manifest) != set(MODEL_IDENTITIES):
        raise ValueError("public model manifest schema differs")
    result: dict[str, Any] = {}
    for which, identity in MODEL_IDENTITIES.items():
        model = manifest[which]
        binding = config.get("tokenizer_bindings", {}).get(which, {})
        folder = Path(config.get(which, ""))
        if (
            not isinstance(model, dict)
            or (model.get("repository"), model.get("revision")) != identity
            or (binding.get("repository"), binding.get("revision")) != identity
            or Path(binding.get("path", "")).resolve() != folder.resolve()
            or not folder.is_dir()
        ):
            raise ValueError(f"{which} public model identity/path differs")
        entries = model.get("files")
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"{which} public model inventory differs")
        expected: dict[str, dict[str, Any]] = {}
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) != {"file", "bytes", "sha256"}:
                raise ValueError(f"{which} public model inventory entry differs")
            relative = entry["file"]
            candidate = Path(relative) if isinstance(relative, str) else Path("/")
            if (
                not isinstance(relative, str)
                or not relative
                or candidate.is_absolute()
                or ".." in candidate.parts
                or relative in expected
                or isinstance(entry["bytes"], bool)
                or not isinstance(entry["bytes"], int)
                or entry["bytes"] < 0
                or not _is_sha256(entry["sha256"])
            ):
                raise ValueError(f"{which} public model inventory entry differs")
            expected[relative] = entry
        for relative, entry in expected.items():
            path = folder / relative
            if (
                not path.is_file()
                or path.stat().st_size != entry["bytes"]
                or sha(path) != entry["sha256"]
            ):
                raise ValueError(f"{which} public model file differs: {relative}")
        actual_weights = {
            str(path.relative_to(folder))
            for path in folder.rglob("*")
            if path.is_file() and _is_model_weight(str(path.relative_to(folder)))
        }
        expected_weights = {relative for relative in expected if _is_model_weight(relative)}
        if actual_weights != expected_weights:
            raise ValueError(f"{which} model weight inventory has missing or extraneous files")
        files_sha256 = {relative: entry["sha256"] for relative, entry in sorted(expected.items())}
        result[which] = {
            "repository": identity[0],
            "revision": identity[1],
            "path": str(folder.resolve()),
            "files": len(expected),
            "weight_files": len(expected_weights),
            "files_sha256": files_sha256,
            "inventory_sha256": hash_json(files_sha256),
        }
    return result


def _verify_locked_fd(fd: int, path: Path) -> dict[str, int]:
    descriptor, expected = os.fstat(fd), path.stat()
    if (descriptor.st_dev, descriptor.st_ino) != (expected.st_dev, expected.st_ino):
        raise RuntimeError(f"inherited lock descriptor differs: {path}")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with path.open("a+") as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise RuntimeError(f"lock is not exclusively held: {path}")
    return {"fd": fd, "device": descriptor.st_dev, "inode": descriptor.st_ino}


def verify_admission(
    *,
    campaign_lock: Path,
    gpu_lock_root: Path = Path("/tmp"),
    machine_id_path: Path = Path("/etc/machine-id"),
) -> dict[str, Any]:
    """Verify machine and all inherited leases before any CUDA initialization."""

    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA initialized before lock admission")
    if sha(machine_id_path) != A100_MACHINE_SHA256:
        raise RuntimeError("A100 machine identity differs")
    campaign_text = os.environ.get("LONG_CONTEXT_CAMPAIGN_LOCK_FD", "")
    if not campaign_text.isdigit():
        raise RuntimeError("inherited campaign lock FD is required")
    try:
        gpu_fds = json.loads(os.environ.get("LONG_CONTEXT_GPU_LOCK_FDS_JSON", ""))
    except json.JSONDecodeError as error:
        raise RuntimeError("GPU lock FD map is invalid") from error
    if not isinstance(gpu_fds, dict) or set(gpu_fds) != {str(gpu) for gpu in GPU_IDS}:
        raise RuntimeError("all eight inherited GPU lock FDs are required")
    campaign = _verify_locked_fd(int(campaign_text), campaign_lock)
    leases = {}
    for gpu in GPU_IDS:
        fd = gpu_fds[str(gpu)]
        if isinstance(fd, bool) or not isinstance(fd, int):
            raise RuntimeError("GPU lock descriptors must be integers")
        path = gpu_lock_root / f"onetriangle-gpu-{gpu}.lock"
        leases[str(gpu)] = _verify_locked_fd(fd, path)
    return {
        "machine_id_sha256": A100_MACHINE_SHA256,
        "campaign_lock": campaign,
        "gpu_leases": leases,
        "cuda_initialized": False,
    }


def _load_module(path: Path, name: str) -> Any:
    """Load the public preparer without leaking its flat imports globally.

    The v4 preparation package and this training package intentionally contain
    identical, reviewed files under different immutable roots.  The wrapper
    keeps direct references to the modules it imports, while the interpreter's
    prior module identities and path are restored for capacity replay.
    """

    parent = str(path.resolve().parent)
    previous_path = list(sys.path)
    previous_modules: dict[str, Any] = {
        module_name: sys.modules[module_name]
        for module_name in ISOLATED_PREPARER_MODULES
        if module_name in sys.modules
    }
    try:
        for module_name in ISOLATED_PREPARER_MODULES:
            sys.modules.pop(module_name, None)
        sys.path.insert(0, parent)
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load verified helper: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path[:] = previous_path
        for module_name in ISOLATED_PREPARER_MODULES:
            sys.modules.pop(module_name, None)
        sys.modules.update(previous_modules)


def admission_source_inventory(preparer_path: Path, source_files: Mapping[str, str]) -> dict[str, dict[str, str]]:
    """Hash the v4 preparation bundle and v9 runtime helpers before CUDA admission."""

    flat = preparer_path.resolve().parent
    inventory: dict[str, dict[str, str]] = {}
    for name, expected in source_files.items():
        path = flat / name
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"prepared v4 source differs: {name}")
        inventory[name] = {"path": str(path), "sha256": expected}
    helper_paths = {
        "run_training_v9.py": Path(__file__).resolve(),
        "verify_training_capacity_v4.py": Path(verify_training_capacity.__code__.co_filename).resolve(),
        "canonical_mapper.py": Path(canonical_mapper.__file__).resolve(),
        "long_context_runtime_v7.py": Path(runtime_v7.__file__).resolve(),
        "long_context_runtime_v6.py": Path(runtime_v7.predecessor.__file__).resolve(),
        "attention_recompute_v1.py": Path(attention_recompute.__file__).resolve(),
        "cross_family_alignment_fast.py": Path(token_overlap_plan.__code__.co_filename).resolve(),
        "cross_family_multigpu.py": Path(_model_input_device.__code__.co_filename).resolve(),
        "cross_family_training.py": Path(pack_teacher_forcing.__code__.co_filename).resolve(),
        "cross_family_prefill.py": Path(pairs.__code__.co_filename).resolve(),
    }
    for name, path in helper_paths.items():
        if not path.is_file():
            raise ValueError(f"canonical helper source is absent: {name}")
        inventory[name] = {"path": str(path), "sha256": sha(path)}
    return inventory


def runtime_source_provenance(
    inventory: Mapping[str, Mapping[str, str]],
) -> dict[str, str]:
    """Extract the exact v6 execution closure recorded by admission."""

    result: dict[str, str] = {}
    for name in RUNTIME_SOURCE_FILES:
        record = inventory.get(name)
        if (
            not isinstance(record, Mapping)
            or not isinstance(record.get("path"), str)
            or not _is_sha256(record.get("sha256"))
            or not Path(record["path"]).is_file()
            or sha(Path(record["path"])) != record["sha256"]
        ):
            raise ValueError(f"v9 runtime source provenance differs: {name}")
        result[name] = record["sha256"]
    return dict(sorted(result.items()))


def capacity_admission_policy() -> dict[str, str]:
    """Bind this runner to the prospective capacity-v9 source and qualification."""

    if not _is_sha256(CAPACITY_RUNNER_SHA256) or not _is_sha256(
        CAPACITY_SOURCE_MANIFEST_SHA256
    ):
        raise ValueError("capacity-v9 source/manifest pins are unresolved")
    assert isinstance(CAPACITY_RUNNER_SHA256, str)
    assert isinstance(CAPACITY_SOURCE_MANIFEST_SHA256, str)
    expected = {
        "capacity_runner_sha256": CAPACITY_RUNNER_SHA256,
        "capacity_source_manifest_sha256": CAPACITY_SOURCE_MANIFEST_SHA256,
        "canonical_qualification_done_sha256": CANONICAL_QUALIFICATION_DONE_SHA256,
    }
    actual = {
        "capacity_runner_sha256": capacity_verifier.CAPACITY_RUNNER_SHA256,
        "capacity_source_manifest_sha256": capacity_verifier.CAPACITY_SOURCE_MANIFEST_SHA256,
        "canonical_qualification_done_sha256": capacity_verifier.CANONICAL_QUALIFICATION_DONE_SHA256,
    }
    if actual != expected:
        raise ValueError("capacity-v9 source/qualification policy differs")
    capacity_done = capacity_verifier.CAPACITY_DONE_SHA256
    if not _is_sha256(capacity_done):
        raise ValueError("capacity DONE pin is unresolved; public-capacity-v9 is not admissible")
    assert isinstance(capacity_done, str)
    if not _is_sha256(capacity_verifier.VJP_QUALIFICATION_DONE_SHA256):
        raise ValueError("VJP qualification DONE pin is unresolved")
    assert isinstance(capacity_verifier.VJP_QUALIFICATION_DONE_SHA256, str)
    return {**expected, "capacity_done_sha256": capacity_done,
            "vjp_qualification_done_sha256": capacity_verifier.VJP_QUALIFICATION_DONE_SHA256}


def verify_parent_transfer(parent: Path) -> dict[str, Any]:
    """Verify the disclosed authorization and selected-file transfer receipt."""

    if not _is_sha256(TRANSFER_RECEIPT_SHA256):
        raise ValueError("selected parent transfer receipt pin is unresolved")
    if str(parent) != PARENT_DESTINATION_PATH or parent.is_symlink():
        raise ValueError("selected parent destination path differs")
    approval_path = parent.parent / "USER-APPROVAL.json"
    receipt_path = parent.parent / "TRANSFER-VERIFIED.json"
    if (
        not approval_path.is_file()
        or approval_path.is_symlink()
        or sha(approval_path) != USER_APPROVAL_SHA256
    ):
        raise ValueError("selected parent user approval differs")
    approval = read_json(approval_path)
    approval_fields = {
        "recorded_at", "user_message", "responding_to", "source_host",
        "destination_host", "authorized_source_manifest_sha256",
        "authorized_parent_source", "authorized_parent_destination",
        "authorized_parent_bytes", "authorized_parent_sha256", "scope", "choice",
        "prior_automatic_review_denials_disclosed",
    }
    if (
        not isinstance(approval, Mapping)
        or set(approval) != approval_fields
        or type(approval.get("recorded_at")) not in (int, float)
        or not math.isfinite(float(approval["recorded_at"]))
        or approval["recorded_at"] <= 0
        or approval.get("user_message") != "start it all"
        or approval.get("source_host") != PARENT_SOURCE_HOST
        or approval.get("destination_host") != PARENT_DESTINATION_HOST
        or approval.get("authorized_source_manifest_sha256") != PARENT_AUTHORIZED_SOURCE_MANIFEST_SHA256
        or approval.get("authorized_parent_source") != PARENT_SOURCE_PATH
        or approval.get("authorized_parent_destination") != PARENT_DESTINATION_PATH
        or approval.get("authorized_parent_bytes") != PARENT_BYTES
        or approval.get("authorized_parent_sha256") != PARENT_SHA256
        or approval.get("choice") != "selected_mapper_continuations"
        or approval.get("prior_automatic_review_denials_disclosed") is not True
    ):
        raise ValueError("selected parent authorization contract differs")
    if (
        not receipt_path.is_file()
        or receipt_path.is_symlink()
        or sha(receipt_path) != TRANSFER_RECEIPT_SHA256
    ):
        raise ValueError("selected parent transfer receipt differs")
    receipt = read_json(receipt_path)
    receipt_fields = {
        "schema", "status", "source_host", "destination_host", "source_path",
        "destination_path", "bytes", "sha256", "approval_sha256",
        "source_verified_epoch", "destination_verified_epoch", "source_preserved",
        "transfer_method", "destination_machine_sha256", "mode",
    }
    if not isinstance(receipt, Mapping):
        raise ValueError("selected parent transfer contract differs")
    epochs = (receipt.get("source_verified_epoch"), receipt.get("destination_verified_epoch"))
    if (
        set(receipt) != receipt_fields
        or receipt.get("schema") != "selected-parent-transfer-v1"
        or receipt.get("status") != "complete"
        or receipt.get("source_host") != PARENT_SOURCE_HOST
        or receipt.get("destination_host") != PARENT_DESTINATION_HOST
        or receipt.get("source_path") != PARENT_SOURCE_PATH
        or receipt.get("destination_path") != PARENT_DESTINATION_PATH
        or receipt.get("bytes") != PARENT_BYTES
        or receipt.get("sha256") != PARENT_SHA256
        or receipt.get("approval_sha256") != USER_APPROVAL_SHA256
        or any(not _is_positive_finite_number(epoch) for epoch in epochs)
        or receipt.get("source_preserved") is not True
        or receipt.get("transfer_method") != "scp-3-selected-file-only"
        or receipt.get("destination_machine_sha256") != A100_MACHINE_SHA256
        or receipt.get("mode") != "0400"
    ):
        raise ValueError("selected parent transfer contract differs")
    if (
        not parent.is_file()
        or parent.stat().st_size != PARENT_BYTES
        or stat.S_IMODE(parent.stat().st_mode) != 0o400
        or sha(parent) != PARENT_SHA256
    ):
        raise ValueError("selected parent transferred bytes differ")
    return {
        "approval_sha256": USER_APPROVAL_SHA256,
        "transfer_receipt_sha256": TRANSFER_RECEIPT_SHA256,
        "parent_sha256": PARENT_SHA256,
        "parent_bytes": PARENT_BYTES,
        "source_preserved": True,
        "choice": "selected_mapper_continuations",
    }


def verify_preparation_config(config: Mapping[str, Any]) -> None:
    """Require the complete fixed preparation policy consumed by this runner."""

    eos = config.get("target_generation_eos_ids")
    source_files = config.get("source_files_sha256")
    if (
        config.get("schema_version") != PREPARATION_CONFIG_SCHEMA
        or config.get("splits") != SPLITS
        or config.get("budgets") != list(BUDGETS)
        or config.get("max_new_tokens") != 8
        or config.get("target_runtime_config") != TARGET_RUNTIME_CONFIG
        or config.get("historical_freshness_policy") != V4_SELECTION_POLICY
        or config.get("placement_policy") != "selected base_index % 3, shared across all budgets"
        or config.get("no_generation_or_geometry_retries") is not True
        or config.get("no_model_or_training_outcome_used_for_selection") is not True
        or config.get("public_model_manifest_sha256") != PUBLIC_MANIFEST_SHA256
        or not isinstance(eos, list)
        or not eos
        or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in eos)
        or len(set(eos)) != len(eos)
        or not isinstance(source_files, dict)
        or set(source_files) != V4_SOURCE_FILES
        or any(not _is_sha256(value) for value in source_files.values())
        or any(not _is_sha256(config.get(name)) for name in (
            "selection_sha256", "selected_rows_sha256", "selection_done_sha256", "selection_reservation_sha256",
            "selector_source_sha256", "candidate_projection_sha256", "candidate_payload_sha256", "source_manifest_sha256",
        ))
    ):
        raise ValueError("fixed v4 preparation config contract differs")
    for which in MODEL_IDENTITIES:
        binding = config.get("tokenizer_bindings", {}).get(which, {})
        if (
            not isinstance(config.get(which), str)
            or not Path(config[which]).is_absolute()
            or binding.get("path") != config[which]
            or (binding.get("repository"), binding.get("revision")) != MODEL_IDENTITIES[which]
            or not isinstance(binding.get("files_sha256"), dict)
            or not binding["files_sha256"]
        ):
            raise ValueError(f"fixed {which} preparation binding differs")


def verify_metadata_only_freshness(
    *,
    attestation: Mapping[str, Any],
    projection: Mapping[str, Any],
    done: Mapping[str, Any],
    config_path: Path,
    projection_path: Path,
    done_path: Path,
    expected_auditor_sha256: str,
) -> None:
    """Verify the freshness hash graph without opening any private split file.

    The all-split byte check in the immutable preparation helper is deliberately
    deferred.  Training hashes only its selected smoke/train split after the
    capacity and parent gates have passed.
    """

    private = done.get("private_artifacts_sha256")
    required_private = {f"private/{split}-cases.jsonl" for split in SPLITS}
    require(
        _is_sha256(expected_auditor_sha256)
        and attestation.get("auditor_sha256") == expected_auditor_sha256
        and attestation.get("schema_version") == FRESHNESS_SCHEMA
        and attestation.get("validation_passed") is True
        and attestation.get("historical_union_sha256") == HISTORICAL_FRESHNESS_POLICY["historical_union_sha256"]
        and attestation.get("extension_generation_audit_sha256") == HISTORICAL_FRESHNESS_POLICY["extension_generation_audit_sha256"]
        and attestation.get("excluded_identities") == HISTORICAL_FRESHNESS_POLICY["expected_excluded_identities"]
        and attestation.get("fresh_identities") == 388
        and attestation.get("historical_overlap") == 0
        and attestation.get("projection_sha256") == sha(projection_path)
        and attestation.get("preparation_done_sha256") == sha(done_path)
        and done.get("config_sha256") == sha(config_path) == projection.get("config_sha256") == attestation.get("config_sha256")
        and done.get("source_manifest_sha256") == projection.get("source_manifest_sha256") == attestation.get("fresh_preparation_source_manifest_sha256")
        and isinstance(private, Mapping)
        and set(private) == required_private
        and all(_is_sha256(value) for value in private.values())
        and projection.get("private_artifacts_sha256") == private,
        "freshness metadata hash graph differs",
    )


def verify_preparation(
    *,
    preparation: Path,
    audit: Path,
    expected_auditor_sha256: str,
    public_manifest: Path,
    preparer_path: Path,
    source_manifest: Path,
    selection_path: Path,
    selection_done: Path,
    selection_reservation: Path,
    selector_source: Path,
    preparer_module: Any | None = None,
) -> dict[str, Any]:
    config_path = preparation / "config.json"
    projection_path = preparation / "projection.json"
    done_path = preparation / "DONE.json"
    attestation_path = audit / "ATTESTATION.json"
    audit_done_path = audit / "DONE.json"
    for path in (
        config_path,
        projection_path,
        done_path,
        attestation_path,
        audit_done_path,
    ):
        if not path.is_file():
            raise ValueError(f"required preparation artifact is absent: {path}")
    config, projection, done = read_json(config_path), read_json(projection_path), read_json(done_path)
    attestation, audit_done = read_json(attestation_path), read_json(audit_done_path)
    if not isinstance(config, Mapping):
        raise ValueError("preparation config schema differs")
    verify_preparation_config(config)
    if done.get("schema_version") != PREPARATION_SCHEMA:
        raise ValueError("preparation schema differs")
    if done.get("status") != "prepared_pending_freshness" or done.get("training_admissible") is not False:
        raise ValueError("preparation terminal state differs")
    if (
        attestation.get("schema_version") != FRESHNESS_SCHEMA
        or audit_done.get("schema_version") != FRESHNESS_SCHEMA
        or audit_done.get("status") != "passed"
        or audit_done.get("validation_passed") is not True
    ):
        raise ValueError("freshness audit did not pass")
    if audit_done.get("attestation_sha256") != sha(attestation_path):
        raise ValueError("freshness attestation terminal binding differs")
    if (
        audit_done.get("projection_sha256") != sha(projection_path)
        or audit_done.get("preparation_done_sha256") != sha(done_path)
    ):
        raise ValueError("freshness terminal input binding differs")
    if preparer_path.name != "prepare_campaign_v4.py":
        raise ValueError("v4 preparer path must name prepare_campaign_v4.py")
    preparer = preparer_module or _load_module(preparer_path, "_verified_long_context_preparer_v4")
    if not callable(getattr(preparer, "verify_selection_chain", None)) or not callable(getattr(preparer, "verify_v4_source_manifest", None)):
        raise ValueError("v4 preparer admission API differs")
    source_files = config.get("source_files_sha256", {})
    immutable_preparer_path = preparer_path.with_name("prepare_campaign.py")
    if (
        source_files.get("prepare_campaign_v4.py") != sha(preparer_path)
        or source_files.get("prepare_campaign.py") != sha(immutable_preparer_path)
    ):
        raise ValueError("v4 preparer source inventory differs")
    verified_sources = preparer.verify_v4_source_manifest(source_manifest, config["source_manifest_sha256"])
    if verified_sources != source_files:
        raise ValueError("v4 source manifest does not match prepared source inventory")
    selection = preparer.verify_selection_chain(
        selection_path=selection_path,
        done_path=selection_done,
        done_sha256=config["selection_done_sha256"],
        reservation_path=selection_reservation,
        selector_source=selector_source,
        selector_source_sha256=config["selector_source_sha256"],
        candidate_projection_sha256=config["candidate_projection_sha256"],
    )
    if sha(selection_path) != config["selection_sha256"] or selection.get("selection_sha256") != config["selected_rows_sha256"]:
        raise ValueError("v4 selection metadata differs from preparation config")
    verify_metadata_only_freshness(
        attestation=attestation,
        projection=projection,
        done=done,
        config_path=config_path,
        projection_path=projection_path,
        done_path=done_path,
        expected_auditor_sha256=expected_auditor_sha256,
    )
    if sha(public_manifest) != config.get("public_model_manifest_sha256"):
        raise ValueError("public model manifest differs from preparation")
    if sha(config_path) != done.get("config_sha256"):
        raise ValueError("preparation config terminal binding differs")
    for which in ("source", "target"):
        binding = config.get("tokenizer_bindings", {}).get(which, {})
        folder = Path(binding.get("path", ""))
        files = binding.get("files_sha256", {})
        if not files or any(sha(folder / name) != digest for name, digest in files.items()):
            raise ValueError(f"{which} public model/tokenizer binding differs")
    public_inventory = verify_public_model_inventory(public_manifest, config)
    source_inventory = admission_source_inventory(preparer_path, source_files)
    return {
        "config": config,
        "config_sha256": sha(config_path),
        "projection_sha256": sha(projection_path),
        "preparation_done_sha256": sha(done_path),
        "freshness_attestation_sha256": sha(attestation_path),
        "freshness_done_sha256": sha(audit_done_path),
        "public_model_manifest_sha256": sha(public_manifest),
        "public_model_inventory": public_inventory,
        "selection_sha256": sha(selection_path),
        "selection_done_sha256": sha(selection_done),
        "selection_reservation_sha256": sha(selection_reservation),
        "selector_source_sha256": sha(selector_source),
        "source_manifest_sha256": sha(source_manifest),
        "admission_source_inventory": source_inventory,
    }


def load_parent_state(parent: Path, mapper: torch.nn.Module) -> Mapping[str, Any]:
    """Hash before safe loading and validate the selected step-512 payload."""

    if sha(parent) != PARENT_SHA256:
        raise ValueError("parent mapper checkpoint SHA256 differs")
    payload = torch.load(parent, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or set(payload) != PARENT_FIELDS:
        raise ValueError("parent checkpoint schema differs")
    config = payload["config"]
    if (
        payload["step"] != 512
        or payload["rank"] != 64
        or payload["alignment"] != "overlap"
        or not isinstance(payload["source"], str)
        or not payload["source"]
        or not isinstance(payload["target"], str)
        or not payload["target"]
        or not isinstance(config, Mapping)
        or config.get("source") != payload["source"]
        or config.get("target") != payload["target"]
        or config.get("rank") != 64
    ):
        raise ValueError("parent checkpoint metadata differs")
    state = payload["state_dict"]
    expected = mapper.state_dict()
    if not isinstance(state, Mapping) or set(state) != set(expected):
        raise ValueError("parent mapper state inventory differs")
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor) or tensor.shape != expected[name].shape:
            raise ValueError(f"parent mapper tensor shape differs: {name}")
    mapper.load_state_dict(state, strict=True)
    return payload


def configure_numerical_policy() -> dict[str, Any]:
    """Freeze arm-independent numerical defaults before CUDA model work."""

    torch.set_num_threads(8)
    torch.manual_seed(NUMERICAL_SEED)
    random.seed(NUMERICAL_SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    result = {
        "torch_num_threads": torch.get_num_threads(),
        "torch_seed": NUMERICAL_SEED,
        "python_random_seed": NUMERICAL_SEED,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
    }
    expected = {
        "torch_num_threads": 8,
        "torch_seed": NUMERICAL_SEED,
        "python_random_seed": NUMERICAL_SEED,
        "float32_matmul_precision": "highest",
        "cuda_matmul_allow_tf32": False,
    }
    if result != expected:
        raise RuntimeError("numerical policy differs")
    if torch.cuda.is_initialized():
        raise RuntimeError("numerical policy unexpectedly initialized CUDA")
    result["cuda_initialized"] = False
    return result


def _tensor_hash(tensor: torch.Tensor) -> str:
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def mapper_state_report(
    mapper: torch.nn.Module, frozen_reference: Mapping[str, str]
) -> dict[str, Any]:
    state = mapper.state_dict()
    floating_finite = all(
        bool(torch.isfinite(tensor).all())
        for tensor in state.values()
        if tensor.is_floating_point()
    )
    frozen = {name: _tensor_hash(state[name]) for name in frozen_reference}
    return {
        "all_floating_state_finite": floating_finite,
        "frozen_state_bit_identical": frozen == dict(frozen_reference),
        "frozen_state_sha256": frozen,
        "trainable_state_sha256": {
            name: _tensor_hash(state[name]) for name in sorted(TRAINABLE_FIELDS)
        },
    }


def validate_runtime_binding(runtime: LongContextRuntime, config: Mapping[str, Any]) -> dict[str, Any]:
    binding = verify_vjp_runtime(runtime, config)
    capacity_verifier.validate_vjp_policy(binding.get("detached_cache_vjp_policy"))
    expected_map = contiguous_rebalanced_qwen_device_map(80)
    if (
        binding.get("expected_target_device_map") != expected_map
        or binding.get("actual_target_device_map") != expected_map
        or binding.get("source_parameter_devices") != ["cuda:0"]
        or binding.get("qwen_mlp", {}).get("chunk_wrapper_installed") is not False
    ):
        raise RuntimeError("rebalanced runtime-v6 binding differs")
    registration = attention_recompute.attention_recompute_registration()
    provenance = getattr(runtime, "attention_recompute_provenance", None)
    policy_keys = {
        "schema", "alias", "transformers_version", "checkpoint_use_reentrant",
        "checkpoint_boundary", "kernel", "kernel_source_sha256",
        "module_source_sha256", "dropout", "scope",
    }
    if (
        not isinstance(provenance, Mapping)
        or not registration.get("registered")
        or not registration.get("mask_is_sdpa_mask")
        or registration.get("alias") != attention_recompute.ATTENTION_ALIAS
        or registration.get("module_source_sha256") != sha(Path(attention_recompute.__file__))
        or any(provenance.get(key) != registration.get(key) for key in policy_keys)
        or provenance.get("registered") is not True
        or provenance.get("mask_is_sdpa_mask") is not True
    ):
        raise RuntimeError("target attention recompute registration/mask differs")
    return {
        **binding,
        "attention_recompute": {
            key: registration[key]
            for key in sorted(policy_keys | {"registered", "mask_is_sdpa_mask", "attention_callable"})
        },
    }


def static_runtime_binding(binding: Mapping[str, Any]) -> dict[str, Any]:
    """Compare immutable runtime identity without freezing live VJP counters."""

    require("detached_cache_vjp_counters" in binding, "VJP runtime counters are absent")
    result = dict(binding)
    result.pop("detached_cache_vjp_counters")
    return result


def validate_vjp_update(result: Any, captures: list[dict[str, torch.Tensor]],
                        contexts: list[dict[str, Any]]) -> dict[str, int]:
    """Bind all replay counts to the actual captured, prepared prefix lengths."""

    require((result.contexts, result.questions, result.supervised_tokens) == (4, 32, 64),
            "VJP objective must cover all four contexts and 32 questions")
    require(len(captures) == len(contexts) == 4, "VJP update requires four captured contexts")
    prefixes = [int(capture["source"].shape[1]) for capture in captures]
    require(all(prefix == context["target_prefix_tokens"] == capture["target"].shape[1]
                for prefix, context, capture in zip(prefixes, contexts, captures, strict=True)),
            "VJP actual capture geometry differs from prepared context")
    capacity_verifier.validate_vjp_policy(runtime_v7.vjp_policy())
    return capacity_verifier.validate_vjp_counters(runtime_v7.vjp_counters(), prefixes)


def validate_attention_recompute_counters(value: Mapping[str, Any]) -> dict[str, int]:
    """Require exact live coverage of one four-context, 32-question update."""

    if dict(value) != ATTENTION_COUNTERS or any(type(count) is not int for count in value.values()):
        raise RuntimeError("attention recompute did not cover the exact masked full update")
    return dict(value)


def load_budget_cases(
    preparation: Path, *, split: str, budget: int, expected_sha256: str
) -> list[list[dict[str, Any]]]:
    path = preparation / "private" / f"{split}-cases.jsonl"
    if sha(path) != expected_sha256:
        raise ValueError("private prepared cases changed")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    selected = [row for row in rows if row.get("total_token_budget") == budget]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for case in selected:
        grouped.setdefault(case["base_id"], []).append(case)
    groups = list(grouped.values())
    if not groups or any(len(group) != 4 for group in groups):
        raise ValueError("prepared budget must contain four contexts per base")
    return groups


def select_update_groups(
    groups: list[list[dict[str, Any]]], *, mode: str
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Select updates without changing the frozen prepared-base order."""

    if not groups:
        raise ValueError("prepared budget contains no fresh bases")
    if mode == "train":
        if len(groups) != TRAIN_AVAILABLE_BASES:
            raise ValueError("training arm requires exactly 64 prepared fresh bases")
        effective_updates = TRAIN_EFFECTIVE_UPDATES
        policy = "first_8_of_64_in_prepared_file_order"
    elif mode == "smoke":
        effective_updates = 1
        policy = "first_1_in_prepared_file_order"
    else:
        raise ValueError("unsupported training mode")
    base_ids = [group[0]["base_id"] for group in groups]
    if any(not isinstance(base_id, str) or not base_id for base_id in base_ids):
        raise ValueError("prepared base identity differs")
    selected = groups[:effective_updates]
    base_hashes = [hashlib.sha256(base_id.encode()).hexdigest() for base_id in base_ids]
    return selected, {
        "policy": policy,
        "available_prepared_bases": len(groups),
        "effective_updates": effective_updates,
        "unused_prepared_bases": len(groups) - effective_updates,
        "prepared_base_order_sha256": hash_json(base_hashes),
        "selected_base_order_sha256": hash_json(base_hashes[:effective_updates]),
        "selected_base_id_sha256": base_hashes[:effective_updates],
    }


def question_batches(case: Mapping[str, Any], tokenizer: Any, eos: int) -> list[QuestionBatch]:
    answer_tokens = {
        question["answer"]: tokenizer.encode(question["answer"], add_special_tokens=False)
        for question in case["questions"]
    }
    if any(len(tokens) != 1 for tokens in answer_tokens.values()):
        raise ValueError("prepared color answers must remain one token")
    candidate_ids = sorted({tokens[0] for tokens in answer_tokens.values()})
    result = []
    for question in case["questions"]:
        gold = answer_tokens[question["answer"]][0]
        negatives = tuple(token for token in candidate_ids if token != gold)
        if not negatives:
            raise ValueError("hardest-color question has no negative candidate")
        batch = pack_teacher_forcing(tokenizer, [question], "cpu", eos)
        result.append(
            QuestionBatch(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                gold_token=gold,
                negative_tokens=negatives,
            )
        )
    return result


def capture_case(runtime: LongContextRuntime, source_tokenizer: Any, target_tokenizer: Any,
                 case: Mapping[str, Any], *, token_chunk_size: int) -> dict[str, torch.Tensor]:
    prefix = case["prefix"]
    source_encoding = source_tokenizer(
        prefix, add_special_tokens=False, return_offsets_mapping=True
    )
    target_encoding = target_tokenizer(
        prefix, add_special_tokens=False, return_offsets_mapping=True
    )
    plan = token_overlap_plan(
        source_encoding["offset_mapping"],
        target_encoding["offset_mapping"],
        text_length=len(prefix),
    )
    source_ids = torch.tensor(
        [source_encoding["input_ids"]],
        dtype=torch.long,
        device=_model_input_device(runtime.source),
    )
    target_ids = torch.tensor(
        [target_encoding["input_ids"]],
        dtype=torch.long,
        device=_model_input_device(runtime.target),
    )
    return capture_training_pair_cpu(
        runtime.source,
        runtime.target,
        source_ids,
        target_ids,
        plan,
        token_chunk_size=token_chunk_size,
    )


def write_checkpoint_new(path: Path, mapper: torch.nn.Module, *, parent_sha256: str,
                         update: int, budget: int) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {name: parameter.detach().cpu() for name, parameter in mapper.named_parameters()
             if name in {"down", "up"}}
    with path.open("xb") as stream:
        torch.save(
            {
                "schema_version": SCHEMA,
                "parent_sha256": parent_sha256,
                "update": update,
                "budget": budget,
                "state_dict": state,
            },
            stream,
        )
    path.chmod(0o400)
    return sha(path)


def run(
    *,
    mode: str,
    budget: int,
    output: Path,
    preparation: Path,
    audit: Path,
    expected_auditor_sha256: str,
    public_manifest: Path,
    preparer_path: Path,
    source_manifest: Path,
    selection_path: Path,
    selection_done: Path,
    selection_reservation: Path,
    selector_source: Path,
    capacity_root: Path,
    capacity_source: Path,
    capacity_source_manifest: Path,
    parent: Path,
    campaign_lock: Path,
    gpu_lock_root: Path = Path("/tmp"),
    machine_id_path: Path = Path("/etc/machine-id"),
    token_chunk_size: int = 1024,
    runtime_factory: Any = LongContextRuntime.from_pretrained,
) -> dict[str, Any]:
    if mode not in {"smoke", "train"} or budget not in BUDGETS:
        raise ValueError("mode or budget differs from the fixed campaign")
    if type(token_chunk_size) is not int or token_chunk_size != 1024:
        raise ValueError("training token chunk must match the qualified 1024-token capacity configuration")
    if output.exists() or output.absolute() != output.resolve():
        raise ValueError("new absolute output directory is required")
    execution_policy = verify_execution_policy(before_cuda=True)
    admission = verify_admission(
        campaign_lock=campaign_lock,
        gpu_lock_root=gpu_lock_root,
        machine_id_path=machine_id_path,
    )
    runtime_versions = verify_runtime_versions()
    evidence = verify_preparation(
        preparation=preparation,
        audit=audit,
        expected_auditor_sha256=expected_auditor_sha256,
        public_manifest=public_manifest,
        preparer_path=preparer_path,
        source_manifest=source_manifest,
        selection_path=selection_path,
        selection_done=selection_done,
        selection_reservation=selection_reservation,
        selector_source=selector_source,
    )
    capacity_policy = capacity_admission_policy()
    capacity = verify_training_capacity(
        capacity_root=capacity_root,
        capacity_source=capacity_source,
        capacity_source_manifest=capacity_source_manifest,
    )
    verify_training_capacity_compatibility(
        capacity,
        current_source_inventory=evidence["admission_source_inventory"],
        training_config=evidence["config"],
        expected_target_placement=contiguous_rebalanced_qwen_device_map(80),
        execution_policy=execution_policy,
    )
    source_provenance = runtime_source_provenance(evidence["admission_source_inventory"])
    parent_transfer = verify_parent_transfer(parent)
    config = evidence.pop("config")
    split = "smoke" if mode == "smoke" else "train"
    private_digest = read_json(preparation / "DONE.json")["private_artifacts_sha256"][
        f"private/{split}-cases.jsonl"
    ]
    groups = load_budget_cases(
        preparation, split=split, budget=budget, expected_sha256=private_digest
    )
    groups, update_selection = select_update_groups(groups, mode=mode)
    numerical_policy = configure_numerical_policy()
    expected_target_placement = contiguous_rebalanced_qwen_device_map(80)

    output.mkdir(mode=0o700)
    started = time.time()
    write_new_json(
        output / "RESERVED.json",
        {
            "schema_version": SCHEMA,
            "mode": mode,
            "budget": budget,
            "token_chunk_size": token_chunk_size,
            "started_at": started,
            "parent_sha256": PARENT_SHA256,
            "parent_transfer": parent_transfer,
            "admission": admission,
            "runtime_versions": runtime_versions,
            "numerical_policy": numerical_policy,
            "execution_policy": execution_policy,
            "expected_target_device_map": expected_target_placement,
            "public_capacity": capacity,
            "capacity_admission_policy": capacity_policy,
            "runtime_source_provenance": source_provenance,
            "update_selection": update_selection,
            **evidence,
        },
    )
    try:
        if torch.cuda.device_count() != 8:
            raise RuntimeError("exactly eight visible leased GPUs are required")
        runtime_v7.reset_vjp_counters()
        runtime = runtime_factory(
            config["source"], config["target"], rank=64, local_files_only=True
        )
        parent_payload = load_parent_state(parent, runtime.mapper)
        runtime_binding = validate_runtime_binding(runtime, config)
        static_binding = static_runtime_binding(runtime_binding)
        if verify_execution_policy() != execution_policy:
            raise RuntimeError("execution policy changed during model load")
        frozen_before = {
            name: _tensor_hash(tensor)
            for name, tensor in runtime.mapper.state_dict().items()
            if name not in TRAINABLE_FIELDS
        }
        state_before = mapper_state_report(runtime.mapper, frozen_before)
        if not state_before["all_floating_state_finite"]:
            raise FloatingPointError("parent mapper state is nonfinite")
        write_new_json(
            output / "MODELS.json",
            {
                "schema_version": SCHEMA,
                "reservation_sha256": sha(output / "RESERVED.json"),
                "parent_metadata": {
                    name: parent_payload[name]
                    for name in ("step", "source", "target", "rank", "alignment")
                },
                "runtime_binding": runtime_binding,
                "runtime_source_provenance": source_provenance,
                "state_before": state_before,
            },
        )
        from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]  # remote pinned runtime dependency

        source_tokenizer = AutoTokenizer.from_pretrained(
            config["source"], local_files_only=True, use_fast=True, trust_remote_code=False
        )
        target_tokenizer = AutoTokenizer.from_pretrained(
            config["target"], local_files_only=True, use_fast=True, trust_remote_code=False
        )
        eos = config["target_generation_eos_ids"][0]
        optimizer = torch.optim.AdamW(
            [runtime.mapper.down, runtime.mapper.up],
            lr=3.75e-6,
            eps=1e-6,
            weight_decay=0.001,
            foreach=False,
        )
        optimizer_parameters = {
            id(parameter)
            for group in optimizer.param_groups
            for parameter in group["params"]
        }
        if optimizer_parameters != {id(runtime.mapper.down), id(runtime.mapper.up)}:
            raise AssertionError("optimizer must contain only down/up")
        rows = []
        for update, contexts in enumerate(groups, start=1):
            attention_recompute.reset_attention_recompute_counters()
            runtime_v7.reset_vjp_counters()
            for gpu in GPU_IDS:
                torch.cuda.reset_peak_memory_stats(gpu)
            update_started = time.time()
            captures = [
                capture_case(
                    runtime,
                    source_tokenizer,
                    target_tokenizer,
                    case,
                    token_chunk_size=token_chunk_size,
                )
                for case in contexts
            ]
            questions = [question_batches(case, target_tokenizer, eos) for case in contexts]
            result = streamed_four_context_update(
                runtime.mapper,
                runtime.target,
                captures,
                questions,
                optimizer,
                token_chunk_size=token_chunk_size,
            )
            attention_counters = validate_attention_recompute_counters(
                attention_recompute.attention_recompute_counters()
            )
            vjp_counters = validate_vjp_update(result, captures, contexts)
            if (static_runtime_binding(validate_runtime_binding(runtime, config)) != static_binding
                    or verify_execution_policy() != execution_policy):
                raise RuntimeError("VJP runtime identity or numerical execution policy changed")
            post_step = mapper_state_report(runtime.mapper, frozen_before)
            if not post_step["all_floating_state_finite"]:
                raise FloatingPointError("mapper state became nonfinite")
            if not post_step["frozen_state_bit_identical"]:
                raise AssertionError("frozen mapper state changed")
            checkpoint_path = output / "checkpoints" / f"update-{update:05d}.pt"
            checkpoint_sha256 = write_checkpoint_new(
                checkpoint_path,
                runtime.mapper,
                parent_sha256=PARENT_SHA256,
                update=update,
                budget=budget,
            )
            row = {
                "schema_version": SCHEMA,
                "update": update,
                "base_id_sha256": hashlib.sha256(contexts[0]["base_id"].encode()).hexdigest(),
                "context_names": [case["context_name"] for case in contexts],
                "source_tokens": [case["source_tokens"] for case in contexts],
                "target_prefix_tokens": [case["target_prefix_tokens"] for case in contexts],
                "objective": asdict(result),
                "attention_recompute_counters": attention_counters,
                "attention_recompute_policy": attention_recompute.attention_recompute_policy(),
                "detached_cache_vjp_counters": vjp_counters,
                "detached_cache_vjp_policy": runtime_v7.vjp_policy(),
                "runtime_binding_unchanged": True,
                "post_step_state": post_step,
                "elapsed_seconds": time.time() - update_started,
                "peak_memory_bytes": {
                    str(gpu): torch.cuda.max_memory_allocated(gpu) for gpu in GPU_IDS
                },
                "checkpoint": str(checkpoint_path.relative_to(output)),
                "checkpoint_sha256": checkpoint_sha256,
            }
            write_new_json(output / "updates" / f"update-{update:05d}.json", row)
            rows.append(row)
            del captures, questions
        state_after = mapper_state_report(runtime.mapper, frozen_before)
        residual_changed = {
            name: state_before["trainable_state_sha256"][name]
            != state_after["trainable_state_sha256"][name]
            for name in sorted(TRAINABLE_FIELDS)
        }
        if (
            not state_after["all_floating_state_finite"]
            or not state_after["frozen_state_bit_identical"]
            or residual_changed != {"down": True, "up": True}
        ):
            raise RuntimeError("whole-arm mapper state invariant differs")
        done = {
            "schema_version": SCHEMA,
            "status": "complete",
            "mode": mode,
            "budget": budget,
            "updates": len(rows),
            "update_selection": update_selection,
            "reservation_sha256": sha(output / "RESERVED.json"),
            "final_checkpoint_sha256": rows[-1]["checkpoint_sha256"],
            "models_sha256": sha(output / "MODELS.json"),
            "state_after": state_after,
            "residual_state_changed": residual_changed,
            "numerical_policy": numerical_policy,
            "execution_policy": execution_policy,
            "attention_recompute_updates_sha256": hash_json(
                [row["attention_recompute_counters"] for row in rows]
            ),
            "attention_recompute_policy": attention_recompute.attention_recompute_policy(),
            "detached_cache_vjp_updates_sha256": hash_json(
                [row["detached_cache_vjp_counters"] for row in rows]
            ),
            "detached_cache_vjp_policy": runtime_v7.vjp_policy(),
            "runtime_binding_unchanged": True,
            "runtime_source_provenance": source_provenance,
            "finished_at": time.time(),
        }
        write_new_json(output / "DONE.json", done)
        return done
    except BaseException as error:
        write_new_json(
            output / "FAILED.json",
            {
                "schema_version": SCHEMA,
                "status": "failed",
                "mode": mode,
                "budget": budget,
                "error_type": type(error).__name__,
                "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
                "reservation_sha256": sha(output / "RESERVED.json"),
                "finished_at": time.time(),
            },
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "train"), required=True)
    parser.add_argument("--budget", type=int, choices=BUDGETS, required=True)
    for name in (
        "output",
        "preparation",
        "audit",
        "public-manifest",
        "preparer",
        "source-manifest",
        "selection",
        "selection-done",
        "selection-reservation",
        "selector-source",
        "capacity-root",
        "capacity-source",
        "capacity-source-manifest",
        "parent",
        "campaign-lock",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--expected-auditor-sha256", required=True)
    parser.add_argument("--gpu-lock-root", type=Path, default=Path("/tmp"))
    parser.add_argument("--token-chunk-size", type=int, choices=(1024,), default=1024)
    args = parser.parse_args()
    result = run(
        mode=args.mode,
        budget=args.budget,
        output=args.output,
        preparation=args.preparation,
        audit=args.audit,
        expected_auditor_sha256=args.expected_auditor_sha256,
        public_manifest=args.public_manifest,
        preparer_path=args.preparer,
        source_manifest=args.source_manifest,
        selection_path=args.selection,
        selection_done=args.selection_done,
        selection_reservation=args.selection_reservation,
        selector_source=args.selector_source,
        capacity_root=args.capacity_root,
        capacity_source=args.capacity_source,
        capacity_source_manifest=args.capacity_source_manifest,
        parent=args.parent,
        campaign_lock=args.campaign_lock,
        gpu_lock_root=args.gpu_lock_root,
        token_chunk_size=args.token_chunk_size,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
