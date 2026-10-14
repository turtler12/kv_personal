"""CPU-only admission and local overlay for completed v5 training arms.

This module deliberately does not read evaluation cases and never exports mapper
tensors.  It verifies the immutable training chain, then returns paths and
hashes that an executing-host evaluator may use to reset the selected parent
and apply one residual checkpoint locally.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import stat
from typing import Any, Mapping, Sequence

import torch


SCHEMA = "scale72-long-context-training-checkpoint-admission/v1"
TRAINING_SCHEMA = "scale72-long-context-training-run/v5"
CONTROLLER_SCHEMA = "pending-long-context-training-controller/v1"
PARENT_SHA256 = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
DEPLOYMENT_CONFIG_SHA256 = "9d799237f798d84074d7a2d5b7d97b77a17041ec1016e80184ac971fe2ca23f6"
TEMPLATE_MANIFEST_SHA256 = "2ea393bacf25895b032a4f2fb75573320314f5274e12a09f382ec70c94789878"
TRAINING_RUNNER_SHA256 = "28e3bcf2396d9d3a8e05d9c6a3019d5667f47a8e982ac231c34d2873508404b5"
CAPACITY_RUNNER_SHA256 = "909f0a2a85b402c33ea30948393d29d659c2f6a6066c6fc228a01bae2d7d0263"
CAPACITY_SOURCE_MANIFEST_SHA256 = "046693ee164ff2e629dfaa69e2ad0253e90bdb75ac2d7ad83d396e610d6cfb27"
CANONICAL_QUALIFICATION_DONE_SHA256 = "d13f7b00a96dd3f2c1e31e58541c45a8d98b47886d6a58e4e711d62ffeced644"
PARENT_BYTES = 2814780726
PARENT_SOURCE_HOST = "ubuntu@209.20.157.40"
PARENT_DESTINATION_HOST = "ubuntu@82.70.210.241"
PARENT_SOURCE_PATH = "/home/ubuntu/cross-family-scale72-20261003/expanded-facts-v1/train/checkpoints/step-00512.pt"
PARENT_DESTINATION_PATH = "/home/ubuntu/cross-family-long-context-training-20261009/selected-parent-v1/step-00512.pt"
USER_APPROVAL_SHA256 = "ceac5b09a090b88fbd00aa9b0cc268506f94d43dd5bca3adb542164ed207bb1d"
TRANSFER_RECEIPT_SHA256 = "1b8aea76771de1ff768dee038f5cc55cd33b0ffb1444c0fdebc6f7ada4b441ac"
A100_MACHINE_SHA256 = "897db150b007660a26b6bb3b8820c1ba7773755bbcdbe5bd90fd8306b63a8718"
BUDGETS = (8192, 16384, 32768, 49152, 65536)
TRAINABLE_FIELDS = frozenset({"down", "up"})
PARENT_FIELDS = frozenset({"state_dict", "step", "source", "target", "rank", "alignment", "config"})
RUNTIME_SOURCE_FILES = frozenset(
    {
        "run_training_v5.py",
        "verify_training_capacity_v2.py",
        "canonical_mapper.py",
        "long_context_runtime_v3.py",
        "attention_recompute_v1.py",
        "cross_family_alignment_fast.py",
        "cross_family_multigpu.py",
        "cross_family_training.py",
        "cross_family_prefill.py",
    }
)
RUNTIME_SOURCE_PATHS = {
    "run_training_v5.py": "run_training_v5.py",
    "verify_training_capacity_v2.py": "verify_training_capacity_v2.py",
    "canonical_mapper.py": "canonical_mapper.py",
    "long_context_runtime_v3.py": "long_context_runtime_v3.py",
    "attention_recompute_v1.py": "attention_recompute_v1.py",
    "cross_family_alignment_fast.py": "research/router/research/real_kv_transfer/cross_family_alignment_fast.py",
    "cross_family_multigpu.py": "research/router/research/real_kv_transfer/cross_family_multigpu.py",
    "cross_family_training.py": "research/router/research/real_kv_transfer/cross_family_training.py",
    "cross_family_prefill.py": "research/router/research/real_kv_transfer/cross_family_prefill.py",
}
PREPARATION_RECEIPT_FIELDS = (
    "config_sha256",
    "projection_sha256",
    "preparation_done_sha256",
    "freshness_attestation_sha256",
    "freshness_done_sha256",
    "public_model_manifest_sha256",
    "selection_sha256",
    "selection_done_sha256",
    "selection_reservation_sha256",
    "selector_source_sha256",
    "source_manifest_sha256",
)
ATTENTION_COUNTERS = {
    "wrapper_calls": 2880,
    "masked_calls": 2560,
    "delegated_calls": 320,
    "checkpointed_calls": 2560,
    "kernel_forward_calls": 2560,
    "kernel_recompute_calls": 2560,
}
RECIPE = {
    "updates": 64,
    "contexts_per_update": 4,
    "questions_per_update": 32,
    "token_chunk_size": 1024,
    "rank": 64,
    "alignment": "overlap",
    "optimizer": {
        "name": "AdamW",
        "lr": 3.75e-6,
        "eps": 1e-6,
        "weight_decay": 0.001,
        "foreach": False,
        "parameters": ["down", "up"],
    },
}
NUMERICAL_POLICY = {
    "torch_num_threads": 8,
    "torch_seed": 202610090,
    "python_random_seed": 202610090,
    "float32_matmul_precision": "highest",
    "cuda_matmul_allow_tf32": False,
    "cuda_initialized": False,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"required immutable JSON is absent: {path}")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _finite_state(state: Mapping[str, torch.Tensor]) -> bool:
    return all(
        not tensor.is_floating_point() or bool(torch.isfinite(tensor).all())
        for tensor in state.values()
    )


def _load_parent(path: Path, expected_sha256: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or sha256_file(path) != expected_sha256:
        raise ValueError("selected parent bytes differ")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or set(payload) != PARENT_FIELDS:
        raise ValueError("selected parent payload schema differs")
    state = payload.get("state_dict")
    if (
        payload.get("step") != 512
        or payload.get("rank") != 64
        or payload.get("alignment") != "overlap"
        or not isinstance(payload.get("source"), str)
        or not isinstance(payload.get("target"), str)
        or not isinstance(payload.get("config"), Mapping)
        or not isinstance(state, Mapping)
        or set(TRAINABLE_FIELDS) - set(state)
        or any(not isinstance(name, str) or not isinstance(tensor, torch.Tensor) for name, tensor in state.items())
        or not _finite_state(state)
    ):
        raise ValueError("selected parent metadata or state differs")
    return payload


def verify_selected_parent_transfer(parent: Path) -> dict[str, Any]:
    """Validate the pinned user authorization and selected-file transfer chain."""

    approval_path = parent.parent / "USER-APPROVAL.json"
    receipt_path = parent.parent / "TRANSFER-VERIFIED.json"
    if (
        str(parent) != PARENT_DESTINATION_PATH
        or parent.is_symlink()
        or not approval_path.is_file()
        or approval_path.is_symlink()
        or sha256_file(approval_path) != USER_APPROVAL_SHA256
        or not receipt_path.is_file()
        or receipt_path.is_symlink()
        or sha256_file(receipt_path) != TRANSFER_RECEIPT_SHA256
    ):
        raise ValueError("selected parent authorization/transfer files differ")
    approval = _read_json(approval_path)
    receipt = _read_json(receipt_path)
    approval_fields = {
        "recorded_at", "user_message", "responding_to", "source_host",
        "destination_host", "authorized_source_manifest_sha256",
        "authorized_parent_source", "authorized_parent_destination",
        "authorized_parent_bytes", "authorized_parent_sha256", "scope", "choice",
        "prior_automatic_review_denials_disclosed",
    }
    receipt_fields = {
        "schema", "status", "source_host", "destination_host", "source_path",
        "destination_path", "bytes", "sha256", "approval_sha256",
        "source_verified_epoch", "destination_verified_epoch", "source_preserved",
        "transfer_method", "destination_machine_sha256", "mode",
    }
    epochs = (receipt.get("source_verified_epoch"), receipt.get("destination_verified_epoch"))
    if (
        set(approval) != approval_fields
        or isinstance(approval.get("recorded_at"), bool)
        or not isinstance(approval.get("recorded_at"), (int, float))
        or not math.isfinite(float(approval["recorded_at"]))
        or approval["recorded_at"] <= 0
        or approval.get("user_message") != "start it all"
        or approval.get("source_host") != PARENT_SOURCE_HOST
        or approval.get("destination_host") != PARENT_DESTINATION_HOST
        or approval.get("authorized_source_manifest_sha256") != CAPACITY_SOURCE_MANIFEST_SHA256
        or approval.get("authorized_parent_source") != PARENT_SOURCE_PATH
        or approval.get("authorized_parent_destination") != PARENT_DESTINATION_PATH
        or approval.get("authorized_parent_bytes") != PARENT_BYTES
        or approval.get("authorized_parent_sha256") != PARENT_SHA256
        or approval.get("choice") != "selected_mapper_continuations"
        or approval.get("prior_automatic_review_denials_disclosed") is not True
        or set(receipt) != receipt_fields
        or receipt.get("schema") != "selected-parent-transfer-v1"
        or receipt.get("status") != "complete"
        or receipt.get("source_host") != PARENT_SOURCE_HOST
        or receipt.get("destination_host") != PARENT_DESTINATION_HOST
        or receipt.get("source_path") != PARENT_SOURCE_PATH
        or receipt.get("destination_path") != PARENT_DESTINATION_PATH
        or receipt.get("bytes") != PARENT_BYTES
        or receipt.get("sha256") != PARENT_SHA256
        or receipt.get("approval_sha256") != USER_APPROVAL_SHA256
        or any(isinstance(epoch, bool) or not isinstance(epoch, (int, float)) or not math.isfinite(float(epoch)) or epoch <= 0 for epoch in epochs)
        or receipt.get("source_preserved") is not True
        or receipt.get("transfer_method") != "scp-3-selected-file-only"
        or receipt.get("destination_machine_sha256") != A100_MACHINE_SHA256
        or receipt.get("mode") != "0400"
        or not parent.is_file()
        or parent.stat().st_size != PARENT_BYTES
        or stat.S_IMODE(parent.stat().st_mode) != 0o400
        or sha256_file(parent) != PARENT_SHA256
    ):
        raise ValueError("selected parent authorization/transfer contract differs")
    return {
        "approval_sha256": USER_APPROVAL_SHA256,
        "transfer_receipt_sha256": TRANSFER_RECEIPT_SHA256,
        "parent_sha256": PARENT_SHA256,
    }


def verify_resolved_source_bundle(
    *, config: Mapping[str, Any], source_resolved: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, str]]:
    """Rehash the fixed template and resolved source; allow only the capacity pin edit."""

    template = Path(str(config.get("template")))
    resolved = Path(str(config.get("resolved_source")))
    template_manifest_path = template / "source-manifest.json"
    resolved_manifest_path = resolved / "source-manifest.json"
    if (
        template.is_symlink()
        or resolved.is_symlink()
        or not template.is_dir()
        or not resolved.is_dir()
        or sha256_file(template_manifest_path) != TEMPLATE_MANIFEST_SHA256
    ):
        raise ValueError("fixed template or resolved source namespace differs")
    template_manifest = _read_json(template_manifest_path)
    resolved_manifest = _read_json(resolved_manifest_path)
    template_files = template_manifest.get("files")
    resolved_files = resolved_manifest.get("files")
    capacity_done = resolved_manifest.get("capacity_done_sha256")
    if (
        template_manifest.get("version") != "training-template-v5"
        or not isinstance(template_files, Mapping)
        or resolved_manifest.get("version") != "training-src-v5-resolved"
        or resolved_manifest.get("template_manifest_sha256") != TEMPLATE_MANIFEST_SHA256
        or not _is_sha256(capacity_done)
        or source_resolved.get("capacity_done_sha256") != capacity_done
        or not isinstance(resolved_files, Mapping)
        or set(resolved_files) != set(template_files)
        or sha256_file(resolved_manifest_path) != source_resolved.get("resolved_manifest_sha256")
    ):
        raise ValueError("template/resolved source manifest contract differs")
    actual_files = {
        str(path.relative_to(resolved))
        for path in resolved.rglob("*")
        if path.is_file() or path.is_symlink()
    }
    if actual_files != set(resolved_files) | {"source-manifest.json"}:
        raise ValueError("resolved source contains missing or unexpected files")
    sentinel = "CAPACITY_DONE_SHA256: str | None = None"
    replacement = f'CAPACITY_DONE_SHA256: str | None = "{capacity_done}"'
    for relative, expected_template_sha in template_files.items():
        if not isinstance(relative, str) or not _is_sha256(expected_template_sha):
            raise ValueError("template source inventory differs")
        template_path = template / relative
        resolved_path = resolved / relative
        if (
            Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or template_path.is_symlink()
            or resolved_path.is_symlink()
            or not template_path.is_file()
            or not resolved_path.is_file()
            or sha256_file(template_path) != expected_template_sha
            or sha256_file(resolved_path) != resolved_files[relative]
        ):
            raise ValueError(f"source bytes differ: {relative}")
        template_bytes = template_path.read_bytes()
        resolved_bytes = resolved_path.read_bytes()
        if relative == "verify_training_capacity_v2.py":
            template_text = template_bytes.decode()
            resolved_text = resolved_bytes.decode()
            if template_text.count(sentinel) != 1 or resolved_text.count(replacement) != 1:
                raise ValueError("capacity verifier literal inventory differs")
            if resolved_text.replace(replacement, sentinel) != template_text:
                raise ValueError("capacity verifier changed beyond the admitted DONE literal")
        elif resolved_bytes != template_bytes:
            raise ValueError(f"resolved source changed from fixed template: {relative}")
    provenance = {
        basename: str(resolved_files[relative])
        for basename, relative in RUNTIME_SOURCE_PATHS.items()
    }
    return resolved_manifest, provenance


def verify_capacity_done_chain(
    *,
    resolved_manifest: Mapping[str, Any],
    source_resolved: Mapping[str, Any],
    cpu_proof: Mapping[str, Any],
    launch_receipt: Mapping[str, Any],
    arm_capacity_policy: Mapping[str, Any],
    capacity_done_path: Path,
) -> str:
    """Require one real capacity terminal digest across every admission layer."""

    expected = resolved_manifest.get("capacity_done_sha256")
    values = (
        source_resolved.get("capacity_done_sha256"),
        cpu_proof.get("capacity_done_sha256"),
        launch_receipt.get("capacity_done_sha256"),
        arm_capacity_policy.get("capacity_done_sha256"),
    )
    if (
        not _is_sha256(expected)
        or any(value != expected for value in values)
        or capacity_done_path.is_symlink()
        or not capacity_done_path.is_file()
        or sha256_file(capacity_done_path) != expected
    ):
        raise ValueError("capacity DONE digest differs across the training admission chain")
    assert isinstance(expected, str)
    return expected


def _verify_checkpoint(
    path: Path,
    *,
    expected_sha256: str,
    expected_parent_sha256: str,
    expected_update: int,
    expected_budget: int,
    expected_state: Mapping[str, torch.Tensor],
) -> dict[str, str]:
    if path.is_symlink() or not path.is_file() or sha256_file(path) != expected_sha256:
        raise ValueError(f"checkpoint bytes differ: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    expected_fields = {"schema_version", "parent_sha256", "update", "budget", "state_dict"}
    state = payload.get("state_dict") if isinstance(payload, Mapping) else None
    if (
        not isinstance(payload, Mapping)
        or set(payload) != expected_fields
        or payload.get("schema_version") != TRAINING_SCHEMA
        or payload.get("parent_sha256") != expected_parent_sha256
        or payload.get("update") != expected_update
        or payload.get("budget") != expected_budget
        or not isinstance(state, Mapping)
        or set(state) != TRAINABLE_FIELDS
    ):
        raise ValueError(f"checkpoint contract differs: {path}")
    for name in sorted(TRAINABLE_FIELDS):
        tensor = state[name]
        if (
            not isinstance(tensor, torch.Tensor)
            or tuple(tensor.shape) != tuple(expected_state[name].shape)
            or tensor.dtype != expected_state[name].dtype
            or (tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()))
        ):
            raise ValueError(f"checkpoint tensor differs: {path}:{name}")
    return {name: tensor_sha256(state[name]) for name in sorted(TRAINABLE_FIELDS)}


def _validate_state_report(report: Any, *, require_changed: bool = False) -> None:
    if (
        not isinstance(report, Mapping)
        or report.get("all_floating_state_finite") is not True
        or report.get("frozen_state_bit_identical") is not True
        or not isinstance(report.get("frozen_state_sha256"), Mapping)
        or not isinstance(report.get("trainable_state_sha256"), Mapping)
        or set(report["trainable_state_sha256"]) != TRAINABLE_FIELDS
        or any(not _is_sha256(value) for value in report["frozen_state_sha256"].values())
        or any(not _is_sha256(value) for value in report["trainable_state_sha256"].values())
    ):
        raise ValueError("mapper state receipt differs")
    if require_changed and not report["frozen_state_bit_identical"]:
        raise ValueError("frozen mapper state changed")


@dataclass(frozen=True)
class AdmittedArm:
    budget: int
    checkpoint_path: Path
    checkpoint_sha256: str
    done_sha256: str
    parent_sha256: str
    source_provenance_sha256: str
    residual_state_sha256: Mapping[str, str]
    update_rows_sha256: str

    def public_proof(self) -> dict[str, Any]:
        return {
            "budget": self.budget,
            "checkpoint_sha256": self.checkpoint_sha256,
            "done_sha256": self.done_sha256,
            "parent_sha256": self.parent_sha256,
            "source_provenance_sha256": self.source_provenance_sha256,
            "residual_state_sha256": dict(self.residual_state_sha256),
            "update_rows_sha256": self.update_rows_sha256,
        }


@dataclass(frozen=True)
class CampaignAdmission:
    parent_path: Path
    parent_sha256: str
    controller_done_sha256: str
    supervisor_done_sha256: str
    deployment_config_sha256: str
    arms: Mapping[int, AdmittedArm]

    def public_proof(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA,
            "parent_sha256": self.parent_sha256,
            "controller_done_sha256": self.controller_done_sha256,
            "supervisor_done_sha256": self.supervisor_done_sha256,
            "deployment_config_sha256": self.deployment_config_sha256,
            "recipe": RECIPE,
            "arms": {str(budget): self.arms[budget].public_proof() for budget in BUDGETS},
        }


def verify_training_arm(
    arm_root: Path,
    *,
    budget: int,
    parent_sha256: str,
    parent_state: Mapping[str, torch.Tensor],
    expected_source_provenance: Mapping[str, str],
) -> AdmittedArm:
    """Verify all 64 immutable update rows/checkpoints and the terminal receipt."""

    if budget not in BUDGETS or arm_root.name != f"train-{budget:05d}":
        raise ValueError("training arm budget or directory differs")
    if (arm_root / "FAILED.json").exists() or (arm_root / "PARTIAL.json").exists():
        raise ValueError("training arm contains a failure/partial marker")
    reservation_path = arm_root / "RESERVED.json"
    models_path = arm_root / "MODELS.json"
    done_path = arm_root / "DONE.json"
    reservation = _read_json(reservation_path)
    models = _read_json(models_path)
    done = _read_json(done_path)
    provenance = reservation.get("runtime_source_provenance")
    capacity_policy = reservation.get("capacity_admission_policy")
    capacity = reservation.get("public_capacity")
    parent_transfer = reservation.get("parent_transfer")
    if (
        reservation.get("schema_version") != TRAINING_SCHEMA
        or reservation.get("mode") != "train"
        or reservation.get("budget") != budget
        or reservation.get("token_chunk_size") != RECIPE["token_chunk_size"]
        or reservation.get("parent_sha256") != parent_sha256
        or provenance != dict(expected_source_provenance)
        or set(provenance or {}) != RUNTIME_SOURCE_FILES
        or any(not _is_sha256(value) for value in (provenance or {}).values())
        or (provenance or {}).get("run_training_v5.py") != TRAINING_RUNNER_SHA256
        or reservation.get("numerical_policy") != NUMERICAL_POLICY
        or not isinstance(capacity_policy, Mapping)
        or capacity_policy.get("capacity_runner_sha256") != CAPACITY_RUNNER_SHA256
        or capacity_policy.get("capacity_source_manifest_sha256") != CAPACITY_SOURCE_MANIFEST_SHA256
        or capacity_policy.get("canonical_qualification_done_sha256") != CANONICAL_QUALIFICATION_DONE_SHA256
        or not _is_sha256(capacity_policy.get("capacity_done_sha256"))
        or not isinstance(capacity, Mapping)
        or capacity.get("capacity_done_sha256") != capacity_policy.get("capacity_done_sha256")
        or not isinstance(parent_transfer, Mapping)
        or parent_transfer.get("parent_sha256") != parent_sha256
        or parent_transfer.get("choice") != "selected_mapper_continuations"
        or any(not _is_sha256(reservation.get(field)) for field in PREPARATION_RECEIPT_FIELDS)
    ):
        raise ValueError("training reservation differs")
    parent_metadata = models.get("parent_metadata")
    if (
        models.get("schema_version") != TRAINING_SCHEMA
        or models.get("reservation_sha256") != sha256_file(reservation_path)
        or models.get("runtime_source_provenance") != provenance
        or not isinstance(parent_metadata, Mapping)
        or parent_metadata.get("step") != 512
        or parent_metadata.get("rank") != 64
        or parent_metadata.get("alignment") != "overlap"
    ):
        raise ValueError("training model receipt differs")
    _validate_state_report(models.get("state_before"))
    parent_frozen_hashes = {
        name: tensor_sha256(tensor)
        for name, tensor in parent_state.items()
        if name not in TRAINABLE_FIELDS
    }
    parent_residual_hashes = {
        name: tensor_sha256(parent_state[name]) for name in sorted(TRAINABLE_FIELDS)
    }
    if (
        models["state_before"]["frozen_state_sha256"] != parent_frozen_hashes
        or models["state_before"]["trainable_state_sha256"] != parent_residual_hashes
    ):
        raise ValueError("initial mapper state receipt differs from selected parent")

    update_paths = sorted((arm_root / "updates").glob("update-*.json"))
    checkpoint_paths = sorted((arm_root / "checkpoints").glob("update-*.pt"))
    expected_update_paths = [arm_root / "updates" / f"update-{i:05d}.json" for i in range(1, 65)]
    expected_checkpoint_paths = [arm_root / "checkpoints" / f"update-{i:05d}.pt" for i in range(1, 65)]
    if update_paths != expected_update_paths or checkpoint_paths != expected_checkpoint_paths:
        raise ValueError("training arm update/checkpoint inventory differs")

    rows: list[dict[str, Any]] = []
    residual_hashes: dict[str, str] | None = None
    for update, (row_path, checkpoint_path) in enumerate(
        zip(update_paths, checkpoint_paths, strict=True), start=1
    ):
        row = _read_json(row_path)
        if (
            row.get("schema_version") != TRAINING_SCHEMA
            or row.get("update") != update
            or row.get("checkpoint") != f"checkpoints/update-{update:05d}.pt"
            or not _is_sha256(row.get("checkpoint_sha256"))
            or row.get("attention_recompute_counters") != ATTENTION_COUNTERS
            or not isinstance(row.get("attention_recompute_policy"), Mapping)
            or row["attention_recompute_policy"].get("schema") != "scale72-attention-recompute-policy/v1"
            or row["attention_recompute_policy"].get("alias") != "sdpa_recompute_kv"
            or row["attention_recompute_policy"].get("transformers_version") != "4.57.3"
            or row["attention_recompute_policy"].get("checkpoint_use_reentrant") is not False
            or row["attention_recompute_policy"].get("checkpoint_boundary") != "attention-interface-after-cache-update"
            or row["attention_recompute_policy"].get("scope") != "qwen-target-only"
            or not isinstance(row.get("context_names"), list)
            or len(row["context_names"]) != 4
            or not isinstance(row.get("source_tokens"), list)
            or len(row["source_tokens"]) != 4
            or not isinstance(row.get("target_prefix_tokens"), list)
            or len(row["target_prefix_tokens"]) != 4
            or not isinstance(row.get("objective"), Mapping)
            or row["objective"].get("contexts") != 4
            or row["objective"].get("questions") != 32
        ):
            raise ValueError(f"training update row differs: {update}")
        _validate_state_report(row.get("post_step_state"))
        if row["post_step_state"]["frozen_state_sha256"] != parent_frozen_hashes:
            raise ValueError(f"frozen mapper state changed in update receipt: {update}")
        residual_hashes = _verify_checkpoint(
            checkpoint_path,
            expected_sha256=row["checkpoint_sha256"],
            expected_parent_sha256=parent_sha256,
            expected_update=update,
            expected_budget=budget,
            expected_state=parent_state,
        )
        if row["post_step_state"]["trainable_state_sha256"] != residual_hashes:
            raise ValueError(f"checkpoint state hashes differ from update row: {update}")
        rows.append(row)
    assert residual_hashes is not None
    if (
        done.get("schema_version") != TRAINING_SCHEMA
        or done.get("status") != "complete"
        or done.get("mode") != "train"
        or done.get("budget") != budget
        or done.get("updates") != 64
        or done.get("reservation_sha256") != sha256_file(reservation_path)
        or done.get("models_sha256") != sha256_file(models_path)
        or done.get("final_checkpoint_sha256") != rows[-1]["checkpoint_sha256"]
        or done.get("runtime_source_provenance") != provenance
        or done.get("attention_recompute_updates_sha256")
        != hash_json([row["attention_recompute_counters"] for row in rows])
        or done.get("attention_recompute_policy") != rows[-1]["attention_recompute_policy"]
        or done.get("residual_state_changed") != {"down": True, "up": True}
        or done.get("numerical_policy") != reservation.get("numerical_policy")
        or not isinstance(done.get("finished_at"), (int, float))
        or not math.isfinite(float(done["finished_at"]))
        or float(done["finished_at"]) <= float(reservation.get("started_at", math.inf))
    ):
        raise ValueError("training terminal receipt differs")
    _validate_state_report(done.get("state_after"), require_changed=True)
    if done["state_after"]["frozen_state_sha256"] != parent_frozen_hashes:
        raise ValueError("terminal frozen mapper state differs from selected parent")
    if done["state_after"]["trainable_state_sha256"] != residual_hashes:
        raise ValueError("terminal mapper state differs from update-64 checkpoint")
    return AdmittedArm(
        budget=budget,
        checkpoint_path=checkpoint_paths[-1],
        checkpoint_sha256=rows[-1]["checkpoint_sha256"],
        done_sha256=sha256_file(done_path),
        parent_sha256=parent_sha256,
        source_provenance_sha256=hash_json(provenance),
        residual_state_sha256=residual_hashes,
        update_rows_sha256=hash_json([sha256_file(path) for path in update_paths]),
    )


def required_production_evidence(
    campaign_root: Path,
    *,
    controller_done: Path,
    supervisor_done: Path,
    deployment_config: Path,
) -> list[str]:
    """List concrete absent evidence; no future terminal digest is invented."""

    paths: Sequence[Path] = (
        controller_done,
        supervisor_done,
        deployment_config,
        *(campaign_root / f"train-{budget:05d}" / "DONE.json" for budget in BUDGETS),
    )
    return [str(path) for path in paths if not path.is_file() or path.is_symlink()]


def admit_complete_campaign(
    campaign_root: Path,
    *,
    parent_path: Path,
    controller_done: Path,
    supervisor_done: Path,
    deployment_config: Path,
) -> CampaignAdmission:
    """Admit a completed production chain, or fail closed with required evidence."""

    missing = required_production_evidence(
        campaign_root,
        controller_done=controller_done,
        supervisor_done=supervisor_done,
        deployment_config=deployment_config,
    )
    if missing:
        raise RuntimeError("training checkpoint admission remains closed; missing: " + ", ".join(missing))
    if sha256_file(deployment_config) != DEPLOYMENT_CONFIG_SHA256:
        raise ValueError("training deployment config differs")
    config = _read_json(deployment_config)
    controller = _read_json(controller_done)
    supervisor = _read_json(supervisor_done)
    controller_root = controller_done.parent
    controller_reserved_path = controller_root / "RESERVED.json"
    source_resolved_path = controller_root / "SOURCE-RESOLVED.json"
    cpu_admission_path = controller_root / "CPU-ADMISSION.json"
    controller_reserved = _read_json(controller_reserved_path)
    source_resolved = _read_json(source_resolved_path)
    cpu_admission = _read_json(cpu_admission_path)
    if (
        controller.get("schema") != CONTROLLER_SCHEMA
        or controller.get("status") != "training_supervisor_admitted"
        or controller_reserved.get("deployment_config_sha256") != DEPLOYMENT_CONFIG_SHA256
        or controller.get("source_resolved_sha256") != sha256_file(source_resolved_path)
        or controller.get("cpu_admission_sha256") != sha256_file(cpu_admission_path)
        or not _is_sha256(controller.get("training_launch_receipt_sha256"))
    ):
        raise ValueError("training controller terminal receipt differs")
    phases = config.get("phases")
    expected_names = [f"smoke-{budget:05d}" for budget in BUDGETS]
    expected_names += [f"train-{budget:05d}" for budget in BUDGETS]
    if (
        not isinstance(phases, list)
        or len(phases) != 10
        or [phase.get("name") for phase in phases if isinstance(phase, Mapping)] != expected_names
    ):
        raise ValueError("training deployment phase contract differs")
    supervisor_root = supervisor_done.parent
    phase_manifest_path = Path(str(config.get("training_phase_manifest")))
    launch_receipt_path = Path(str(config.get("training_launch_receipt")))
    supervisor_reserved_path = supervisor_root / "RESERVED.json"
    supervisor_admitted_path = supervisor_root / "ADMITTED.json"
    phase_manifest = _read_json(phase_manifest_path)
    launch_receipt = _read_json(launch_receipt_path)
    supervisor_reserved = _read_json(supervisor_reserved_path)
    _read_json(supervisor_admitted_path)
    if (
        set(supervisor) != {"completed", "phases"}
        or supervisor.get("phases") != 10
        or phase_manifest.get("phases") != phases
        or phase_manifest.get("source_manifest_sha256") != source_resolved.get("resolved_manifest_sha256")
        or controller.get("training_phase_manifest_sha256") != sha256_file(phase_manifest_path)
        or controller.get("training_launch_receipt_sha256") != sha256_file(launch_receipt_path)
        or controller.get("training_supervisor_reservation_sha256") != sha256_file(supervisor_reserved_path)
        or controller.get("training_supervisor_admitted_sha256") != sha256_file(supervisor_admitted_path)
        or supervisor_reserved.get("phase_manifest_sha256") != sha256_file(phase_manifest_path)
        or launch_receipt.get("phase_manifest_sha256") != sha256_file(phase_manifest_path)
        or launch_receipt.get("source_manifest_sha256") != source_resolved.get("resolved_manifest_sha256")
    ):
        raise ValueError("training supervisor terminal chain differs")
    for name, phase in zip(expected_names, phases, strict=True):
        started = _read_json(supervisor_root / f"{name}-started.json")
        exited = _read_json(supervisor_root / f"{name}-exit.json")
        if started.get("command") != phase.get("command") or exited.get("exit_code") != 0:
            raise ValueError(f"training supervisor phase differs: {name}")
    resolved_source = Path(str(config.get("resolved_source")))
    resolved_manifest_path = resolved_source / "source-manifest.json"
    resolved_manifest, expected_runtime_provenance = verify_resolved_source_bundle(
        config=config, source_resolved=source_resolved
    )
    if (
        sha256_file(resolved_manifest_path) != source_resolved.get("resolved_manifest_sha256")
        or phase_manifest.get("source") != str(resolved_source)
        or not isinstance(resolved_manifest.get("files"), Mapping)
        or cpu_admission.get("proof", {}).get("resolved_manifest_sha256")
        != source_resolved.get("resolved_manifest_sha256")
        or str(config.get("training_output")) != str(campaign_root)
        or str(config.get("parent_transfer_receipt")) != str(parent_path.parent / "TRANSFER-VERIFIED.json")
    ):
        raise ValueError("resolved training source/controller binding differs")
    verify_selected_parent_transfer(parent_path)
    parent = _load_parent(parent_path, PARENT_SHA256)
    parent_state = parent["state_dict"]
    provenance: Mapping[str, str] | None = None
    common_lineage: dict[str, Any] | None = None
    arms: dict[int, AdmittedArm] = {}
    for budget in BUDGETS:
        reservation = _read_json(campaign_root / f"train-{budget:05d}" / "RESERVED.json")
        candidate = reservation.get("runtime_source_provenance")
        if not isinstance(candidate, Mapping):
            raise ValueError("runtime source provenance is absent")
        if provenance is None:
            provenance = {str(name): str(value) for name, value in candidate.items()}
            if provenance != expected_runtime_provenance:
                raise ValueError("arm runtime provenance differs from resolved source manifest")
        elif dict(candidate) != dict(provenance):
            raise ValueError("training arms do not share one runtime source closure")
        lineage = {
            field: reservation.get(field) for field in PREPARATION_RECEIPT_FIELDS
        }
        lineage.update(
            {
                "parent_transfer": reservation.get("parent_transfer"),
                "capacity_admission_policy": reservation.get("capacity_admission_policy"),
                "numerical_policy": reservation.get("numerical_policy"),
            }
        )
        if common_lineage is None:
            common_lineage = lineage
        elif lineage != common_lineage:
            raise ValueError("training arms do not share one preparation/capacity/parent lineage")
        arms[budget] = verify_training_arm(
            campaign_root / f"train-{budget:05d}",
            budget=budget,
            parent_sha256=PARENT_SHA256,
            parent_state=parent_state,
            expected_source_provenance=provenance,
        )
    cpu_proof = cpu_admission.get("proof")
    if (
        not isinstance(cpu_proof, Mapping)
        or cpu_proof.get("runtime_source_provenance") != dict(provenance or {})
        or not isinstance(cpu_proof.get("parent_transfer"), Mapping)
        or cpu_proof["parent_transfer"].get("parent_sha256") != PARENT_SHA256
        or common_lineage is None
        or cpu_proof.get("capacity_done_sha256")
        != common_lineage["capacity_admission_policy"].get("capacity_done_sha256")
    ):
        raise ValueError("controller CPU admission differs from completed training arms")
    assert isinstance(cpu_proof, Mapping)
    assert common_lineage is not None
    arm_capacity_policy = common_lineage["capacity_admission_policy"]
    if not isinstance(arm_capacity_policy, Mapping):
        raise ValueError("training arm capacity policy differs")
    verify_capacity_done_chain(
        resolved_manifest=resolved_manifest,
        source_resolved=source_resolved,
        cpu_proof=cpu_proof,
        launch_receipt=launch_receipt,
        arm_capacity_policy=arm_capacity_policy,
        capacity_done_path=Path(str(config.get("capacity_root"))) / "DONE.json",
    )
    return CampaignAdmission(
        parent_path=parent_path,
        parent_sha256=PARENT_SHA256,
        controller_done_sha256=sha256_file(controller_done),
        supervisor_done_sha256=sha256_file(supervisor_done),
        deployment_config_sha256=DEPLOYMENT_CONFIG_SHA256,
        arms=arms,
    )


def reset_and_apply_configuration(
    mapper: torch.nn.Module,
    *,
    parent_path: Path,
    parent_sha256: str,
    arm: AdmittedArm | None,
) -> dict[str, Any]:
    """Reset the complete parent, then optionally overlay admitted down/up locally."""

    parent = _load_parent(parent_path, parent_sha256)
    parent_state = parent["state_dict"]
    actual = mapper.state_dict()
    if set(actual) != set(parent_state) or any(
        tuple(actual[name].shape) != tuple(parent_state[name].shape)
        or actual[name].dtype != parent_state[name].dtype
        for name in actual
    ):
        raise ValueError("mapper inventory or shape differs from selected parent")
    mapper.load_state_dict(parent_state, strict=True)
    reset_state = mapper.state_dict()
    parent_state_hashes = {name: tensor_sha256(tensor) for name, tensor in parent_state.items()}
    if {name: tensor_sha256(tensor) for name, tensor in reset_state.items()} != parent_state_hashes:
        raise RuntimeError("full selected-parent reset is not bit-identical")
    frozen_before = {
        name: tensor_sha256(tensor)
        for name, tensor in reset_state.items()
        if name not in TRAINABLE_FIELDS
    }
    parent_residual = {name: tensor_sha256(reset_state[name]) for name in sorted(TRAINABLE_FIELDS)}
    overlay_hashes: Mapping[str, str] | None = None
    if arm is not None:
        if arm.parent_sha256 != parent_sha256 or arm.budget not in BUDGETS:
            raise ValueError("admitted arm lineage differs")
        overlay_hashes = _verify_checkpoint(
            arm.checkpoint_path,
            expected_sha256=arm.checkpoint_sha256,
            expected_parent_sha256=parent_sha256,
            expected_update=64,
            expected_budget=arm.budget,
            expected_state=parent_state,
        )
        if dict(overlay_hashes) != dict(arm.residual_state_sha256):
            raise ValueError("admitted residual proof differs")
        checkpoint = torch.load(arm.checkpoint_path, map_location="cpu", weights_only=True)
        with torch.no_grad():
            for name in sorted(TRAINABLE_FIELDS):
                actual[name].copy_(checkpoint["state_dict"][name].to(device=actual[name].device, dtype=actual[name].dtype))
    final_state = mapper.state_dict()
    frozen_after = {
        name: tensor_sha256(tensor)
        for name, tensor in final_state.items()
        if name not in TRAINABLE_FIELDS
    }
    if frozen_after != frozen_before or not _finite_state(final_state):
        raise RuntimeError("frozen mapper state changed or final state is nonfinite")
    final_residual = {name: tensor_sha256(final_state[name]) for name in sorted(TRAINABLE_FIELDS)}
    if overlay_hashes is not None and final_residual != dict(overlay_hashes):
        raise RuntimeError("residual overlay differs after application")
    return {
        "schema_version": SCHEMA,
        "configuration": "untouched-parent" if arm is None else f"arm-train-{arm.budget:05d}",
        "parent_sha256": parent_sha256,
        "parent_residual_state_sha256": parent_residual,
        "residual_checkpoint_sha256": None if arm is None else arm.checkpoint_sha256,
        "residual_state_sha256": final_residual,
        "frozen_state_sha256": frozen_after,
        "frozen_state_unchanged": True,
        "full_parent_reset": True,
    }
