"""Prepare an in-memory bundle for the fixed one-arm direct-map training run.

The builder reads metadata and code only.  It never opens a tensor, writes an
artifact, creates an archive, uploads a payload, or starts training.  The future
root-owned operator is responsible for writing reviewed returned bytes.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
CAMPAIGN = STUDY.parent
HISTORICAL = CAMPAIGN / "qwen-granite-cache-supervision-v1/training-v1"
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/qwen-granite-direct-map-quality-v1/training-v1"
)
REMOTE_CODE = REMOTE_ROOT / "code-v1"

FLAGS = dict.fromkeys(
    (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    ),
    False,
)
PROSPECTIVE_SHA256 = "82eddb11ed56fa6655a82f66c254d056cd01682cd13c7a3f5ba4f3c21a960279"
PREFLIGHT_SHA256 = "79fef023b32c81f1199bb6eafd42a3db6d9cc170440b706022ccac343d58b5d5"
HISTORICAL_CONFIG_SHA256 = (
    "d71406ad1ac8099de5fc335d4852149ef26c3552d85dfbe178f4113a6fae5d61"
)
DIRECT_MAP_SHA256 = "2ff7d727acc096f666afd5fcad4b956732b4eced9d6d04860ab9cc95894369b9"
SCHEDULE_SHA256 = "c9c899cd0872f565dcf19badf05bf237f10f325ad7550ddb5584741501c77a32"
DIRECT_MAP = [
    0,
    4,
    7,
    7,
    8,
    9,
    9,
    9,
    9,
    9,
    12,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    30,
    35,
]
REQUIRED_CODE_ROLES = {"driver", "launcher"}
REQUIRED_LOCAL_CODE = {
    "train_one_arm.py": "b4e47db31395e146b48d06b4642408a08a035d2cdcd32f5e2e7f3204e79ff223",
    "direct_map_initialization.py": (
        "895a78ff7edee430a6bb16da7736049efec536e5c9d17a6fb5b657532a1295a6"
    ),
}
HISTORICAL_HELPERS = {
    "continuation_scoring",
    "fit_probe",
    "mesh_adapter",
    "mesh_architectures",
    "mesh_rendering",
    "objective_switch",
    "resource_guard",
    "roster_runtime",
    "selected_layer_training",
    "train_core",
    "transfer_runtime",
}
FIXED_ARTIFACTS = {
    "accepted_closure",
    "accepted_config",
    "accepted_result",
    "accepted_training",
    "endpoint_frozen",
    "endpoint_metadata",
    "proposal",
    "proposal_review",
    "runtime_controls",
    "starting_metadata",
}


class TrainingBundleError(RuntimeError):
    """The prospective one-arm payload contract is incomplete or changed."""


def encoded(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _valid_binding(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and set(value) == {"path", "bytes", "sha256"}
        and isinstance(value.get("path"), str)
        and type(value.get("bytes")) is int
        and value["bytes"] > 0
        and isinstance(value.get("sha256"), str)
        and len(value["sha256"]) == 64
    )


def _same(left: Any, right: Any) -> bool:
    return (
        _valid_binding(left)
        and _valid_binding(right)
        and left["bytes"] == right["bytes"]
        and left["sha256"] == right["sha256"]
    )


def read_metadata_or_code(path: Path) -> bytes:
    """Read one same-file-descriptor metadata/code snapshot without symlinks."""

    if path.suffix not in {".json", ".jsonl", ".md", ".py"}:
        raise TrainingBundleError("metadata/code inputs only")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise TrainingBundleError("regular input required")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1 << 20):
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()
    identities = [
        (row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns)
        for row in (before, after, current)
    ]
    raw = b"".join(chunks)
    if identities[0] != identities[1] or identities[1] != identities[2]:
        raise TrainingBundleError("input changed during snapshot")
    if len(raw) != after.st_size:
        raise TrainingBundleError("short metadata/code read")
    return raw


def file_sources() -> dict[str, Path]:
    """Return the exact fixed metadata/code sources for future staging."""

    prospective_path = STUDY / "prospective-inputs-v1.json"
    prospective_raw = read_metadata_or_code(prospective_path)
    if hashlib.sha256(prospective_raw).hexdigest() != PROSPECTIVE_SHA256:
        raise TrainingBundleError("prospective inputs changed")
    prospective = json.loads(prospective_raw)
    artifacts = prospective.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise TrainingBundleError("prospective artifact inventory absent")
    sources = {
        "prospective-inputs-v1.json": prospective_path,
        "metadata-equivalence-v1.json": STUDY
        / "preflight-v1/metadata-equivalence-v1.json",
    }
    for key in FIXED_ARTIFACTS:
        row = artifacts.get(key)
        if not _valid_binding(row):
            raise TrainingBundleError("prospective binding absent: " + key)
        assert isinstance(row, Mapping)
        sources[key + Path(row["path"]).suffix] = Path(row["path"])
    historical_config = json.loads(
        read_metadata_or_code(sources["accepted_config.json"])
    )
    for name in HISTORICAL_HELPERS:
        row = historical_config.get("helpers", {}).get(name)
        if not _valid_binding(row):
            raise TrainingBundleError("historical helper absent: " + name)
        sources["helper-" + name + ".py"] = (
            HISTORICAL / "upload-v1" / Path(row["path"]).name
        )
    sources["helper-training_phase.py"] = HISTORICAL / "training_phase.py"
    for name in REQUIRED_LOCAL_CODE:
        sources[name] = ROOT / name
    if any(path.suffix == ".pt" for path in sources.values()):
        raise TrainingBundleError("tensor entered payload sources")
    return sources


def fixed_files(sources: Mapping[str, Path] | None = None) -> dict[str, bytes]:
    """Snapshot and validate all fixed inputs; tensor bindings remain stat-only."""

    selected = dict(file_sources() if sources is None else sources)
    files = {name: read_metadata_or_code(path) for name, path in selected.items()}
    if (
        hashlib.sha256(files["prospective-inputs-v1.json"]).hexdigest()
        != PROSPECTIVE_SHA256
    ):
        raise TrainingBundleError("prospective input digest changed")
    if (
        hashlib.sha256(files["metadata-equivalence-v1.json"]).hexdigest()
        != PREFLIGHT_SHA256
    ):
        raise TrainingBundleError("preflight equivalence receipt changed")
    prospective = json.loads(files["prospective-inputs-v1.json"])
    for key in FIXED_ARTIFACTS:
        name = key + Path(prospective["artifacts"][key]["path"]).suffix
        if not _same(
            binding(files[name], selected[name]), prospective["artifacts"][key]
        ):
            raise TrainingBundleError("accepted fixed artifact changed: " + key)
    if (
        hashlib.sha256(files["accepted_config.json"]).hexdigest()
        != HISTORICAL_CONFIG_SHA256
    ):
        raise TrainingBundleError("historical training config changed")
    historical = json.loads(files["accepted_config.json"])
    for name in HISTORICAL_HELPERS:
        filename = "helper-" + name + ".py"
        if not _same(
            binding(files[filename], selected[filename]), historical["helpers"][name]
        ):
            raise TrainingBundleError("accepted helper changed: " + name)
    if not _same(
        binding(
            files["helper-training_phase.py"], selected["helper-training_phase.py"]
        ),
        prospective["artifacts"]["training_driver"],
    ):
        raise TrainingBundleError("accepted historical training phase changed")
    for name, digest in REQUIRED_LOCAL_CODE.items():
        if hashlib.sha256(files[name]).hexdigest() != digest:
            raise TrainingBundleError("local training core changed: " + name)
    return files


def _validate_capture_gate(gate: Mapping[str, Any]) -> None:
    if (
        gate.get("schema") != "qwen-granite-direct-map-quality-capture-gate/v1"
        or gate.get("approved") is not True
        or gate.get("verdict") != "ACCEPT_ACTUAL_CAPTURE_FOR_TRAINING_PREREQUISITE"
        or not _valid_binding(gate.get("acceptance"))
        or not _valid_binding(gate.get("result"))
        or not _valid_binding(gate.get("physical_closure"))
        or gate.get("actual_capture") is not True
        or any(gate.get(key) is not False for key in FLAGS)
    ):
        raise TrainingBundleError("actual accepted P capture is absent")


def _validate_reviewed_code(
    code_files: Mapping[str, bytes],
    code_roles: Mapping[str, str],
    review: Mapping[str, Any],
    fixed_files_by_name: Mapping[str, bytes],
) -> None:
    if set(code_roles) != REQUIRED_CODE_ROLES:
        raise TrainingBundleError("driver/launcher role bindings required")
    if any(Path(name).name != name or not name.endswith(".py") for name in code_files):
        raise TrainingBundleError("flat Python code payload required")
    if set(code_files) & set(fixed_files_by_name):
        raise TrainingBundleError("dynamic code collides with fixed payload")
    role_names = list(code_roles.values())
    if len(set(role_names)) != len(role_names) or not set(role_names) <= set(
        code_files
    ):
        raise TrainingBundleError("code role target absent or duplicated")
    if (
        review.get("schema")
        != "qwen-granite-direct-map-quality-training-code-review/v1"
        or review.get("approved") is not True
        or review.get("verdict") != "APPROVE_FIXED_ONE_ARM_DIRECT_MAP_TRAINING_CODE"
        or set(review.get("files", {})) != set(code_files) | set(REQUIRED_LOCAL_CODE)
        or any(review.get(key) is not False for key in FLAGS)
    ):
        raise TrainingBundleError("exact reviewed training code is absent")
    for name, raw in code_files.items():
        if not _same(binding(raw, Path(name)), review["files"][name]):
            raise TrainingBundleError("reviewed training code changed: " + name)
    for name in REQUIRED_LOCAL_CODE:
        if not _same(
            binding(fixed_files_by_name[name], Path(name)), review["files"][name]
        ):
            raise TrainingBundleError("reviewed fixed training core changed: " + name)


def build_config(
    files: Mapping[str, bytes],
    *,
    capture_gate: Mapping[str, Any],
    code_files: Mapping[str, bytes],
    code_roles: Mapping[str, str],
    code_review: Mapping[str, Any],
    remote_code: Path = REMOTE_CODE,
    output_root: Path = REMOTE_ROOT / "attempt-v1",
) -> dict[str, Any]:
    """Return the fixed protocol after actual-capture and code-review gates pass."""

    _validate_capture_gate(capture_gate)
    _validate_reviewed_code(code_files, code_roles, code_review, files)
    prospective = json.loads(files["prospective-inputs-v1.json"])
    preflight = json.loads(files["metadata-equivalence-v1.json"])
    historical = json.loads(files["accepted_config.json"])
    if (
        prospective.get("schema")
        != "qwen-granite-direct-map-quality-prospective-inputs/v1"
        or prospective.get("new_training_arms") != ["direct_primary_monotone"]
        or prospective.get("historical_control_retraining_allowed") is not False
        or prospective.get("schedule_sha256") != SCHEDULE_SHA256
        or prospective.get("maps", {}).get("direct_primary_monotone") != DIRECT_MAP
        or prospective.get("maps", {}).get("source_layer_zero_anchor") != 0
        or preflight.get("verdict") != "PASS_METADATA_CODE_EQUIVALENCE"
        or preflight.get("control_retraining_required") is not False
        or preflight.get("historical_tensor_files_opened") != 0
        or preflight.get("historical_tensor_hashes") != 0
        or any(prospective.get(key) is not False for key in FLAGS)
        or any(preflight.get(key) is not False for key in FLAGS)
    ):
        raise TrainingBundleError("prospective or preflight contract changed")
    artifacts = prospective["artifacts"]
    for key in ("accepted_result", "accepted_closure", "accepted_training"):
        name = key + Path(artifacts[key]["path"]).suffix
        if not _same(binding(files[name], Path(name)), artifacts[key]):
            raise TrainingBundleError("historical provenance changed: " + key)
    helpers = {
        name: binding(
            files["helper-" + name + ".py"], remote_code / ("helper-" + name + ".py")
        )
        for name in sorted(HISTORICAL_HELPERS)
    }
    helpers.update(
        training_phase=binding(
            files["helper-training_phase.py"], remote_code / "helper-training_phase.py"
        ),
        direct_map_initialization=binding(
            files["direct_map_initialization.py"],
            remote_code / "direct_map_initialization.py",
        ),
        train_one_arm=binding(
            files["train_one_arm.py"], remote_code / "train_one_arm.py"
        ),
    )
    training = {
        "arm": "direct_primary_monotone",
        "objective": "pure_kl",
        "mapping": DIRECT_MAP,
        "mapping_sha256": DIRECT_MAP_SHA256,
        "cases": 960,
        "epochs": 1,
        "updates": 960,
        "prior_updates": 2496,
        "added_updates": 960,
        "cumulative_updates": 3456,
        "optimizer_steps": 960,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        "save_only_final_endpoint": True,
        "endpoint_label": "direct_map_endpoint_03456",
        "scored_tokens": 64,
        "schedule_sha256": SCHEDULE_SHA256,
        "optimizer": prospective["fixed_training"]["optimizer"],
    }
    protocol = {
        "schema": "qwen-granite-direct-map-quality-training-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "proposal": binding(files["proposal.md"], remote_code / "proposal.md"),
        "proposal_review": binding(
            files["proposal_review.json"], remote_code / "proposal_review.json"
        ),
        "prospective_inputs": binding(
            files["prospective-inputs-v1.json"],
            remote_code / "prospective-inputs-v1.json",
        ),
        "preflight_equivalence": binding(
            files["metadata-equivalence-v1.json"],
            remote_code / "metadata-equivalence-v1.json",
        ),
        "models": prospective["models"],
        "dimensions": prospective["dimensions"],
        "manifest": historical["manifest"],
        "accepted_target_model_manifest": historical["accepted_target_model_manifest"],
        "data": historical["data"],
        "source_manifest": historical["source_manifest"],
        "training_source_manifest": historical["training_source_manifest"],
        "historical_source_policy": {
            "same_file_descriptor_stat_only": True,
            "tensor_hashes": 0,
            "copies": 0,
            "transported_tensors": 0,
        },
        "starting_checkpoint": prospective["common_start"],
        "starting_checkpoint_stat": prospective["common_start_stat"],
        "starting_checkpoint_metadata": binding(
            files["starting_metadata.json"], remote_code / "starting_metadata.json"
        ),
        "starting_adapter_manifest": historical["starting_adapter_manifest"],
        "seeded_control_checkpoint": historical["seeded_control_checkpoint"],
        "historical_control": {
            "use": "future_evaluation_comparator_only",
            "retraining_allowed": False,
            "checkpoint": prospective["historical_control"],
            "stat": prospective["historical_control_stat"],
            "metadata": binding(
                files["endpoint_metadata.json"], remote_code / "endpoint_metadata.json"
            ),
            "endpoint_freeze": binding(
                files["endpoint_frozen.json"], remote_code / "endpoint_frozen.json"
            ),
            "accepted_config": binding(
                files["accepted_config.json"], remote_code / "accepted_config.json"
            ),
            "accepted_result": binding(
                files["accepted_result.json"], remote_code / "accepted_result.json"
            ),
            "accepted_closure": binding(
                files["accepted_closure.json"], remote_code / "accepted_closure.json"
            ),
            "accepted_training": binding(
                files["accepted_training.json"], remote_code / "accepted_training.json"
            ),
        },
        "helpers": helpers,
        "code": {
            role: binding(code_files[name], remote_code / name)
            for role, name in sorted(code_roles.items())
        },
        "training": training,
        "runtime_controls": {
            "deterministic_algorithms": True,
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "cublas_workspace_config": ":4096:8",
            "rng_reset_before_runtime_and_adapter": True,
        },
        "historical_runtime_controls": binding(
            files["runtime_controls.json"], remote_code / "runtime_controls.json"
        ),
        "serialization_sources": historical["serialization_sources"],
        "cuda": historical["cuda"],
        "lock": historical["lock"],
        "tensor_budget": {
            "endpoint_bytes_maximum": historical["tensor_budget"][
                "endpoint_bytes_maximum"
            ],
            "direct_endpoint_serialized_bytes_maximum": historical["tensor_budget"][
                "control_endpoint_serialized_bytes_maximum"
            ],
            "disk_reserve_bytes": 30 << 30,
        },
        "output_root": str(output_root),
        "timeout_seconds": 1200,
        "inner_timeout_seconds": 1080,
        "flags": dict(FLAGS),
    }
    return protocol


def build_payload(
    *,
    capture_gate: Mapping[str, Any],
    code_files: Mapping[str, bytes],
    code_roles: Mapping[str, str],
    code_review: Mapping[str, Any],
    remote_code: Path = REMOTE_CODE,
    output_root: Path = REMOTE_ROOT / "attempt-v1",
) -> dict[str, Any]:
    """Return config, manifest, and flat payload bytes without writing anything."""

    files = fixed_files()
    protocol = build_config(
        files,
        capture_gate=capture_gate,
        code_files=code_files,
        code_roles=code_roles,
        code_review=code_review,
        remote_code=remote_code,
        output_root=output_root,
    )
    payload = dict(files)
    payload.update(code_files)
    payload["training-code-review-v1.json"] = encoded(code_review)
    payload["protocol-gh200-v1.json"] = encoded(protocol)
    if any(Path(name).name != name for name in payload):
        raise TrainingBundleError("payload must remain flat")
    manifest = {
        "schema": "qwen-granite-direct-map-quality-training-payload/v1",
        "remote_directory": str(remote_code),
        "contains_tensors": False,
        "historical_tensor_files_hashed": 0,
        "historical_tensor_files_copied": 0,
        "files": {
            name: binding(raw, remote_code / name)
            for name, raw in sorted(payload.items())
        },
        **FLAGS,
    }
    return {"config": protocol, "files": payload, "manifest": manifest}
