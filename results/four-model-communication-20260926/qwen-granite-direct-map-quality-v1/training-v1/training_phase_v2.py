"""Run the single authorized direct-map continuation from common step 2,496."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import time
from types import ModuleType
from typing import Any, Mapping, Sequence
import weakref


CONFIG_SCHEMA = "qwen-granite-direct-map-quality-training-config/v1"
RESULT_SCHEMA = "qwen-granite-direct-map-quality-training-result/v1"
CPU_SCHEMA = "qwen-granite-direct-map-quality-training-cpu-validation/v1"
ARM = "direct_primary_monotone"
OBJECTIVE_ARM = "pure_kl_control"
ENDPOINT_LABEL = "direct_map_endpoint_03456"
ENDPOINT_METADATA = "adapter-endpoint-direct_primary_monotone-03456.json"
ENDPOINT_TENSOR = "adapter-endpoint-direct_primary_monotone-03456.pt"
UPDATES = 960
PRIOR_UPDATES = 2496
CUMULATIVE_UPDATES = 3456
SEED = 2026100222
MAP_SHA256 = "2ff7d727acc096f666afd5fcad4b956732b4eced9d6d04860ab9cc95894369b9"
SCHEDULE_SHA256 = "c9c899cd0872f565dcf19badf05bf237f10f325ad7550ddb5584741501c77a32"
N_PHASE_SHA256 = "c041ee5b699e117536edbf6c7277b6ba9fd307a47aa601f7a214f57fd7d05172"
INITIALIZER_SHA256 = "895a78ff7edee430a6bb16da7736049efec536e5c9d17a6fb5b657532a1295a6"
CORE_SHA256 = "b4e47db31395e146b48d06b4642408a08a035d2cdcd32f5e2e7f3204e79ff223"
RAW_TENSOR_BYTES = 278_282_560
DIMENSIONS = {
    "source_layers": 36,
    "source_width": 2048,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
HELPERS = {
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
    "training_phase",
    "direct_map_initialization",
    "train_one_arm",
}
HELPER_IMPORT_ORDER = (
    "resource_guard",
    "roster_runtime",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "mesh_adapter",
    "transfer_runtime",
    "selected_layer_training",
    "objective_switch",
    "train_core",
    "fit_probe",
    "direct_map_initialization",
    "train_one_arm",
)
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "proposal",
    "proposal_review",
    "prospective_inputs",
    "preflight_equivalence",
    "models",
    "dimensions",
    "manifest",
    "accepted_target_model_manifest",
    "data",
    "source_manifest",
    "training_source_manifest",
    "historical_source_policy",
    "starting_checkpoint",
    "starting_checkpoint_stat",
    "starting_checkpoint_metadata",
    "starting_adapter_manifest",
    "seeded_control_checkpoint",
    "historical_control",
    "helpers",
    "code",
    "training",
    "runtime_controls",
    "historical_runtime_controls",
    "serialization_sources",
    "cuda",
    "lock",
    "tensor_budget",
    "output_root",
    "timeout_seconds",
    "inner_timeout_seconds",
    "flags",
}
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


class TrainingPhaseError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)


def read_regular(path: Path) -> tuple[bytes, tuple[int, int, int, int]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise TrainingPhaseError("regular bound file required")
        raw = b""
        while True:
            block = os.read(descriptor, 8 << 20)
            if not block:
                break
            raw += block
        after = os.fstat(descriptor)
        current = path.lstat()
        if (
            _identity(before) != _identity(after)
            or _identity(after) != _identity(current)
            or len(raw) != after.st_size
        ):
            raise TrainingPhaseError("bound file changed during read")
        return raw, _identity(after)
    finally:
        os.close(descriptor)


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


class Snapshots:
    def __init__(self) -> None:
        self.rows: dict[Path, tuple[bytes, tuple[int, int, int, int]]] = {}

    def get(self, binding: Mapping[str, Any], label: str) -> bytes:
        if not _valid_binding(binding):
            raise TrainingPhaseError(label + " binding changed")
        path = Path(str(binding["path"]))
        if path not in self.rows:
            raw, identity = read_regular(path)
            if (
                len(raw) != binding["bytes"]
                or hashlib.sha256(raw).hexdigest() != binding["sha256"]
            ):
                raise TrainingPhaseError(label + " bytes changed")
            self.rows[path] = (raw, identity)
        return self.rows[path][0]

    def final(self) -> None:
        for path, (_, identity) in self.rows.items():
            if _identity(path.lstat()) != identity:
                raise TrainingPhaseError("bound input changed before completion")


def _json(raw: bytes, label: str) -> dict[str, Any]:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise TrainingPhaseError(label + " must be an object")
    return value


def _module(name: str, raw: bytes, path: Path) -> ModuleType:
    module = ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def _load_helper_modules(
    config: Mapping[str, Any], snapshots: Snapshots, accepted_phase: ModuleType
) -> dict[str, ModuleType]:
    if set(HELPER_IMPORT_ORDER) != HELPERS - {"training_phase"}:
        raise TrainingPhaseError("reviewed helper import order changed")
    modules: dict[str, ModuleType] = {"training_phase": accepted_phase}
    for name in HELPER_IMPORT_ORDER:
        binding = config["helpers"][name]
        modules[name] = _module(
            name,
            snapshots.get(binding, "helper." + name),
            Path(str(binding["path"])),
        )
        if Path(str(modules[name].__file__)) != Path(str(binding["path"])):
            raise TrainingPhaseError("reviewed helper resolved outside binding")
    return modules


def _same(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return left.get("bytes") == right.get("bytes") and left.get("sha256") == right.get(
        "sha256"
    )


def _stat_only(binding: Mapping[str, Any], accepted: Mapping[str, Any]) -> None:
    if not _valid_binding(binding) or not isinstance(accepted, Mapping):
        raise TrainingPhaseError("historical tensor binding changed")
    path = Path(str(binding["path"]))
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        after = os.fstat(descriptor)
        current = path.lstat()
        observed = {
            "path": str(path),
            "bytes": after.st_size,
            "device": after.st_dev,
            "inode": after.st_ino,
            "mtime_ns": after.st_mtime_ns,
        }
        if (
            not stat.S_ISREG(after.st_mode)
            or _identity(before) != _identity(after)
            or _identity(after) != _identity(current)
            or observed != dict(accepted)
            or binding["bytes"] != after.st_size
        ):
            raise TrainingPhaseError("historical tensor stat identity changed")
    finally:
        os.close(descriptor)


def _expected_training() -> dict[str, Any]:
    return {
        "arm": ARM,
        "objective": "pure_kl",
        "mapping": [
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
        ],
        "mapping_sha256": MAP_SHA256,
        "cases": UPDATES,
        "epochs": 1,
        "updates": UPDATES,
        "prior_updates": PRIOR_UPDATES,
        "added_updates": UPDATES,
        "cumulative_updates": CUMULATIVE_UPDATES,
        "optimizer_steps": UPDATES,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        "save_only_final_endpoint": True,
        "endpoint_label": ENDPOINT_LABEL,
        "scored_tokens": 64,
        "schedule_sha256": SCHEDULE_SHA256,
        "optimizer": {
            "name": "AdamW",
            "lr": 1e-5,
            "betas": [0.9, 0.999],
            "eps": 1e-6,
            "weight_decay": 0.01,
            "clip_norm": 1.0,
            "foreach": False,
        },
    }


def _fixed_config(config: Mapping[str, Any]) -> None:
    if (
        set(config) != TOP_KEYS
        or config.get("schema") != CONFIG_SCHEMA
        or config.get("worker_id") != "gh200"
        or config.get("seed") != SEED
        or config.get("dimensions") != DIMENSIONS
        or config.get("training") != _expected_training()
        or config.get("flags") != FLAGS
        or config.get("timeout_seconds") != 1200
        or config.get("inner_timeout_seconds") != 1080
        or set(config.get("helpers", {})) != HELPERS
        or set(config.get("code", {})) != {"driver", "launcher"}
        or config.get("historical_source_policy")
        != {
            "same_file_descriptor_stat_only": True,
            "tensor_hashes": 0,
            "copies": 0,
            "transported_tensors": 0,
        }
        or config.get("runtime_controls")
        != {
            "deterministic_algorithms": True,
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "cublas_workspace_config": ":4096:8",
            "rng_reset_before_runtime_and_adapter": True,
        }
    ):
        raise TrainingPhaseError("fixed one-arm training config changed")
    budget = config.get("tensor_budget")
    if (
        not isinstance(budget, Mapping)
        or set(budget)
        != {
            "endpoint_bytes_maximum",
            "direct_endpoint_serialized_bytes_maximum",
            "disk_reserve_bytes",
        }
        or budget["endpoint_bytes_maximum"] != 1 << 30
        or budget["direct_endpoint_serialized_bytes_maximum"] != 311_836_992
        or budget["disk_reserve_bytes"] != 30 << 30
    ):
        raise TrainingPhaseError("endpoint storage budget changed")


def validate_config(
    config: Mapping[str, Any], config_path: Path, claimed: str
) -> dict[str, Any]:
    raw, config_identity = read_regular(config_path)
    if hashlib.sha256(raw).hexdigest() != claimed or json.loads(raw) != config:
        raise TrainingPhaseError("config bytes or SHA changed")
    _fixed_config(config)
    snapshots = Snapshots()
    for section in ("helpers", "code"):
        for name, row in config[section].items():
            snapshots.get(row, section + "." + name)
    metadata_names = (
        "proposal_review",
        "prospective_inputs",
        "preflight_equivalence",
        "manifest",
        "accepted_target_model_manifest",
        "data",
        "source_manifest",
        "training_source_manifest",
        "starting_checkpoint_metadata",
        "starting_adapter_manifest",
        "historical_runtime_controls",
    )
    metadata = {
        name: _json(snapshots.get(config[name], name), name) for name in metadata_names
    }
    proposal_raw = snapshots.get(config["proposal"], "proposal")
    history = config.get("historical_control")
    if not isinstance(history, Mapping) or set(history) != {
        "use",
        "retraining_allowed",
        "checkpoint",
        "stat",
        "metadata",
        "endpoint_freeze",
        "accepted_config",
        "accepted_result",
        "accepted_closure",
        "accepted_training",
    }:
        raise TrainingPhaseError("historical control contract changed")
    history_json = {
        name: _json(snapshots.get(history[name], "historical." + name), name)
        for name in (
            "metadata",
            "endpoint_freeze",
            "accepted_config",
            "accepted_result",
            "accepted_closure",
            "accepted_training",
        )
    }
    prospective = metadata["prospective_inputs"]
    preflight = metadata["preflight_equivalence"]
    proposal_review = metadata["proposal_review"]
    artifacts = prospective.get("artifacts", {})
    if (
        prospective.get("schema")
        != "qwen-granite-direct-map-quality-prospective-inputs/v1"
        or prospective.get("new_training_arms") != [ARM]
        or prospective.get("historical_control_retraining_allowed") is not False
        or prospective.get("schedule_sha256") != SCHEDULE_SHA256
        or prospective.get("common_start") != config["starting_checkpoint"]
        or prospective.get("common_start_stat") != config["starting_checkpoint_stat"]
        or prospective.get("historical_control") != history["checkpoint"]
        or prospective.get("historical_control_stat") != history["stat"]
        or prospective.get("models") != config["models"]
        or prospective.get("dimensions") != config["dimensions"]
        or not isinstance(artifacts, Mapping)
        or not _same(config["proposal"], artifacts.get("proposal", {}))
        or not _same(config["proposal_review"], artifacts.get("proposal_review", {}))
        or hashlib.sha256(proposal_raw).hexdigest()
        != artifacts.get("proposal", {}).get("sha256")
        or proposal_review.get("schema_version") != 1
        or proposal_review.get("verdict") != "APPROVE_PROSPECTIVE_CPU_PREFLIGHT"
        or not _same(proposal_review.get("proposal", {}), artifacts.get("proposal", {}))
        or proposal_review.get("gpu_authorized_by_this_receipt") is not False
        or any(proposal_review.get(key) is not False for key in FLAGS)
        or preflight.get("verdict") != "PASS_METADATA_CODE_EQUIVALENCE"
        or preflight.get("control_retraining_required") is not False
        or preflight.get("historical_tensor_files_opened") != 0
        or preflight.get("historical_tensor_hashes") != 0
        or any(prospective.get(key) is not False for key in FLAGS)
        or any(preflight.get(key) is not False for key in FLAGS)
        or history.get("use") != "future_evaluation_comparator_only"
        or history.get("retraining_allowed") is not False
    ):
        raise TrainingPhaseError("prospective equivalence contract changed")
    accepted = history_json["accepted_config"]
    if (
        config["data"] != accepted.get("data")
        or config["source_manifest"] != accepted.get("source_manifest")
        or config["training_source_manifest"]
        != accepted.get("training_source_manifest")
        or config["manifest"] != accepted.get("manifest")
        or config["accepted_target_model_manifest"]
        != accepted.get("accepted_target_model_manifest")
        or config["seeded_control_checkpoint"]
        != accepted.get("seeded_control_checkpoint")
        or config["models"] != accepted.get("models")
        or config["cuda"] != accepted.get("cuda")
        or config["lock"] != accepted.get("lock")
        or config["serialization_sources"] != accepted.get("serialization_sources")
        or not _same(
            config["starting_checkpoint_metadata"],
            accepted.get("starting_checkpoint_metadata", {}),
        )
        or metadata["historical_runtime_controls"].get("seed") != SEED
        or metadata["historical_runtime_controls"].get("deterministic_algorithms")
        is not True
        or metadata["historical_runtime_controls"].get("matmul_allow_tf32") is not False
        or metadata["historical_runtime_controls"].get("cudnn_allow_tf32") is not False
        or metadata["historical_runtime_controls"].get("cublas_workspace_config")
        != ":4096:8"
    ):
        raise TrainingPhaseError("accepted training lineage changed")
    accepted_result = history_json["accepted_result"]
    accepted_closure = history_json["accepted_closure"]
    accepted_training = history_json["accepted_training"]
    control_metadata = history_json["metadata"]
    control_frozen = history_json["endpoint_freeze"]
    control_arm = accepted_result.get("arms", {}).get("pure_kl_control", {})
    if (
        accepted_result.get("schema")
        != "qwen-granite-cache-supervision-paired-training-result/v1"
        or not _same(control_arm.get("endpoint", {}), history["metadata"])
        or not _same(control_arm.get("endpoint_frozen", {}), history["endpoint_freeze"])
        or accepted_closure.get("schema")
        != "qwen-granite-cache-supervision-paired-training-physical-closure/v1"
        or accepted_closure.get("verdict")
        != "PASS_CACHE_SUPERVISION_PAIRED_TRAINING_PHYSICAL_CLOSURE"
        or accepted_closure.get("contains_tensors") is not False
        or accepted_closure.get("endpoints", {}).get("pure_kl_control")
        != history["checkpoint"]
        or accepted_training.get("schema")
        != "qwen-granite-cache-supervision-paired-training-independent-acceptance/v1"
        or accepted_training.get("verdict")
        != "ACCEPT_VALID_CACHE_SUPERVISION_PAIRED_TRAINING_PHASE"
        or accepted_training.get("approved") is not True
        or not _same(accepted_training.get("result", {}), history["accepted_result"])
        or not _same(
            accepted_training.get("physical_closure", {}),
            history["accepted_closure"],
        )
        or control_metadata.get("checkpoint") != history["checkpoint"]
        or control_metadata.get("mapping") != "normalized_depth"
        or control_metadata.get("objective") != "pure_kl_control"
        or control_metadata.get("optimizer_steps") != UPDATES
        or control_frozen.get("evaluation_observed") is not False
        or not _same(control_frozen.get("endpoint", {}), history["metadata"])
    ):
        raise TrainingPhaseError("accepted historical control changed")
    staged_phase = config["helpers"]["training_phase"]
    accepted_driver = accepted.get("code", {}).get("driver")
    if (
        not isinstance(accepted_driver, Mapping)
        or not _same(staged_phase, accepted_driver)
        or staged_phase.get("sha256") != N_PHASE_SHA256
        or config["helpers"]["direct_map_initialization"].get("sha256")
        != INITIALIZER_SHA256
        or config["helpers"]["train_one_arm"].get("sha256") != CORE_SHA256
    ):
        raise TrainingPhaseError("reviewed helper lineage changed")
    original_phase_raw = snapshots.get(accepted_driver, "accepted training driver")
    phase = _module(
        "accepted_cache_supervision_training_phase",
        original_phase_raw,
        Path(str(accepted_driver["path"])),
    )
    accepted_config_path = Path(str(history["accepted_config"]["path"]))
    accepted_inputs = phase.validate_config(
        accepted, accepted_config_path, str(history["accepted_config"]["sha256"])
    )
    _stat_only(config["starting_checkpoint"], config["starting_checkpoint_stat"])
    _stat_only(history["checkpoint"], history["stat"])
    modules = _load_helper_modules(config, snapshots, phase)
    accepted_inputs.update(
        frozen_manifest=metadata["manifest"],
        accepted_target_model_manifest=metadata["accepted_target_model_manifest"],
        historical_control=history["checkpoint"],
    )
    return {
        "inputs": accepted_inputs,
        "modules": modules,
        "snapshots": snapshots,
        "history": history_json,
        "metadata": metadata,
        "config_path": config_path,
        "config_identity": config_identity,
    }


def _write_json(phase: Any, path: Path, value: Mapping[str, Any]) -> dict[str, Any]:
    return phase.write(path, dict(value))


def _endpoint_writer(
    *,
    phase: Any,
    roster: Any,
    torch: Any,
    config: Mapping[str, Any],
    adapter_holder: Mapping[str, Any],
):
    def save(payload: Mapping[str, Any], arm_dir: Path) -> Mapping[str, Any]:
        state = payload.get("state_dict")
        if not isinstance(state, Mapping) or len(state) != 14:
            raise TrainingPhaseError("endpoint state inventory changed")
        tensor_bytes = sum(
            int(value.numel() * value.element_size()) for value in state.values()
        )
        maximum = config["tensor_budget"]["direct_endpoint_serialized_bytes_maximum"]
        if tensor_bytes != RAW_TENSOR_BYTES:
            raise TrainingPhaseError("endpoint raw tensor bytes changed")
        if (
            shutil.disk_usage(arm_dir).free
            < maximum + config["tensor_budget"]["disk_reserve_bytes"]
        ):
            raise TrainingPhaseError("endpoint would consume fixed disk reserve")
        checkpoint = arm_dir / ENDPOINT_TENSOR
        phase._write_checkpoint(
            checkpoint,
            dict(payload),
            torch,
            storage_count=len(state),
            tensor_bytes=tensor_bytes,
            maximum=maximum,
        )
        adapter = adapter_holder["adapter"]()
        if adapter is None:
            raise TrainingPhaseError("endpoint adapter lifetime changed")
        adapter_manifest = roster.parameter_manifest(torch, adapter)
        metadata = {key: value for key, value in payload.items() if key != "state_dict"}
        metadata.update(
            checkpoint=phase.binding(checkpoint),
            raw_tensor_bytes=tensor_bytes,
            serialized_bytes_maximum=maximum,
            adapter_manifest=adapter_manifest,
        )
        metadata_binding = _write_json(phase, arm_dir / ENDPOINT_METADATA, metadata)
        return {
            "checkpoint": metadata["checkpoint"],
            "metadata": metadata_binding,
            "adapter_manifest": adapter_manifest,
        }

    return save


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    config = _json(read_regular(config_path)[0], "config")
    validated = validate_config(config, config_path, claimed)
    phase = validated["modules"]["training_phase"]
    core = validated["modules"]["train_one_arm"]
    if output != Path(str(config["output_root"])) / "run-v1":
        raise TrainingPhaseError("training output path changed")
    phase.prepare_output(output)
    _write_json(
        phase,
        output / "RUN.json",
        {
            "schema": "qwen-granite-direct-map-quality-training-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "gh200",
            "arm": ARM,
        },
    )
    admission_config = dict(config)
    admission_config["tensor_budget"] = {
        **config["tensor_budget"],
        "minimum_free_bytes": config["tensor_budget"][
            "direct_endpoint_serialized_bytes_maximum"
        ]
        + config["tensor_budget"]["disk_reserve_bytes"],
    }
    admission = phase.resources(admission_config, admission=True)
    _write_json(
        phase,
        output / "admission.json",
        {
            "schema": "qwen-granite-direct-map-quality-training-admission/v1",
            **admission,
        },
    )
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise TrainingPhaseError("CUDA environment controls changed")
    import torch
    import transformers

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(0)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        config["cuda"]["allocator_limit_bytes"] / total, 0
    )
    _write_json(
        phase,
        output / "runtime-controls.json",
        {
            "schema": "qwen-granite-direct-map-quality-training-runtime-controls/v1",
            "seed": SEED,
            "arm": ARM,
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "deterministic_algorithms": True,
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "allocator_limit_bytes": config["cuda"]["allocator_limit_bytes"],
            **FLAGS,
        },
    )
    arm_dir = output / ARM
    resources_path = output / "resources.jsonl"
    updates_path = arm_dir / "updates.jsonl"
    adapter_holder: dict[str, weakref.ReferenceType[Any]] = {}
    endpoint_writer = _endpoint_writer(
        phase=phase,
        roster=validated["modules"]["roster_runtime"],
        torch=torch,
        config=config,
        adapter_holder=adapter_holder,
    )
    original_plain = phase._plain_cpu_state

    def capture_adapter(adapter: Any, *args: Any, **kwargs: Any) -> Any:
        adapter_holder["adapter"] = weakref.ref(adapter)
        return original_plain(adapter, *args, **kwargs)

    phase._plain_cpu_state = capture_adapter
    try:
        core_result = core.train_one_arm(
            config=config,
            validated=validated["inputs"],
            modules=validated["modules"],
            torch=torch,
            transformers=transformers,
            output=output,
            endpoint_writer=endpoint_writer,
            update_sink=lambda row: phase.append(updates_path, row),
            resource_sink=lambda row: phase.append(resources_path, row),
        )
    finally:
        phase._plain_cpu_state = original_plain
        adapter_holder.clear()
    endpoint = core_result["endpoint"]
    starting_manifest = validated["inputs"]["starting_manifest"]
    change = phase.endpoint_change_proof(
        starting_manifest, endpoint["adapter_manifest"], phase.CONTROL
    )
    change.update(
        schema="qwen-granite-direct-map-quality-endpoint-change-proof/v1",
        arm=ARM,
        mapping=ARM,
        mapping_sha256=MAP_SHA256,
        selected_buffer_changed=True,
    )
    change_binding = _write_json(phase, arm_dir / "endpoint-change-proof.json", change)
    first_optimizer = _write_json(
        phase,
        arm_dir / "optimizer-state-after-first-update.json",
        core_result["optimizer_state_after_first_update"],
    )
    final_optimizer = _write_json(
        phase,
        arm_dir / "optimizer-state-final.json",
        core_result["optimizer_state_final"],
    )
    _write_json(
        phase,
        arm_dir / "model-before.json",
        validated["inputs"]["accepted_target_model_manifest"],
    )
    _write_json(
        phase,
        arm_dir / "model-after.json",
        validated["inputs"]["accepted_target_model_manifest"],
    )
    historical = _write_json(
        phase,
        arm_dir / "historical-checkpoint-identities.json",
        {
            "schema": "qwen-granite-direct-map-quality-historical-identities/v1",
            "arm": ARM,
            "starting": validated["inputs"]["starting_accepted_stat"],
            "seeded": validated["inputs"]["seeded_accepted_stat"],
            "historical_control": config["historical_control"]["stat"],
            "historical_tensor_files_hashed": 0,
            **FLAGS,
        },
    )
    summary = _write_json(
        phase,
        arm_dir / "summary.json",
        {
            "schema": "qwen-granite-direct-map-quality-training-arm-summary/v1",
            "arm": ARM,
            "updates": UPDATES,
            "objective": "pure_kl",
            "mapping": ARM,
            "mapping_sha256": MAP_SHA256,
            "schedule_sha256": SCHEDULE_SHA256,
            "prior_updates": PRIOR_UPDATES,
            "cumulative_updates": CUMULATIVE_UPDATES,
            "fresh_optimizer": True,
            "optimizer_state_resumed": False,
            "training_seconds": core_result["training_seconds"],
            **FLAGS,
        },
    )
    frozen = _write_json(
        phase,
        arm_dir / "ENDPOINT-FROZEN.json",
        {
            "schema": "qwen-granite-direct-map-quality-training-endpoint-frozen/v1",
            "arm": ARM,
            "endpoint": endpoint["metadata"],
            "summary": summary,
            "endpoint_change_proof": change_binding,
            "final_optimizer_state": final_optimizer,
            "updates": UPDATES,
            "cumulative_updates": CUMULATIVE_UPDATES,
            "evaluation_observed": False,
            **FLAGS,
        },
    )
    phase.append(resources_path, phase.resource_row(config, torch, "completed"))
    inventory = _write_json(
        phase,
        output / "tensor-inventory.json",
        {
            "schema": "qwen-granite-direct-map-quality-training-tensor-inventory/v1",
            "records": [endpoint["metadata"]],
            "new_tensor_files": 1,
            "historical_tensor_files_hashed": 0,
            **FLAGS,
        },
    )
    validated["snapshots"].final()
    if _identity(config_path.lstat()) != validated["config_identity"]:
        raise TrainingPhaseError("config changed before completion")
    result = {
        "schema": RESULT_SCHEMA,
        "config_sha256": claimed,
        "arm": ARM,
        "historical_control": config["historical_control"],
        "endpoint": endpoint["metadata"],
        "endpoint_frozen": frozen,
        "endpoint_change_proof": change_binding,
        "optimizer_state_after_first_update": first_optimizer,
        "optimizer_state_final": final_optimizer,
        "historical_checkpoint_identities": historical,
        "summary": summary,
        "updates": UPDATES,
        "optimizer_steps": UPDATES,
        "prior_updates": PRIOR_UPDATES,
        "cumulative_updates": CUMULATIVE_UPDATES,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        "strict_zero_cleanups": 1,
        "new_endpoint_files_hashed": 1,
        "historical_tensor_files_hashed": 0,
        "training_performed": True,
        "dev_source_values_loaded": False,
        "dev_evaluation_performed": False,
        "tensor_inventory": inventory,
        "resources": phase.binding(resources_path),
        **FLAGS,
    }
    result_binding = _write_json(phase, output / "result.json", result)
    _write_json(
        phase,
        output / "WORK-COMPLETE.json",
        {
            "schema": "qwen-granite-direct-map-quality-training-work-complete/v1",
            "pid": os.getpid(),
            "completed_unix": time.time(),
            "config_sha256": claimed,
            "result": result_binding,
            **FLAGS,
        },
    )
    return result


def cpu_validate(config_path: Path, claimed: str) -> dict[str, Any]:
    config = _json(read_regular(config_path)[0], "config")
    validated = validate_config(config, config_path, claimed)
    import torch

    if torch.cuda.is_initialized():
        raise TrainingPhaseError("CPU validation initialized CUDA")
    validated["snapshots"].final()
    if _identity(config_path.lstat()) != validated["config_identity"]:
        raise TrainingPhaseError("config changed before CPU receipt")
    return {
        "schema": CPU_SCHEMA,
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "torch_imported": True,
        "cuda_initialized": False,
        "training_cases_verified": UPDATES,
        "new_arms": 1,
        "historical_controls_bound": 1,
        "tensors_loaded": 0,
        "imported_helpers": sorted(HELPERS),
        **FLAGS,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.validate_only:
        print(
            json.dumps(
                cpu_validate(arguments.config, arguments.config_sha256), sort_keys=True
            )
        )
        return
    if arguments.output is None:
        raise TrainingPhaseError("training output is required")
    execute(arguments.config, arguments.config_sha256, arguments.output)


if __name__ == "__main__":
    main()
