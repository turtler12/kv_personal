#!/usr/bin/env python3
"""CPU-only actual-metadata preflight for P direct-map training.

This never builds or publishes a bundle. It materializes the reviewed payload
in a private directory, remaps the accepted N metadata tree to its immutable
local upload copy, and executes the real P and N ``validate_config`` paths.
Only exact historical ``.pt`` stat probes and the four reviewed remote-only
PyTorch serialization-source paths are substituted.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
from types import ModuleType
from typing import Any, Mapping


REPO = Path("/Users/medha/Desktop/yc/kv_cache")
P_TRAINING = (
    REPO
    / "results/four-model-communication-20260926/qwen-granite-direct-map-quality-v1/training-v1"
)
N_TRAINING = (
    REPO
    / "results/four-model-communication-20260926/qwen-granite-cache-supervision-v1/training-v1"
)
CAPTURE_GATE = P_TRAINING / "capture-gate-v1.json"
CODE_REVIEW = P_TRAINING / "training-code-review-v1.json"
BUILDER = P_TRAINING / "build_training_bundle.py"
BUILDER_TEST = P_TRAINING / "test_build_training_bundle.py"
BUILDER_REVIEW = P_TRAINING / "builder-code-review-v1.json"
FLAGS = (
    "quality_certified",
    "qualification_allowed",
    "route_qualified",
    "promotion_allowed",
    "winner_selected",
)
INHERITED_BINDING_KEYS = (
    "manifest",
    "accepted_target_model_manifest",
    "data",
    "source_manifest",
    "training_source_manifest",
    "starting_adapter_manifest",
)


def _identity(row: os.stat_result) -> tuple[int, int, int, int]:
    return (row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns)


def snapshot_regular(path: Path) -> tuple[bytes, tuple[int, int, int, int]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise RuntimeError(f"regular file required: {path}")
        blocks: list[bytes] = []
        while True:
            block = os.read(descriptor, 8 << 20)
            if not block:
                break
            blocks.append(block)
        raw = b"".join(blocks)
        after = os.fstat(descriptor)
        current = path.lstat()

        if (
            _identity(before) != _identity(after)
            or _identity(after) != _identity(current)
            or len(raw) != after.st_size
        ):
            raise RuntimeError(f"file changed during same-FD read: {path}")
        return raw, _identity(after)
    finally:
        os.close(descriptor)


def read_regular(path: Path) -> bytes:
    return snapshot_regular(path)[0]


def load_module_bytes(name: str, raw: bytes, path: Path) -> Any:
    module = ModuleType(name)
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def load_reviewed_builder(
    builder_path: Path = BUILDER,
    test_path: Path = BUILDER_TEST,
    review_path: Path = BUILDER_REVIEW,
) -> Any:
    builder_raw, builder_identity = snapshot_regular(builder_path)
    test_raw, test_identity = snapshot_regular(test_path)
    review_raw, review_identity = snapshot_regular(review_path)
    review = json.loads(review_raw)
    if (
        not isinstance(review, dict)
        or set(review)
        != {"schema", "verdict", "approved", "reviewed_by", "files", *FLAGS}
        or review.get("schema")
        != "qwen-granite-direct-map-quality-training-component-code-review/v1"
        or review.get("verdict") != "APPROVE_IN_MEMORY_ONE_ARM_TRAINING_BUILDER"
        or review.get("approved") is not True
        or not isinstance(review.get("reviewed_by"), str)
        or not review["reviewed_by"]
        or review.get("files")
        != {
            builder_path.name: binding(builder_raw, builder_path),
            test_path.name: binding(test_raw, test_path),
        }
        or any(review.get(key) is not False for key in FLAGS)
    ):
        raise RuntimeError("exact reviewed builder is absent")
    for path, identity in (
        (builder_path, builder_identity),
        (test_path, test_identity),
        (review_path, review_identity),
    ):
        if _identity(path.lstat()) != identity:
            raise RuntimeError("reviewed builder input changed before compilation")
    return load_module_bytes(
        "p_training_actual_preflight_builder", builder_raw, builder_path
    )


def load_object(path: Path) -> dict[str, Any]:
    value = json.loads(read_regular(path))
    if not isinstance(value, dict):
        raise RuntimeError(f"metadata object required: {path}")
    return value


def encoded(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def remap_bindings(value: Any, staged: Path, members: set[str]) -> None:
    if isinstance(value, dict):
        if set(value) == {"path", "bytes", "sha256"}:
            name = Path(str(value["path"])).name
            candidate = staged / name
            if name in members:
                raw = read_regular(candidate)
                if (
                    len(raw) != value["bytes"]
                    or hashlib.sha256(raw).hexdigest() != value["sha256"]
                ):
                    raise RuntimeError(f"immutable accepted member changed: {name}")
                value["path"] = str(candidate)
        for nested in value.values():
            remap_bindings(nested, staged, members)
    elif isinstance(value, list):
        for nested in value:
            remap_bindings(nested, staged, members)


def require_review(
    builder: Any, fixed: Mapping[str, bytes]
) -> tuple[dict[str, bytes], dict[str, str], dict[str, Any]]:
    if not CODE_REVIEW.is_file():
        raise RuntimeError(
            "reviewed producer receipt is not published yet: " + str(CODE_REVIEW)
        )
    review = load_object(CODE_REVIEW)
    code = {
        name: read_regular(P_TRAINING / name)
        for name in (
            "training_phase.py",
            "bounded_launcher.py",
            "collect_training.py",
            "dispatch_training.py",
        )
    }
    roles = {"driver": "training_phase.py", "launcher": "bounded_launcher.py"}
    if (
        set(review) != {"schema", "verdict", "approved", "reviewed_by", "files", *FLAGS}
        or review.get("schema")
        != "qwen-granite-direct-map-quality-training-code-review/v1"
        or review.get("verdict") != "APPROVE_FIXED_ONE_ARM_DIRECT_MAP_TRAINING_CODE"
        or review.get("approved") is not True
        or not isinstance(review.get("reviewed_by"), str)
        or not review["reviewed_by"]
        or set(review.get("files", {})) != set(code) | set(builder.REQUIRED_LOCAL_CODE)
        or any(review.get(key) is not False for key in FLAGS)
    ):
        raise RuntimeError("exact final training code review is absent")
    builder._validate_reviewed_code(code, roles, review, fixed)
    return code, roles, review


def require_capture_gate(builder: Any) -> dict[str, Any]:
    gate = load_object(CAPTURE_GATE)
    builder._validate_capture_gate(gate)
    if set(gate) != {
        "schema",
        "verdict",
        "approved",
        "actual_capture",
        "acceptance",
        "result",
        "physical_closure",
        *FLAGS,
    }:
        raise RuntimeError("capture gate keyset changed")
    rows: dict[str, dict[str, Any]] = {}
    for key in ("acceptance", "result", "physical_closure"):
        record = gate[key]
        path = Path(str(record["path"]))
        raw = read_regular(path)
        if (
            len(raw) != record["bytes"]
            or hashlib.sha256(raw).hexdigest() != record["sha256"]
        ):
            raise RuntimeError("capture gate binding changed: " + key)
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise RuntimeError("capture gate object required: " + key)
        rows[key] = value
    acceptance, result, physical = (
        rows["acceptance"],
        rows["result"],
        rows["physical_closure"],
    )
    if (
        acceptance.get("schema")
        != "qwen-granite-direct-map-quality-source-capture-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_VALID_DIRECT_MAP_QUALITY_SOURCE_CAPTURE"
        or acceptance.get("approved") is not True
        or not isinstance(acceptance.get("reviewed_by"), str)
        or not acceptance["reviewed_by"]
        or result.get("schema")
        != "qwen-granite-direct-map-quality-source-capture-result/v1"
        or result.get("source_only") is not True
        or result.get("training_cases") != 0
        or result.get("dev_cases") != 64
        or physical.get("schema")
        != "qwen-granite-direct-map-quality-source-capture-physical-closure/v1"
        or physical.get("verdict")
        != "PASS_DIRECT_MAP_QUALITY_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or physical.get("contains_tensors") is not False
        or physical.get("new_tensor_files_rehashed") != 64
        or physical.get("historical_files_rehashed") != 0
        or acceptance.get("result") != gate["result"]
        or acceptance.get("physical_closure") != gate["physical_closure"]
        or physical.get("result") != gate["result"]
        or result.get("config_sha256") != acceptance.get("config_sha256")
        or any(
            row.get(key) is not False
            for row in (gate, acceptance, physical)
            for key in FLAGS
        )
    ):
        raise RuntimeError("actual capture prerequisite changed")
    return gate


def main() -> None:
    builder = load_reviewed_builder()
    fixed = builder.fixed_files()
    gate = require_capture_gate(builder)
    code, roles, review = require_review(builder, fixed)
    built = builder.build_payload(
        capture_gate=gate, code_files=code, code_roles=roles, code_review=review
    )
    config = deepcopy(built["config"])
    payload = dict(built["files"])
    if len(payload) != 32:
        raise RuntimeError("final reviewed payload must contain exactly 32 files")

    n_upload = N_TRAINING / "upload-v1"
    n_members = {path.name for path in n_upload.iterdir() if path.is_file()}
    if len(n_members) != 49:
        raise RuntimeError("accepted N upload inventory changed")

    with tempfile.TemporaryDirectory(
        prefix="p-direct-map-training-preflight-"
    ) as raw_tmp:
        temporary = Path(raw_tmp)
        p_staged, n_staged = temporary / "p-code-v1", temporary / "n-code-v1"
        p_staged.mkdir()
        n_staged.mkdir()
        for name, raw in payload.items():
            if Path(name).name != name:
                raise RuntimeError("flat P payload required")
            (p_staged / name).write_bytes(raw)
        for name in sorted(n_members):
            (n_staged / name).write_bytes(read_regular(n_upload / name))

        accepted_path = p_staged / "accepted_config.json"
        accepted = load_object(accepted_path)
        remap_bindings(accepted, n_staged, n_members)
        accepted_raw = encoded(accepted)
        accepted_path.write_bytes(accepted_raw)
        config["historical_control"]["accepted_config"] = binding(
            accepted_raw, accepted_path
        )

        p_members = set(payload)
        for section in ("helpers", "code"):
            remap_bindings(config[section], p_staged, p_members)
        for key in (
            "proposal",
            "proposal_review",
            "prospective_inputs",
            "preflight_equivalence",
            "starting_checkpoint_metadata",
            "historical_runtime_controls",
        ):
            remap_bindings(config[key], p_staged, p_members)
        for key in (
            "metadata",
            "endpoint_freeze",
            "accepted_result",
            "accepted_closure",
            "accepted_training",
        ):
            remap_bindings(config["historical_control"][key], p_staged, p_members)
        for key in INHERITED_BINDING_KEYS:
            config[key] = deepcopy(accepted[key])

        protocol = temporary / "protocol-gh200-v1.json"
        protocol_raw = encoded(config)
        protocol.write_bytes(protocol_raw)
        phase = load_module_bytes(
            "p_training_actual_preflight_phase",
            code["training_phase.py"],
            p_staged / "training_phase.py",
        )
        import torch

        if torch.cuda.is_initialized():
            raise RuntimeError("CUDA initialized before CPU-only validation")
        permitted_stats = {
            json.dumps(config["starting_checkpoint"], sort_keys=True): dict(
                config["starting_checkpoint_stat"]
            ),
            json.dumps(
                config["historical_control"]["checkpoint"], sort_keys=True
            ): dict(config["historical_control"]["stat"]),
            json.dumps(accepted["seeded_control_checkpoint"], sort_keys=True): None,
        }
        stat_only_paths: list[str] = []

        def require_permitted_stat(record: Mapping[str, Any]) -> str:
            key = json.dumps(dict(record), sort_keys=True)
            if key not in permitted_stats or not str(record.get("path", "")).endswith(
                ".pt"
            ):
                raise RuntimeError("unreviewed tensor reached stat-only preflight")
            stat_only_paths.append(str(record["path"]))
            return key

        def stat_only(
            record: Mapping[str, Any], accepted_stat: Mapping[str, Any]
        ) -> None:
            key = require_permitted_stat(record)
            if permitted_stats[key] != dict(accepted_stat):
                raise RuntimeError("accepted stat identity changed")

        original_module = phase._module

        def checked_module(name: str, raw: bytes, path: Path) -> ModuleType:
            module = original_module(name, raw, path)
            if name != "accepted_cache_supervision_training_phase":
                return module
            original_check = module.check
            serializer_paths = {
                str(row["path"]) for row in accepted["serialization_sources"].values()
            }

            def check(record: Mapping[str, Any]) -> Path:
                if str(record.get("path")) in serializer_paths:
                    if set(record) != {"path", "bytes", "sha256"}:
                        raise RuntimeError("invalid reviewed serializer binding")
                    return Path(str(record["path"]))
                return original_check(record)

            def accepted_stat(record: Mapping[str, Any]) -> Path:
                require_permitted_stat(record)
                return Path(str(record["path"]))

            def tensor_load_forbidden(*_args: Any, **_kwargs: Any) -> Any:
                raise RuntimeError(
                    "tensor load attempted during metadata-only preflight"
                )

            module.check = check
            module.stat_check = accepted_stat
            module.load_verified_torch = tensor_load_forbidden
            module.load_source = tensor_load_forbidden
            return module

        phase._module = checked_module
        phase._stat_only = stat_only
        original_torch_load = torch.load

        def torch_load_forbidden(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("torch.load attempted during metadata-only preflight")

        claimed = hashlib.sha256(protocol_raw).hexdigest()
        torch.load = torch_load_forbidden
        try:
            validated = phase.validate_config(config, protocol, claimed)
        finally:
            torch.load = original_torch_load
        accepted_inputs = validated["inputs"]
        schedule = accepted_inputs.get("schedule")
        sources = accepted_inputs.get("source_manifest", {}).get("records")
        expected_stats = Counter(
            {
                str(config["starting_checkpoint"]["path"]): 2,
                str(config["historical_control"]["checkpoint"]["path"]): 1,
                str(accepted["seeded_control_checkpoint"]["path"]): 1,
            }
        )
        if (
            not isinstance(schedule, list)
            or len(schedule) != 960
            or [row.get("step") for row in schedule] != list(range(1, 961))
            or not isinstance(sources, list)
            or len(sources) != 960
            or set(validated["modules"]) != phase.HELPERS
            or Counter(stat_only_paths) != expected_stats
            or torch.cuda.is_initialized()
        ):
            raise RuntimeError("actual P/N training metadata validation changed")
        print(
            json.dumps(
                {
                    "schema": "qwen-granite-direct-map-quality-training-actual-metadata-preflight/v1",
                    "verdict": "PASS_ACTUAL_METADATA_ONE_ARM_TRAINING_PREFLIGHT",
                    "config_sha256": claimed,
                    "payload_files": len(payload),
                    "accepted_n_upload_files": len(n_members),
                    "training_records": len(schedule),
                    "source_records": len(sources),
                    "helpers_imported": len(validated["modules"]),
                    "historical_tensor_stat_calls": len(stat_only_paths),
                    "historical_tensor_paths_statted": len(set(stat_only_paths)),
                    "tensor_values_loaded": 0,
                    "tensor_files_hashed": 0,
                    "gpu_started": False,
                    **dict.fromkeys(FLAGS, False),
                },
                sort_keys=True,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
