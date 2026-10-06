"""Fixed paired primary-capacity OLMo-to-Granite training phase."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import shutil
import stat
import subprocess
import sys
import time
import traceback
import zipfile
from typing import Any, Mapping, Sequence
from types import ModuleType


CONFIG_SCHEMA = "olmo-granite-primary-capacity-paired-training-config/v1"
RESULT_SCHEMA = "olmo-granite-primary-capacity-paired-training-result/v1"
CPU_SCHEMA = "olmo-granite-primary-capacity-paired-training-cpu-validation/v1"
UPDATES = 2048
PRIOR_UPDATES = 0
CUMULATIVE_UPDATES = 2048
SCHEDULE_SHA256 = "ce32552aab226eefc733deb8a7cb81f38b7d2f559c9760b54fbe4d7930292b65"
FEASIBILITY_CONFIG_SHA256 = (
    "939b6321099eca1e7d80f3b462934c1bbd44e928eeb545fda5600b8492685b39"
)
TIMEOUT = 9000
INNER_TIMEOUT = 8760
SEED = 2026100222
DIMENSIONS = {
    "source_layers": 32,
    "source_width": 8192,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
CONTROL = "fixed_primary_control"
TREATMENT = "independent_rank64_treatment"
ARMS = (CONTROL, TREATMENT)
BASE_PARAMETERS = 194_908_160
TREATMENT_PARAMETERS = 242_094_080
BASE_STATE_NAMES = (
    "encoder",
    "decoder",
    "bias",
    "residual_down",
    "residual_up",
    "film_scale_weight",
    "film_scale_bias",
    "film_shift_weight",
    "film_shift_bias",
    "selected",
    "x_mean",
    "x_scale",
    "y_mean",
    "y_scale",
)
TREATMENT_STATE_NAMES = (
    *BASE_STATE_NAMES[:9],
    "capacity_encoder",
    "capacity_decoder",
    *BASE_STATE_NAMES[9:],
)
TREATMENT_SERIALIZATION_NAMES = (
    *BASE_STATE_NAMES,
    "capacity_encoder",
    "capacity_decoder",
)


def state_specs(
    dimensions: Mapping[str, int], arm: str
) -> dict[str, tuple[list[int], str]]:
    layers = dimensions["target_layers"]
    width = dimensions["source_width"] * 2
    target = dimensions["target_width"]
    rank = dimensions["rank"]
    residual = dimensions["residual_rank"]
    specs = {
        "encoder": ([layers, width, rank], "torch.float32"),
        "decoder": ([layers, rank, target], "torch.float32"),
        "bias": ([layers, 1, target], "torch.float32"),
        "residual_down": ([layers, rank, residual], "torch.float32"),
        "residual_up": ([layers, residual, target], "torch.float32"),
        "film_scale_weight": ([layers, 8, rank], "torch.float32"),
        "film_scale_bias": ([layers, 1, rank], "torch.float32"),
        "film_shift_weight": ([layers, 8, rank], "torch.float32"),
        "film_shift_bias": ([layers, 1, rank], "torch.float32"),
        "selected": ([layers], "torch.int64"),
        "x_mean": ([layers, 1, width], "torch.float32"),
        "x_scale": ([layers, 1, width], "torch.float32"),
        "y_mean": ([layers, 1, target], "torch.float32"),
        "y_scale": ([layers, 1, target], "torch.float32"),
    }
    if arm == TREATMENT:
        specs["capacity_encoder"] = ([layers, width, 64], "torch.float32")
        specs["capacity_decoder"] = ([layers, 64, target], "torch.float32")
    return specs


SOURCE_IDENTITY = (
    "allenai/OLMo-2-1124-7B-Instruct@470b1fba1ae01581f270116362ee4aa1b97f4c84"
)
TARGET_IDENTITY = (
    "ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"
)
TARGET_ARTIFACT = "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a"
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
HELPERS = {
    "resource_guard",
    "roster_runtime",
    "mesh_adapter",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "transfer_runtime",
    "selected_layer_training",
    "objective_switch",
    "train_core",
    "fit_probe",
    "exact_zero_gate",
    "predecessor_phase",
    "primary_capacity_adapter",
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
    "exact_zero_gate",
    "predecessor_phase",
    "primary_capacity_adapter",
)
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "predecessor_config",
    "feasibility_acceptance",
    "feasibility_result",
    "feasibility_physical_closure",
    "proposal",
    "proposal_review",
    "serialization_bound_amendment",
    "serialization_bound_review",
    "serialization_sources",
    "primary_capacity_adapter",
    "adapter_review",
    "helpers",
    "code",
    "cuda",
    "lock",
    "output_root",
    "timeout_seconds",
    "inner_timeout_seconds",
    "models",
    "dimensions",
    "optimizer",
    "training",
    "tensor_budget",
    "flags",
}

SERIALIZATION_SOURCE_SHA256 = {
    "serialization": "8263ad671446bb287b1d343309dfa7dcd4aa12ec37e89498b2522bf840e905e0",
    "tensor": "e4ee029526fbfe0b91d814722e572d1c8a4d181d4a3643dafaf4f7bf266324b0",
    "serialization_config": "62aaaf398db79fc47f52a1da340035c712a775e87814b7fb0deaa95b5913d0ed",
    "inline_container": "98bc69fea832dc5718ba77e1fd6200adc0e8eabdf0587c538b9ccd6aad356a87",
}


def false_flags(value: Mapping[str, Any]) -> bool:
    return all(value.get(key) is expected for key, expected in FLAGS.items())


class TrainingPhaseError(RuntimeError):
    pass


ProbePhaseError = TrainingPhaseError


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise TrainingPhaseError("file binding fields changed")
    path = Path(str(value["path"]))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != value["bytes"]
        or sha256(path) != value["sha256"]
    ):
        raise TrainingPhaseError(f"bound input changed: {path}")
    return path


def stat_check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise TrainingPhaseError("file binding fields changed")
    path = Path(str(value["path"]))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != value["bytes"]
    ):
        raise TrainingPhaseError(f"bound file identity changed: {path}")
    return path


def stat_identity(path: Path) -> dict[str, Any]:
    observed = path.stat()
    return {
        "path": str(path),
        "bytes": observed.st_size,
        "device": observed.st_dev,
        "inode": observed.st_ino,
        "mtime_ns": observed.st_mtime_ns,
    }


def descriptor_identity(path: Path, value: os.stat_result) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": value.st_size,
        "device": value.st_dev,
        "inode": value.st_ino,
        "mtime_ns": value.st_mtime_ns,
    }


def load_verified_torch(
    path: Path, accepted: Mapping[str, Any], torch: Any, label: str
) -> tuple[Any, dict[str, Any]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        current_before = path.lstat()
        before_identity = descriptor_identity(path, before)
        if (
            not stat.S_ISREG(before.st_mode)
            or before_identity != accepted
            or descriptor_identity(path, current_before) != accepted
        ):
            raise TrainingPhaseError(f"{label} physical identity changed")
        with os.fdopen(os.dup(descriptor), "rb") as stream:
            payload = torch.load(stream, map_location="cpu", weights_only=True)
        after = os.fstat(descriptor)
        current_after = path.lstat()
        if (
            descriptor_identity(path, after) != before_identity
            or descriptor_identity(path, current_after) != before_identity
        ):
            raise TrainingPhaseError(f"{label} identity changed during load")
        return payload, before_identity
    finally:
        os.close(descriptor)


def verify_stat_identity(path: Path, accepted: Mapping[str, Any]) -> dict[str, Any]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        after = os.fstat(descriptor)
        current = path.lstat()
        observed = descriptor_identity(path, before)
        if (
            not stat.S_ISREG(before.st_mode)
            or observed != accepted
            or descriptor_identity(path, after) != observed
            or descriptor_identity(path, current) != observed
        ):
            raise TrainingPhaseError("historical file physical identity changed")
        return observed
    finally:
        os.close(descriptor)


def same_content_binding(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def write(path: Path, value: Any) -> dict[str, Any]:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return binding(path)


def append(path: Path, value: Any) -> None:
    with path.open("a") as stream:
        stream.write(
            json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        )
        stream.flush()
        os.fsync(stream.fileno())


def read_bound(value: Any) -> tuple[Path, bytes]:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise TrainingPhaseError("file binding fields changed")
    path = Path(str(value["path"]))
    if not path.is_absolute():
        raise TrainingPhaseError(f"bound input changed: {path}")
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise TrainingPhaseError(f"bound input changed: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise TrainingPhaseError(f"bound input changed: {path}")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1 << 20):
            chunks.append(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = path.lstat()
        before_identity = (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
        )
        after_identity = (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        )
        current_identity = (
            current.st_dev,
            current.st_ino,
            current.st_size,
            current.st_mtime_ns,
        )
        if (
            before_identity != after_identity
            or after_identity != current_identity
            or len(raw) != after.st_size
            or len(raw) != value["bytes"]
            or hashlib.sha256(raw).hexdigest() != value["sha256"]
        ):
            raise TrainingPhaseError(f"bound input changed: {path}")
        return path, raw
    finally:
        os.close(descriptor)


def read_config_snapshot(path: Path, claimed: str) -> bytes:
    lexical = path if path.is_absolute() else Path.cwd() / path
    return read_bound(
        {"path": str(lexical), "bytes": lexical.lstat().st_size, "sha256": claimed}
    )[1]


def load_module_bytes(name: str, path: Path, raw: bytes) -> Any:
    spec = importlib.util.spec_from_loader(name, loader=None)
    if spec is None:
        raise TrainingPhaseError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def load_helpers(
    config: Mapping[str, Any],
    snapshots: Mapping[str, tuple[Path, bytes]] | None = None,
) -> dict[str, Any]:
    verified = dict(snapshots or {})
    paths: dict[str, Path] = {}
    raw_helpers: dict[str, bytes] = {}
    for name in HELPER_IMPORT_ORDER:
        record = config["helpers"][name]
        key = str(record["path"])
        if key not in verified:
            verified[key] = read_bound(record)
        paths[name], raw_helpers[name] = verified[key]
    for parent in reversed(
        list(dict.fromkeys(str(path.parent) for path in paths.values()))
    ):
        if parent not in sys.path:
            sys.path.insert(0, parent)
    modules: dict[str, Any] = {}
    for name in HELPER_IMPORT_ORDER:
        modules[name] = load_module_bytes(name, paths[name], raw_helpers[name])
        if Path(str(modules[name].__file__)).resolve() != paths[name].resolve():
            raise TrainingPhaseError(f"helper import resolved outside binding: {name}")
    return modules


def schedule(training_order: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if len(training_order) != UPDATES:
        raise TrainingPhaseError("TRAIN order must contain exactly 2048 cases")
    rows = [
        {"step": index, "epoch": 1, "case_id": str(row["case_id"])}
        for index, row in enumerate(training_order, 1)
    ]
    if len({row["case_id"] for row in rows}) != UPDATES:
        raise TrainingPhaseError("TRAIN schedule must contain 2048 unique cases")
    if canonical(rows) != SCHEDULE_SHA256:
        raise TrainingPhaseError("accepted 2048-case training schedule changed")
    return rows


def snapshot_inputs(config: Mapping[str, Any]) -> dict[str, tuple[Path, bytes]]:
    records = [
        *config["helpers"].values(),
        *config["code"].values(),
        *config["serialization_sources"].values(),
        *(
            config[key]
            for key in (
                "predecessor_config",
                "feasibility_acceptance",
                "feasibility_result",
                "feasibility_physical_closure",
                "proposal",
                "proposal_review",
                "serialization_bound_amendment",
                "serialization_bound_review",
                "primary_capacity_adapter",
                "adapter_review",
            )
        ),
    ]
    snapshots: dict[str, tuple[Path, bytes]] = {}
    for record in records:
        key = str(record["path"])
        observed = read_bound(record)
        if key in snapshots and snapshots[key][1] != observed[1]:
            raise TrainingPhaseError("duplicate bound path changed during snapshot")
        snapshots[key] = observed
    return snapshots


def snapshot_json(
    record: Mapping[str, Any], snapshots: Mapping[str, tuple[Path, bytes]]
) -> Any:
    key = str(record["path"])
    if key not in snapshots:
        raise TrainingPhaseError(f"bound JSON was not snapshotted: {key}")
    try:
        return json.loads(snapshots[key][1])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TrainingPhaseError(f"bound JSON changed: {key}") from error


def validate_train_source_records(
    indexed: Mapping[str, Mapping[str, Any]],
    manifest: Mapping[str, Any],
    physical: Mapping[str, Any],
    validator: Any,
) -> list[Mapping[str, Any]]:
    all_records = manifest.get("records")
    if not isinstance(all_records, list) or len(all_records) != 2112:
        raise TrainingPhaseError("accepted full source inventory changed")
    records = [
        row
        for row in all_records
        if isinstance(row, Mapping) and str(row.get("case_id")) in indexed
    ]
    if (
        len(records) != UPDATES
        or {str(row["case_id"]) for row in records} != set(indexed)
        or any(row.get("study_split") != "training" for row in records)
        or any(row.get("source_model_identity") != SOURCE_IDENTITY for row in records)
    ):
        raise TrainingPhaseError("accepted full TRAIN source inventory changed")
    for record in records:
        case = indexed[str(record["case_id"])]
        render = case.get("render_checks", {}).get("olmo2")
        if (
            not isinstance(render, Mapping)
            or record.get("article_sha256") != case.get("article_sha256")
            or record.get("render_check") != render
            or record.get("shape")
            != [
                DIMENSIONS["source_layers"],
                render.get("prefix_tokens"),
                DIMENSIONS["source_width"],
            ]
            or record.get("dtype") != "torch.float32"
            or record.get("file", {}).get("path")
            != record.get("stat_identity", {}).get("path")
            or record.get("file", {}).get("bytes")
            != record.get("stat_identity", {}).get("bytes")
        ):
            raise TrainingPhaseError("TRAIN source and case metadata disagree")
    validator.validate_source_physical_records(records, physical)
    return records


def validate_config(
    config: Mapping[str, Any],
    path: Path,
    claimed: str,
    raw_config: bytes | None = None,
) -> dict[str, Any]:
    if raw_config is None:
        raw_config = read_config_snapshot(path, claimed)
    if (
        set(config) != TOP_KEYS
        or config.get("schema") != CONFIG_SCHEMA
        or hashlib.sha256(raw_config).hexdigest() != claimed
    ):
        raise TrainingPhaseError("config contract or SHA changed")
    expected_training = {
        "arms": list(ARMS),
        "updates_per_arm": UPDATES,
        "total_updates": 2 * UPDATES,
        "epochs_per_arm": 1,
        "cases": UPDATES,
        "objective": "pure_kl",
        "scored_tokens": 64,
        "schedule_sha256": SCHEDULE_SHA256,
        "fresh_optimizer_each_arm": True,
    }
    expected_budget = {
        "historical_tensor_files": 2050,
        "new_tensor_files": 2,
        "control_endpoint_serialized_bytes_maximum": 819_085_632,
        "treatment_endpoint_serialized_bytes_maximum": 1_007_829_312,
        "pair_endpoint_serialized_bytes_maximum": 1_826_914_944,
        "metadata_bytes_maximum": 512 << 20,
        "disk_reserve_bytes": 30 << 30,
        "minimum_free_bytes": 34_039_169_664,
    }
    if (
        config.get("worker_id") != "h100"
        or config.get("seed") != SEED
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
        or config.get("dimensions") != DIMENSIONS
        or config.get("training") != expected_training
        or config.get("tensor_budget") != expected_budget
        or config.get("flags") != FLAGS
    ):
        raise TrainingPhaseError("fixed paired training contract changed")
    if set(config.get("helpers", {})) != HELPERS or set(config.get("code", {})) != {
        "driver",
        "launcher",
        "collector",
    }:
        raise TrainingPhaseError("helper/code inventory changed")
    if set(config.get("serialization_sources", {})) != set(SERIALIZATION_SOURCE_SHA256):
        raise TrainingPhaseError("serialization source inventory changed")
    for name, expected_sha in SERIALIZATION_SOURCE_SHA256.items():
        record = config["serialization_sources"][name]
        if record.get("sha256") != expected_sha:
            raise TrainingPhaseError("serialization source identity changed")
    snapshots = snapshot_inputs(config)
    active_driver, _ = snapshots[str(config["code"]["driver"]["path"])]
    if active_driver.resolve() != Path(__file__).resolve():
        raise TrainingPhaseError("active driver is not the reviewed driver")
    if not same_content_binding(
        config["helpers"]["primary_capacity_adapter"],
        config["primary_capacity_adapter"],
    ):
        raise TrainingPhaseError("executed adapter differs from reviewed adapter")
    predecessor_path, predecessor_raw = snapshots[
        str(config["predecessor_config"]["path"])
    ]
    if config["predecessor_config"].get("sha256") != FEASIBILITY_CONFIG_SHA256:
        raise TrainingPhaseError("accepted H2 predecessor config changed")
    predecessor = json.loads(predecessor_raw)
    driver, driver_raw = read_bound(predecessor["code"]["driver"])
    predecessor_phase = load_module_bytes(
        "accepted_primary_capacity_feasibility", driver, driver_raw
    )
    predecessor_inputs = predecessor_phase.validate_config(
        predecessor,
        predecessor_path,
        FEASIBILITY_CONFIG_SHA256,
    )
    for key in ("cuda", "lock", "models", "dimensions", "optimizer"):
        if config[key] != predecessor[key]:
            raise TrainingPhaseError(f"{key} differs from accepted H2 spine")
    for key in (
        "proposal",
        "proposal_review",
        "serialization_bound_amendment",
        "serialization_bound_review",
        "primary_capacity_adapter",
        "adapter_review",
        "helpers",
    ):
        if config[key] != predecessor[key]:
            raise TrainingPhaseError(f"{key} differs from accepted H2 payload")
    if Path(str(config.get("output_root"))) != Path(
        "/home/ubuntu/model-mesh-20260926/olmo-granite-primary-capacity-v1/"
        "training-v1/attempt-v1"
    ):
        raise TrainingPhaseError("training output root changed")
    acceptance = snapshot_json(config["feasibility_acceptance"], snapshots)
    result = snapshot_json(config["feasibility_result"], snapshots)
    closure = snapshot_json(config["feasibility_physical_closure"], snapshots)
    if (
        acceptance.get("schema")
        != "olmo-granite-primary-capacity-feasibility-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_VALID_PRIMARY_CAPACITY_FEASIBILITY"
        or acceptance.get("approved") is not True
        or acceptance.get("config_sha256") != FEASIBILITY_CONFIG_SHA256
        or not same_content_binding(
            acceptance.get("result"), config["feasibility_result"]
        )
        or not same_content_binding(
            acceptance.get("physical_closure"), config["feasibility_physical_closure"]
        )
        or result.get("config_sha256") != FEASIBILITY_CONFIG_SHA256
        or closure.get("config_sha256") != FEASIBILITY_CONFIG_SHA256
        or any(not false_flags(x) for x in (acceptance, result, closure))
    ):
        raise TrainingPhaseError("accepted H2 feasibility lineage changed")
    old = predecessor_inputs["predecessor"]
    _, data_raw = read_bound(old["data"])
    data = json.loads(data_raw)
    rows, order = data.get("training_cases"), data.get("training_order")
    if (
        not isinstance(rows, list)
        or len(rows) != UPDATES
        or not isinstance(order, list)
        or len(order) != UPDATES
    ):
        raise TrainingPhaseError("accepted TRAIN2048 inventory changed")
    indexed = {str(row["id"]): row for row in rows}
    scheduled = schedule(order)
    _, manifest_raw = read_bound(old["source_manifest"])
    manifest = json.loads(manifest_raw)
    _, physical_raw = read_bound(old["capture_physical_closure"])
    source_physical = json.loads(physical_raw)
    records = validate_train_source_records(
        indexed,
        manifest,
        source_physical,
        predecessor_inputs["modules"]["predecessor_phase"],
    )
    source_records = {str(row["case_id"]): row for row in records}
    _, frozen_manifest_raw = read_bound(old["manifest"])
    frozen_manifest = json.loads(frozen_manifest_raw)
    if read_bound(config["predecessor_config"])[1] != predecessor_raw:
        raise TrainingPhaseError("accepted H2 predecessor changed during validation")
    return {
        "indexed": indexed,
        "schedule": scheduled,
        "source_manifest": {"records": records},
        "starting_manifest": predecessor_inputs["initialized_manifest"],
        "starting_accepted_stat": predecessor_inputs["initialized_stat"],
        "seeded_accepted_stat": predecessor_inputs["seeded_stat"],
        "predecessor": old,
        "predecessor_phase": predecessor_phase,
        "source_records": source_records,
        "snapshots": snapshots,
        "frozen_manifest": frozen_manifest,
    }


def _source_stat(record: Mapping[str, Any], descriptor: int) -> None:
    expected = record["stat_identity"]
    path = Path(str(expected["path"]))
    for observed in (os.fstat(descriptor), os.lstat(path)):
        identity = {
            "path": str(path),
            "bytes": observed.st_size,
            "device": observed.st_dev,
            "inode": observed.st_ino,
            "mtime_ns": observed.st_mtime_ns,
        }
        if not stat.S_ISREG(observed.st_mode) or identity != expected:
            raise ProbePhaseError("historical tensor stat identity changed")


def load_historical(record: Mapping[str, Any], torch: Any) -> Any:
    """Read accepted tensor values on one stat-bracketed FD, never hash them."""
    descriptor = os.open(record["file"]["path"], os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        _source_stat(record, stream.fileno())
        payload = torch.load(stream, map_location="cpu", weights_only=True)
        _source_stat(record, stream.fileno())
    return payload


def load_source(record: Mapping[str, Any], torch: Any) -> Mapping[str, Any]:
    payload = load_historical(record, torch)
    source = payload.get("source")
    expected_schema = (
        None
        if record.get("provenance") == "accepted_fit_reuse"
        else "olmo-granite-route-source-capture/v1"
    )
    if (
        record.get("provenance") not in {"accepted_fit_reuse", "new_source_capture"}
        or payload.get("schema") != expected_schema
        or payload.get("case_id") != record.get("case_id")
        or record.get("source_model_identity") != SOURCE_IDENTITY
        or payload.get("source_geometry") != record.get("source_geometry")
        or payload.get("article_sha256") != record.get("article_sha256")
        or canonical(payload.get("prefix_ids")) != record.get("prefix_ids_sha256")
        or getattr(source, "ndim", None) != 3
        or list(source.shape) != record.get("shape")
        or str(source.dtype) != record.get("dtype")
        or source.requires_grad
        or not bool(torch.isfinite(source).all())
    ):
        raise ProbePhaseError("source capture payload changed")
    return payload


def prepare_output(output: Path) -> None:
    output.mkdir(parents=False, exist_ok=False)
    if any(output.iterdir()):
        raise TrainingPhaseError("launcher must provide one new empty run directory")


def validate_output_path(config: Mapping[str, Any], output: Path) -> None:
    if output != Path(str(config["output_root"])) / "run-v1":
        raise TrainingPhaseError("training output path changed")


def optimizer_state_proof(
    optimizer: Any, adapter: Any, torch: Any, expected_step: int
) -> dict[str, Any]:
    parameters = list(adapter.parameters())
    state = optimizer.state
    groups = optimizer.param_groups
    if (
        len(groups) != 1
        or groups[0].get("lr") != 1e-5
        or groups[0].get("eps") != 1e-6
        or groups[0].get("weight_decay") != 0.01
        or groups[0].get("foreach") is not False
        or tuple(groups[0].get("betas", ())) != (0.9, 0.999)
        or list(groups[0].get("params", ())) != parameters
    ):
        raise TrainingPhaseError("fresh AdamW group contract changed")
    if set(state) != set(parameters):
        raise TrainingPhaseError("AdamW state did not materialize for every parameter")
    rows = []
    for parameter in parameters:
        item = state[parameter]
        if set(item) != {"step", "exp_avg", "exp_avg_sq"}:
            raise TrainingPhaseError("AdamW state fields changed")
        if tuple(item["exp_avg"].shape) != tuple(parameter.shape) or tuple(
            item["exp_avg_sq"].shape
        ) != tuple(parameter.shape):
            raise TrainingPhaseError("AdamW state shape changed")
        if any(
            not bool(torch.isfinite(item[key]).all())
            for key in ("step", "exp_avg", "exp_avg_sq")
        ):
            raise TrainingPhaseError("AdamW state is nonfinite")
        step = float(item["step"].item())
        if step != expected_step:
            raise TrainingPhaseError("AdamW state step changed")
        rows.append(
            {
                "name": next(
                    name
                    for name, value in adapter.named_parameters()
                    if value is parameter
                ),
                "shape": list(parameter.shape),
                "step": step,
            }
        )
    return {
        "schema": "olmo-granite-primary-capacity-paired-training-optimizer-state/v1",
        "parameters": len(rows),
        "expected_step": expected_step,
        "rows": rows,
        "group": {
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "betas": [0.9, 0.999],
        },
        **FLAGS,
    }


def training_update_row(
    schedule_row: Mapping[str, Any], measured: Mapping[str, Any]
) -> dict[str, Any]:
    phase_update = int(schedule_row["step"])
    if not 1 <= phase_update <= UPDATES:
        raise TrainingPhaseError("phase update is outside the frozen schedule")
    return {
        **schedule_row,
        **measured,
        "phase_update": phase_update,
        "prior_updates": PRIOR_UPDATES,
        "cumulative_update": PRIOR_UPDATES + phase_update,
        **FLAGS,
    }


def endpoint_change_proof(starting, endpoint, arm):
    start_rows = starting.get("tensors")
    end_rows = endpoint.get("tensors")
    if not isinstance(start_rows, list) or not isinstance(end_rows, list):
        raise TrainingPhaseError("endpoint manifest rows changed")
    start_by_name = {row.get("name"): row for row in start_rows}
    end_by_name = {row.get("name"): row for row in end_rows}
    expected_start = {
        name
        for name, (_, dtype) in state_specs(DIMENSIONS, CONTROL).items()
        if dtype == "torch.float32"
    }
    expected_end = {
        name
        for name, (_, dtype) in state_specs(DIMENSIONS, arm).items()
        if dtype == "torch.float32"
    }
    if set(start_by_name) != expected_start or set(end_by_name) != expected_end:
        raise TrainingPhaseError("endpoint adapter tensor names changed")
    for name, (shape, dtype) in state_specs(DIMENSIONS, arm).items():
        if dtype != "torch.float32":
            continue
        row = end_by_name[name]
        count = math.prod(shape)
        if (
            row.get("shape") != shape
            or row.get("dtype") != dtype
            or row.get("count") != count
        ):
            raise TrainingPhaseError("endpoint adapter structure changed")
    changed = sum(
        row.get("native_sha256") != end_by_name[name].get("native_sha256")
        for name, row in start_by_name.items()
    )
    if changed <= 0 or starting.get("manifest_sha256") == endpoint.get(
        "manifest_sha256"
    ):
        raise TrainingPhaseError("endpoint adapter did not change")
    return {
        "schema": "olmo-granite-primary-capacity-paired-endpoint-change-proof/v1",
        "arm": arm,
        "starting_manifest_sha256": starting["manifest_sha256"],
        "endpoint_manifest_sha256": endpoint["manifest_sha256"],
        "base_tensors": len(start_rows),
        "added_capacity_tensors": 0 if arm == CONTROL else 2,
        "changed_base_tensors": changed,
        **FLAGS,
    }


def _plain_cpu_state(adapter, torch, arm, dimensions=DIMENSIONS):
    observed = adapter.state_dict()
    observed_names = list(observed)
    expected_names = list(BASE_STATE_NAMES if arm == CONTROL else TREATMENT_STATE_NAMES)
    if observed_names != expected_names:
        raise TrainingPhaseError("endpoint state inventory changed")
    specs = state_specs(dimensions, arm)
    state = {}
    pointers = set()
    serialization_names = (
        BASE_STATE_NAMES if arm == CONTROL else TREATMENT_SERIALIZATION_NAMES
    )
    for name in serialization_names:
        value = observed[name]
        item = value.detach().to(device="cpu", copy=True).contiguous()
        expected_shape, expected_dtype = specs[name]
        expected_stride = list(torch.empty(expected_shape, dtype=item.dtype).stride())
        if (
            type(item) is not torch.Tensor
            or item.requires_grad
            or item.layout != torch.strided
            or list(item.shape) != expected_shape
            or str(item.dtype) != expected_dtype
            or list(item.stride()) != expected_stride
        ):
            raise TrainingPhaseError("endpoint state tensor contract changed")
        if (
            item.storage_offset() != 0
            or not item.is_contiguous()
            or item.__dict__
            or item.untyped_storage().nbytes() != item.numel() * item.element_size()
            or getattr(item, "_backward_hooks", None)
        ):
            raise TrainingPhaseError("endpoint state storage contract changed")
        pointer = int(item.untyped_storage().data_ptr())
        if pointer in pointers:
            raise TrainingPhaseError("endpoint state storages alias")
        pointers.add(pointer)
        state[name] = item
    return state


def _validate_archive(path, storage_count):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
    tails = {name.split("/", 1)[1] for name in names if "/" in name}
    expected = {
        "data.pkl",
        ".format_version",
        ".storage_alignment",
        "byteorder",
        "version",
        ".data/serialization_id",
    } | {f"data/{index}" for index in range(storage_count)}
    if len(names) != storage_count + 6 or tails != expected:
        raise TrainingPhaseError("endpoint archive record inventory changed")


def _write_checkpoint(path, payload, torch, *, storage_count, tensor_bytes, maximum):
    if not str(torch.__version__).startswith("2.7.0"):
        raise TrainingPhaseError("reviewed PyTorch serializer version changed")
    serialization = torch.serialization
    tls = serialization._serialization_tls
    if (
        serialization.get_crc32_options() is not True
        or serialization._get_storage_alignment() != 64
        or tls.skip_data is not False
        or tls.materialize_fake_tensors is not False
    ):
        raise TrainingPhaseError("reviewed PyTorch serializer globals changed")
    try:
        with path.open("xb") as stream:
            torch.save(
                payload,
                stream,
                pickle_protocol=2,
                _use_new_zipfile_serialization=True,
                _disable_byteorder_record=False,
            )
            stream.flush()
            os.fsync(stream.fileno())
        size = path.stat().st_size
        if size > maximum or size <= tensor_bytes:
            raise TrainingPhaseError("endpoint serialized bound failed")
        _validate_archive(path, storage_count)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return size


def save_endpoint(adapter, out, arm, config, roster, torch):
    checkpoint_path = out / f"adapter-endpoint-{arm}-02048.pt"
    state = _plain_cpu_state(adapter, torch, arm)
    tensor_bytes = sum(
        int(value.numel() * value.element_size()) for value in state.values()
    )
    expected_raw = 785_531_200 if arm == CONTROL else 974_274_880
    maximum = (
        config["tensor_budget"]["control_endpoint_serialized_bytes_maximum"]
        if arm == CONTROL
        else config["tensor_budget"]["treatment_endpoint_serialized_bytes_maximum"]
    )
    if tensor_bytes != expected_raw:
        raise TrainingPhaseError("endpoint raw storage inventory changed")
    if shutil.disk_usage(out).free < maximum + int(
        config["tensor_budget"]["disk_reserve_bytes"]
    ):
        raise TrainingPhaseError("endpoint would consume fixed disk reserve")
    payload = {
        "schema": "olmo-granite-primary-capacity-paired-training-checkpoint/v1",
        "label": f"{arm}_endpoint_02048",
        "arm": arm,
        "step": 2048,
        "dimensions": DIMENSIONS,
        "mapping": "primary_monotone",
        "seed": SEED,
        "objective": "pure_kl",
        "state_dict": state,
        **FLAGS,
    }
    if set(payload) != {
        "schema",
        "label",
        "arm",
        "step",
        "dimensions",
        "mapping",
        "seed",
        "objective",
        "state_dict",
        *FLAGS,
    }:
        raise TrainingPhaseError("endpoint payload graph changed")
    _write_checkpoint(
        checkpoint_path,
        payload,
        torch,
        storage_count=len(state),
        tensor_bytes=tensor_bytes,
        maximum=maximum,
    )
    metadata = {key: value for key, value in payload.items() if key != "state_dict"} | {
        "checkpoint": binding(checkpoint_path),
        "raw_tensor_bytes": tensor_bytes,
        "serialized_bytes_maximum": maximum,
        "adapter_manifest": roster.parameter_manifest(torch, adapter),
    }
    write(out / f"adapter-endpoint-{arm}-02048.json", metadata)
    return metadata


def resources(config: Mapping[str, Any], *, admission: bool) -> dict[str, Any]:
    cuda = config["cuda"]
    apps = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    processes = [
        {"pid": int(row[1]), "used_bytes": int(row[2]) << 20}
        for row in csv.reader(apps.splitlines(), skipinitialspace=True)
        if row and row[0] == cuda["gpu_uuid"]
    ]
    protected_pid = int(cuda["protected_pid"])
    allowed = {protected_pid} if admission else {protected_pid, os.getpid()}
    if {row["pid"] for row in processes} - allowed:
        raise TrainingPhaseError("unexpected external H100 owner")
    if admission and (len(processes) != 1 or processes[0]["pid"] != protected_pid):
        raise TrainingPhaseError("H100 protected-owner admission changed")
    query = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    gpu = next(
        (
            {
                "uuid": row[0],
                "free_bytes": int(row[1]) << 20,
                "total_bytes": int(row[2]) << 20,
            }
            for row in csv.reader(query.splitlines(), skipinitialspace=True)
            if row and row[0] == cuda["gpu_uuid"]
        ),
        None,
    )
    if gpu is None or (admission and gpu["free_bytes"] < cuda["minimum_free_bytes"]):
        raise TrainingPhaseError("GPU capacity admission failed")

    def memory(path: str, key: str) -> int:
        for line in Path(path).read_text().splitlines():
            parts = line.split()
            if parts and parts[0] == key + ":":
                return int(parts[1]) * 1024
        raise TrainingPhaseError("host memory evidence missing")

    host = {
        "available_bytes": memory("/proc/meminfo", "MemAvailable"),
        "process_rss_bytes": memory("/proc/self/status", "VmRSS"),
    }
    if (
        host["available_bytes"] < cuda["minimum_host_available_bytes"]
        or host["process_rss_bytes"] > cuda["process_rss_ceiling_bytes"]
    ):
        raise TrainingPhaseError("host capacity gate failed")
    own = sum(row["used_bytes"] for row in processes if row["pid"] == os.getpid())
    if own > cuda["process_ceiling_bytes"]:
        raise TrainingPhaseError("own GPU ceiling exceeded")
    free_disk = shutil.disk_usage(Path(str(config["output_root"])).parent).free
    if admission and free_disk < config["tensor_budget"]["minimum_free_bytes"]:
        raise TrainingPhaseError("training disk admission failed")
    if not admission and free_disk < cuda["disk_reserve_bytes"]:
        raise TrainingPhaseError("disk reserve unavailable")
    return {
        "gpu": gpu,
        "host_memory": host,
        "processes": processes,
        "own_bytes": own,
        "free_disk_bytes": free_disk,
        "unix": time.time(),
    }


def admission_receipt(config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": "olmo-granite-primary-capacity-paired-training-admission/v1",
        **resources(config, admission=True),
        **FLAGS,
    }


def resource_row(config: Mapping[str, Any], torch: Any, stage: str) -> dict[str, Any]:
    row = {
        "stage": stage,
        **resources(config, admission=False),
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }
    if (
        int(row["own_bytes"]) > config["cuda"]["process_ceiling_bytes"]
        or int(row["peak_allocated_bytes"]) > config["cuda"]["allocator_limit_bytes"]
        or int(row["peak_reserved_bytes"]) > config["cuda"]["allocator_limit_bytes"]
        or int(row["host_memory"]["process_rss_bytes"])
        > config["cuda"]["process_rss_ceiling_bytes"]
        or {item["pid"] for item in row["processes"]}
        != {int(config["cuda"]["protected_pid"]), os.getpid()}
    ):
        raise TrainingPhaseError("resource ceiling crossed")
    return row


def training_gradient_proof(adapter, torch, *, arm, first_update):
    rows = []
    for name, parameter in adapter.named_parameters():
        gradient = parameter.grad
        if gradient is None or not bool(torch.isfinite(gradient).all()):
            raise TrainingPhaseError("adapter gradient missing or nonfinite")
        norm = float(torch.linalg.vector_norm(gradient.detach().float()).item())
        if not math.isfinite(norm):
            raise TrainingPhaseError("adapter gradient norm is nonfinite")
        rows.append(
            {"name": name, "shape": list(parameter.shape), "norm": norm, "finite": True}
        )
    by_name = {row["name"]: row for row in rows}
    if arm == TREATMENT:
        encoder = by_name.get("capacity_encoder")
        decoder = by_name.get("capacity_decoder")
        if encoder is None or decoder is None or decoder["norm"] <= 0.0:
            raise TrainingPhaseError("capacity decoder gradient contract changed")
        if first_update and encoder["norm"] != 0.0:
            raise TrainingPhaseError(
                "initial capacity encoder gradient must be exact zero"
            )
        if not first_update and encoder["norm"] <= 0.0:
            raise TrainingPhaseError(
                "trained capacity encoder gradient must be positive"
            )
    return {"parameters": len(rows), "rows": rows, "all_finite": True}


def _float(value: Any, *, label: str, positive: bool = False) -> float:
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0):
        raise ProbePhaseError(
            f"{label} must be finite" + (" and positive" if positive else "")
        )
    return result


def check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise ProbePhaseError("inner timeout expired")


def clear_scratch(*values: Any) -> None:
    """Release graph-owning evidence before allocator cleanup, including failures."""

    for value in values:
        if isinstance(value, dict):
            value.clear()


def _set_forward(runtime: Any, purpose: str, prefix_tokens: int) -> None:
    runtime.trace.clear()
    runtime._native_prefix_length = prefix_tokens
    runtime._forward_purpose = purpose


def _clear_forward(runtime: Any) -> None:
    runtime._native_prefix_length = 0
    runtime._forward_purpose = None


def forward_backward(
    runtime: Any,
    adapter: Any,
    source: Any,
    plan: Any,
    rendered: Mapping[str, Any],
    modules: Mapping[str, ModuleType],
    torch: Any,
    *,
    arm: str,
    pass_index: int,
) -> dict[str, Any]:
    scoring = modules["continuation_scoring"]
    architectures = modules["mesh_architectures"]
    capacity = modules["primary_capacity_adapter"]
    train_core = modules["train_core"]
    objective_switch = modules["objective_switch"]
    prefix = list(rendered["prefix_ids"])
    continuation = list(rendered["continuation_ids"])
    targets = list(rendered["target_ids"])
    if (
        not prefix
        or len(continuation) != 65
        or continuation[1:] != targets
        or len(targets) != 64
    ):
        raise ProbePhaseError("64-token continuation contract changed")
    if (
        getattr(source, "ndim", None) != 3
        or not source.is_floating_point()
        or source.requires_grad
        or not bool(torch.isfinite(source).all())
    ):
        raise ProbePhaseError("source must remain frozen and finite")
    parameters = list(adapter.parameters())
    model_parameters = list(runtime.model.parameters())
    if (
        not parameters
        or not adapter.training
        or any(not parameter.requires_grad for parameter in parameters)
    ):
        raise ProbePhaseError("adapter must remain trainable")
    if (
        not model_parameters
        or runtime.model.training
        or any(parameter.requires_grad for parameter in model_parameters)
        or any(
            not bool(torch.isfinite(parameter).all()) for parameter in model_parameters
        )
    ):
        raise ProbePhaseError("recipient must remain frozen")
    runtime.model.zero_grad(set_to_none=True)
    source_before_version = int(source._version)
    _set_forward(runtime, f"primary_capacity_{arm}_teacher", len(prefix))
    try:
        with torch.no_grad():
            teacher = runtime.model(
                input_ids=runtime.ids(prefix + continuation[:-1]),
                use_cache=True,
                logits_to_keep=64,
            )
    finally:
        _clear_forward(runtime)
    teacher_trace = list(runtime.trace)
    teacher_proof = scoring.validate_execution(
        teacher_trace,
        len(prefix),
        continuation,
        execution_kind="native_full",
        prefix_ids=prefix,
        model_id=runtime.alias,
        purpose=f"primary_capacity_{arm}_teacher",
    )
    teacher_logits = teacher.logits[:, -64:].detach().float()
    teacher_content_full = architectures.cache_to_content(
        teacher.past_key_values, runtime.model
    )
    teacher_content = teacher_content_full[:, : len(prefix), :].detach().float().clone()
    del teacher, teacher_content_full
    if (
        tuple(teacher_logits.shape[:2]) != (1, 64)
        or not bool(torch.isfinite(teacher_logits).all())
        or not bool(torch.isfinite(teacher_content).all())
        or teacher_content.requires_grad
    ):
        raise ProbePhaseError("native teacher logits or prefix content changed")
    predicted = capacity.map_primary_capacity_content(adapter, source, plan)
    if not predicted.requires_grad or not bool(torch.isfinite(predicted).all()):
        raise ProbePhaseError("adapter mapping is not graph-connected and finite")
    if tuple(predicted.shape) != tuple(teacher_content.shape):
        raise ProbePhaseError("mapped and native prefix cache geometry differs")
    mse = train_core._normalized_cache_mse(
        predicted, teacher_content, adapter.y_scale, torch
    )
    mapped_cache = architectures.content_to_cache(predicted, runtime.model)
    cache_tensors: list[Any] = []
    for pair in architectures.cache_pairs(mapped_cache):
        for tensor in pair:
            if id(tensor) not in {id(item) for item in cache_tensors}:
                cache_tensors.append(tensor)
    if not cache_tensors or any(
        not tensor.requires_grad or tensor.grad_fn is None for tensor in cache_tensors
    ):
        raise ProbePhaseError("mapped cache is not connected to adapter gradients")
    for tensor in cache_tensors:
        tensor.retain_grad()
    cache_versions = [int(tensor._version) for tensor in cache_tensors]
    _set_forward(runtime, f"primary_capacity_{arm}_mapped", 0)
    try:
        mapped = runtime.model(
            input_ids=runtime.ids(continuation[:-1]),
            past_key_values=mapped_cache,
            use_cache=False,
            logits_to_keep=64,
        )
    finally:
        _clear_forward(runtime)
    mapped_trace = list(runtime.trace)
    mapped_proof = scoring.validate_execution(
        mapped_trace,
        len(prefix),
        continuation,
        execution_kind="cached_suffix",
        model_id=runtime.alias,
        purpose=f"primary_capacity_{arm}_mapped",
    )
    if [int(tensor._version) for tensor in cache_tensors] != cache_versions:
        raise ProbePhaseError("recipient mutated the graph-connected input cache")
    logits = mapped.logits[:, -64:].float()
    labels = runtime.ids(targets)
    if (
        tuple(logits.shape) != tuple(teacher_logits.shape)
        or not logits.requires_grad
        or not bool(torch.isfinite(logits).all())
    ):
        raise ProbePhaseError("mapped logits are not finite and graph-connected")
    ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels.reshape(-1)
    )
    kl = (
        torch.nn.functional.kl_div(
            logits.log_softmax(-1), teacher_logits.softmax(-1), reduction="batchmean"
        )
        / 64
    )
    loss = objective_switch.combine("pure_kl", ce, kl, mse)
    if not loss.requires_grad or not bool(torch.isfinite(loss)):
        raise ProbePhaseError("pure-KL probe loss changed")
    loss.backward()
    cache_gradient_square = 0.0
    cache_gradient_tensors = 0
    for tensor in cache_tensors:
        gradient = tensor.grad
        if gradient is None or not bool(torch.isfinite(gradient).all()):
            raise ProbePhaseError("mapped cache did not receive finite gradients")
        cache_gradient_square += float(gradient.detach().float().square().sum().item())
        cache_gradient_tensors += 1
    cache_gradient_norm = math.sqrt(cache_gradient_square)
    if not math.isfinite(cache_gradient_norm) or cache_gradient_norm <= 0:
        raise ProbePhaseError("mapped cache gradient norm must be positive")
    if (
        source.grad is not None
        or int(source._version) != source_before_version
        or any(parameter.grad is not None for parameter in model_parameters)
    ):
        raise ProbePhaseError("frozen source or recipient changed during backward")
    gradients = training_gradient_proof(
        adapter, torch, arm=arm, first_update=pass_index == 1
    )
    return {
        "objective": objective_switch.specification("pure_kl"),
        "ce": _float(ce.detach().cpu().item(), label="CE"),
        "kl_native_to_mapped": _float(kl.detach().cpu().item(), label="KL"),
        "normalized_prefix_cache_mse": _float(
            mse.detach().cpu().item(), label="normalized MSE"
        ),
        "loss": _float(loss.detach().cpu().item(), label="loss"),
        "gradients": gradients,
        "input_cache_gradient_norm": cache_gradient_norm,
        "input_cache_gradient_tensors": cache_gradient_tensors,
        "teacher_forward_trace": teacher_trace,
        "teacher_full_prefix_proof": teacher_proof,
        "mapped_forward_trace": mapped_trace,
        "mapped_suffix_only_proof": mapped_proof,
        "teacher_forward_calls": 1,
        "mapped_forward_calls": 1,
        "source_mappings": 1,
        "scored_tokens": 64,
        "target_ids_sha256": canonical(targets),
        "source_frozen": True,
        "recipient_frozen": True,
        "_keepalive": {
            "teacher_content": teacher_content,
            "teacher_logits": teacher_logits,
            "predicted": predicted,
            "mapped_cache": mapped_cache,
            "cache_tensors": cache_tensors,
            "mapped_output": mapped,
            "mapped_logits": logits,
            "labels": labels,
            "ce": ce,
            "kl": kl,
            "mse": mse,
            "loss": loss,
        },
    }


def parameter_manifest(adapter: Any) -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "requires_grad": bool(value.requires_grad),
            "version": int(value._version),
        }
        for name, value in adapter.named_parameters()
    ]


def _fresh_adapter(
    inputs: Mapping[str, Any],
    modules: Mapping[str, ModuleType],
    torch: Any,
    *,
    arm: str,
) -> tuple[Any, dict[str, Any]]:
    base = (
        modules["mesh_adapter"]
        .PositionAwareAdapter(**DIMENSIONS)
        .to(device="cpu", dtype=torch.float32)
    )
    predecessor = inputs["validated"]["predecessor"]
    initialized_path = Path(str(predecessor["initialized_checkpoint"]["path"]))
    before = modules["predecessor_phase"].stat_identity(initialized_path)
    if before != inputs["validated"]["starting_accepted_stat"]:
        raise TrainingPhaseError("accepted initialized checkpoint stat changed")
    checkpoint = load_historical(
        {
            "file": predecessor["initialized_checkpoint"],
            "stat_identity": inputs["validated"]["starting_accepted_stat"],
        },
        torch,
    )
    if (
        checkpoint.get("label") != "initialized-primary-monotone"
        or checkpoint.get("step") != 0
        or checkpoint.get("mapping") != "primary_monotone"
        or checkpoint.get("mapping_values") != predecessor["primary_mapping"]
        or not isinstance(checkpoint.get("state_dict"), Mapping)
    ):
        raise TrainingPhaseError("map-specific initialized checkpoint changed")
    modules["predecessor_phase"].load_adapter_initializer_on_cuda(
        base,
        checkpoint["state_dict"],
        inputs["validated"]["starting_manifest"],
        torch,
        modules["roster_runtime"],
        modules["fit_probe"],
    )
    checkpoint = None
    if arm == CONTROL:
        return base, before
    if arm != TREATMENT:
        raise TrainingPhaseError("unknown primary-capacity training arm")
    treatment = modules["primary_capacity_adapter"].upgrade_primary_capacity_adapter(
        base
    )
    base = None
    return treatment, before


def _strict_cleanup(
    modules: Mapping[str, ModuleType], torch: Any, runtime: Any, path: Path
) -> Mapping[str, Any]:
    return modules["fit_probe"]._cleanup(
        torch, modules["roster_runtime"], runtime, path
    )


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    raw_config = read_config_snapshot(config_path, claimed)
    config = json.loads(raw_config)
    inputs = validate_config(config, config_path, claimed, raw_config)
    validate_output_path(config, output)
    prepare_output(output)
    run = output
    write(
        run / "RUN.json",
        {
            "schema": "olmo-granite-primary-capacity-paired-training-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "h100",
            "arm_order": list(ARMS),
        },
    )
    mods = load_helpers(config, inputs["snapshots"])
    admission = admission_receipt(config)
    write(run / "admission.json", admission)
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise TrainingPhaseError("CUDA environment controls changed")
    import torch
    import transformers  # type: ignore[import-not-found]

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(0)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        config["cuda"]["allocator_limit_bytes"] / total, 0
    )
    write(
        run / "runtime-controls.json",
        {
            "schema": "olmo-granite-primary-capacity-paired-training-runtime-controls/v1",
            "seed": SEED,
            "arm_order": list(ARMS),
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "deterministic_algorithms": True,
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "allocator_limit_bytes": config["cuda"]["allocator_limit_bytes"],
            **FLAGS,
        },
    )
    resources_path = run / "resources.jsonl"
    source_rows = {
        str(row["case_id"]): row for row in inputs["source_manifest"]["records"]
    }
    arm_results = {}
    endpoints = []
    cleanups = {}
    primary = None
    overall_started = time.perf_counter()
    for arm in ARMS:
        runtime = adapter = optimizer = None
        source_payload = source = plan = measured = keepalive = pre_clip = None
        arm_dir = run / arm
        arm_dir.mkdir()
        try:
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            roster = mods["roster_runtime"]
            frozen_manifest = inputs["frozen_manifest"]
            runtime = mods["selected_layer_training"].build_bf16_runtime(
                frozen_manifest["models"]["granite"],
                torch=torch,
                transformers=transformers,
                rendering=mods["mesh_rendering"],
                roster=roster,
            )
            roster._validate_execution_domain(torch, runtime.model)
            if (
                runtime.identity != TARGET_IDENTITY
                or runtime.model_artifacts_sha256 != TARGET_ARTIFACT
            ):
                raise TrainingPhaseError("Granite runtime identity changed")
            model_before = mods["fit_probe"]._manifest(torch, roster, runtime.model)
            write(arm_dir / "model-before.json", model_before)
            append(
                resources_path,
                resource_row(config, torch, f"{arm}-target-model-loaded"),
            )
            adapter, starting_before = _fresh_adapter(
                {"validated": inputs}, mods, torch, arm=arm
            )
            old = inputs["predecessor"]
            starting_path = stat_check(old["initialized_checkpoint"])
            seeded_path = stat_check(old["seeded_control_checkpoint"])
            seeded_before = verify_stat_identity(
                seeded_path, inputs["seeded_accepted_stat"]
            )
            adapter.to("cuda:0", dtype=torch.float32).train()
            parameters = sum(value.numel() for value in adapter.parameters())
            if parameters != (
                BASE_PARAMETERS if arm == CONTROL else TREATMENT_PARAMETERS
            ):
                raise TrainingPhaseError("arm parameter inventory changed")
            optimizer = mods["train_core"].build_optimizer(adapter, torch)
            if optimizer.state:
                raise TrainingPhaseError("fresh AdamW did not start empty")
            updates_path = arm_dir / "updates.jsonl"
            arm_started = time.perf_counter()
            first_optimizer = None
            for schedule_row in inputs["schedule"]:
                if time.perf_counter() - overall_started > INNER_TIMEOUT:
                    raise TimeoutError("paired training inner deadline exceeded")
                case_id = schedule_row["case_id"]
                try:
                    case = inputs["indexed"][case_id]
                    source_payload = load_source(source_rows[case_id], torch)
                    rendered = mods["fit_probe"]._render(
                        runtime, case, mods["mesh_rendering"]
                    )
                    source = source_payload["source"].to("cuda:0")
                    plan = mods["mesh_rendering"].alignment_plan(
                        source_payload["source_geometry"],
                        rendered["geometry"],
                        device="cuda:0",
                    )
                    optimizer.zero_grad(set_to_none=True)
                    measured = forward_backward(
                        runtime,
                        adapter,
                        source,
                        plan,
                        rendered,
                        mods,
                        torch,
                        arm=arm,
                        pass_index=(
                            1 if arm == TREATMENT and schedule_row["step"] == 1 else 2
                        ),
                    )
                    keepalive = measured.pop("_keepalive")
                    pre_clip = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                    if not bool(torch.isfinite(pre_clip)):
                        raise TrainingPhaseError("gradient clipping norm is nonfinite")
                    pre_clip_value = float(pre_clip.detach().cpu().item())
                    measured.update(
                        {
                            "arm": arm,
                            "pre_clip_grad_norm": pre_clip_value,
                            "clip_norm": 1.0,
                            "clip_scale": min(1.0, 1.0 / (pre_clip_value + 1e-6)),
                            "clip_applied": pre_clip_value > 1.0,
                            "optimizer_updates": 1,
                        }
                    )
                    optimizer.step()
                    keepalive = pre_clip = None
                    source_record = source_rows[case_id]
                    verify_stat_identity(
                        Path(str(source_record["file"]["path"])),
                        source_record["stat_identity"],
                    )
                    append(
                        resources_path,
                        resource_row(
                            config, torch, f"{arm}-update-{schedule_row['step']}"
                        ),
                    )
                    append(updates_path, training_update_row(schedule_row, measured))
                    if schedule_row["step"] == 1:
                        first_optimizer = write(
                            arm_dir / "optimizer-state-after-first-update.json",
                            optimizer_state_proof(optimizer, adapter, torch, 1),
                        )
                finally:
                    source_payload = source = plan = measured = keepalive = pre_clip = (
                        None
                    )
                    gc.collect()
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
            final_optimizer = write(
                arm_dir / "optimizer-state-final.json",
                optimizer_state_proof(optimizer, adapter, torch, UPDATES),
            )
            optimizer.zero_grad(set_to_none=True)
            optimizer = None
            adapter.eval().requires_grad_(False)
            endpoint = save_endpoint(adapter, arm_dir, arm, config, roster, torch)
            endpoint_metadata = binding(arm_dir / f"adapter-endpoint-{arm}-02048.json")
            endpoint_change = write(
                arm_dir / "endpoint-change-proof.json",
                endpoint_change_proof(
                    inputs["starting_manifest"], endpoint["adapter_manifest"], arm
                ),
            )
            starting_after = verify_stat_identity(
                starting_path, inputs["starting_accepted_stat"]
            )
            if starting_after != starting_before:
                raise TrainingPhaseError("starting endpoint changed during arm")
            seeded_after = verify_stat_identity(
                seeded_path, inputs["seeded_accepted_stat"]
            )
            if seeded_after != seeded_before:
                raise TrainingPhaseError("seeded control changed during arm")
            historical_identity = write(
                arm_dir / "historical-checkpoint-identities.json",
                {
                    "schema": "olmo-granite-primary-capacity-paired-historical-identities/v1",
                    "arm": arm,
                    "starting": {"before": starting_before, "after": starting_after},
                    "seeded": {"before": seeded_before, "after": seeded_after},
                    "historical_tensor_files_hashed": 0,
                    **FLAGS,
                },
            )
            summary = write(
                arm_dir / "summary.json",
                {
                    "schema": "olmo-granite-primary-capacity-paired-training-arm-summary/v1",
                    "arm": arm,
                    "updates": UPDATES,
                    "objective": "pure_kl",
                    "schedule_sha256": SCHEDULE_SHA256,
                    "prior_updates": PRIOR_UPDATES,
                    "cumulative_updates": CUMULATIVE_UPDATES,
                    "fresh_optimizer": True,
                    "optimizer_state_resumed": False,
                    "training_seconds": time.perf_counter() - arm_started,
                    **FLAGS,
                },
            )
            frozen = write(
                arm_dir / "ENDPOINT-FROZEN.json",
                {
                    "schema": "olmo-granite-primary-capacity-paired-training-endpoint-frozen/v1",
                    "arm": arm,
                    "endpoint": endpoint_metadata,
                    "summary": summary,
                    "endpoint_change_proof": endpoint_change,
                    "final_optimizer_state": final_optimizer,
                    "updates": UPDATES,
                    "cumulative_updates": CUMULATIVE_UPDATES,
                    "evaluation_observed": False,
                    **FLAGS,
                },
            )
            model_after = mods["fit_probe"]._manifest(torch, roster, runtime.model)
            write(arm_dir / "model-after.json", model_after)
            if model_after != model_before:
                raise TrainingPhaseError("Granite model changed during paired training")
            adapter = None
            gc.collect()
            cleanup = mods["fit_probe"]._cleanup(
                torch, roster, runtime, arm_dir / "cleanup.json"
            )
            runtime = None
            if cleanup.get("strict_zero") is not True:
                raise TrainingPhaseError("arm cleanup was not strict zero")
            cleanups[arm] = binding(arm_dir / "cleanup.json")
            endpoints.append(endpoint_metadata)
            arm_results[arm] = {
                "summary": summary,
                "endpoint": endpoint_metadata,
                "endpoint_frozen": frozen,
                "endpoint_change_proof": endpoint_change,
                "optimizer_state_after_first_update": first_optimizer,
                "optimizer_state_final": final_optimizer,
                "historical_checkpoint_identities": historical_identity,
            }
        except BaseException as error:
            primary = error
            raise
        finally:
            source_payload = source = plan = measured = keepalive = pre_clip = (
                optimizer
            ) = None
            del keepalive
            if adapter is not None:
                try:
                    adapter.to("cpu")
                except BaseException:
                    pass
            adapter = None
            gc.collect()
            if runtime is not None:
                try:
                    mods["fit_probe"]._cleanup(
                        torch,
                        mods["roster_runtime"],
                        runtime,
                        arm_dir / "cleanup-error-state.json",
                    )
                except BaseException as cleanup_error:
                    try:
                        write(
                            arm_dir / "cleanup-error.json",
                            {
                                "error_type": type(cleanup_error).__name__,
                                "error_message": str(cleanup_error),
                                "primary_error": type(primary).__name__
                                if primary
                                else None,
                                **FLAGS,
                            },
                        )
                    except BaseException:
                        pass
    append(resources_path, resource_row(config, torch, "completed"))
    tensor_inventory = write(
        run / "tensor-inventory.json",
        {
            "schema": "olmo-granite-primary-capacity-paired-training-tensor-inventory/v1",
            "records": endpoints,
            "new_tensor_files": 2,
            "historical_tensor_files_hashed": 0,
            **FLAGS,
        },
    )
    result = {
        "schema": RESULT_SCHEMA,
        "config_sha256": claimed,
        "arm_order": list(ARMS),
        "arms": arm_results,
        "endpoints": endpoints,
        "cleanups": cleanups,
        "updates_per_arm": UPDATES,
        "optimizer_steps": 2 * UPDATES,
        "prior_updates": PRIOR_UPDATES,
        "cumulative_updates": CUMULATIVE_UPDATES,
        "fresh_optimizer_each_arm": True,
        "optimizer_state_resumed": False,
        "strict_zero_cleanups": 2,
        "training_performed": True,
        "dev_source_values_loaded": False,
        "dev_evaluation_performed": False,
        "historical_tensor_files_hashed": 0,
        "new_endpoint_files_hashed": 2,
        "tensor_inventory": tensor_inventory,
        "resources": binding(resources_path),
        "proposal": dict(config["proposal"]),
        "feasibility_acceptance": dict(config["feasibility_acceptance"]),
        "predecessor_config": dict(config["predecessor_config"]),
        "serialization_bound_amendment": dict(config["serialization_bound_amendment"]),
        **FLAGS,
    }
    result_binding = write(run / "result.json", result)
    write(
        run / "WORK-COMPLETE.json",
        {
            "schema": "olmo-granite-primary-capacity-paired-training-work-complete/v1",
            "pid": os.getpid(),
            "completed_unix": time.time(),
            "config_sha256": claimed,
            "result": result_binding,
            **FLAGS,
        },
    )
    return result


def validate_only(config_path: Path, claimed: str) -> dict[str, Any]:
    raw_config = read_config_snapshot(config_path, claimed)
    config = json.loads(raw_config)
    inputs = validate_config(config, config_path, claimed, raw_config)
    for record in inputs["source_manifest"]["records"]:
        file_record = record["file"]
        path = Path(str(file_record["path"]))
        if (
            record["stat_identity"].get("bytes") != file_record["bytes"]
            or verify_stat_identity(path, record["stat_identity"])
            != record["stat_identity"]
        ):
            raise TrainingPhaseError("TRAIN source stat identity changed")
    old = inputs["predecessor"]
    verify_stat_identity(
        Path(str(old["initialized_checkpoint"]["path"])),
        inputs["starting_accepted_stat"],
    )
    verify_stat_identity(
        Path(str(old["seeded_control_checkpoint"]["path"])),
        inputs["seeded_accepted_stat"],
    )
    imported = sorted(load_helpers(config, inputs["snapshots"]))
    import torch

    if torch.cuda.is_initialized():
        raise TrainingPhaseError("CPU validation initialized CUDA")
    return {
        "schema": CPU_SCHEMA,
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "arms_verified": 2,
        "total_updates_planned": 2 * UPDATES,
        "unique_source_files_statted": UPDATES,
        "initialized_checkpoint_files_statted": 1,
        "seeded_control_files_statted": 1,
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "imported_helpers": sorted(imported),
        "torch_imported": True,
        "cuda_initialized": False,
        **FLAGS,
    }


def install_signal_handlers() -> dict[signal.Signals, Any]:
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)
    previous = {item: signal.getsignal(item) for item in signals}

    def stop(signum: int, _frame: Any) -> None:
        raise TrainingPhaseError(f"received signal {signum}")

    for item in signals:
        signal.signal(item, stop)
    return previous


def restore_signal_handlers(previous: Mapping[signal.Signals, Any]) -> None:
    signal.setitimer(signal.ITIMER_REAL, 0)
    for item, handler in previous.items():
        signal.signal(item, handler)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.validate_only:
        print(
            json.dumps(validate_only(args.config, args.config_sha256), sort_keys=True)
        )
        return
    previous = install_signal_handlers()
    signal.setitimer(signal.ITIMER_REAL, INNER_TIMEOUT)
    try:
        execute(args.config, args.config_sha256, args.output)
    except BaseException as error:
        target = args.output / "FAILED.json"
        if args.output.is_dir() and not target.exists():
            try:
                write(
                    target,
                    {
                        "schema": "olmo-granite-primary-capacity-paired-training-failed/v1",
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        "traceback": traceback.format_exc(),
                        "config_sha256": args.config_sha256,
                        **FLAGS,
                    },
                )
            except BaseException:
                pass
        raise
    finally:
        restore_signal_handlers(previous)


if __name__ == "__main__":
    main()
