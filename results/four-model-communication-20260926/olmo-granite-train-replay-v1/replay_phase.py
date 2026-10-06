"""Frozen TRAIN-only replay diagnostic for the OLMo2-to-Granite route study."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import traceback
from typing import Any, Mapping

CONFIG_SCHEMA = "olmo-granite-train-replay-config/v1"
RESULT_SCHEMA = "olmo-granite-train-replay-result/v1"
SEED = 2026100222
TIMEOUT = 1800
INNER_TIMEOUT = 1680
DIMENSIONS = {
    "source_layers": 32,
    "source_width": 8192,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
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
LABELS = ("initialized_start", "endpoint")
HELPER_IMPORT_ORDER = (
    "resource_guard",
    "roster_runtime",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "mesh_adapter",
    "transfer_controls",
    "transfer_runtime",
    "selected_layer_training",
    "fit_probe",
)
HELPERS = set(HELPER_IMPORT_ORDER)
TOP_KEYS = {
    "schema", "worker_id", "seed", "base_evaluation_driver",
    "base_evaluation_config", "selection", "training_updates", "manifest",
    "plan", "plan_approval", "code", "cuda", "lock", "output_root",
    "timeout_seconds", "inner_timeout_seconds", "flags",
}
BASE_DRIVER_SHA256 = "85002457ad66e2eeb11470d6a94e6a9395d00e535cfdc9bf3a2bfd97c8888703"
BASE_CONFIG_SHA256 = "1b5a5ee905303a45a867ce5fbdb700604f9adfc10a138dce2deac9f648d4b150"
SELECTOR_SHA256 = "523dc4e4c26f617935171238ea7b9174e7cfae7ee8e7fa421c17e64fdd33fa73"
BUCKETS = ("approximately-256", "approximately-512")
POSITIONS = (16, 48, 80, 112, 144, 176, 208, 240)

INITIALIZATION_REPORT_KEYS = {
    "schema",
    "adapter_manifest",
    "case_ids",
    "declarations",
    "layers",
    "load_precision_evidence",
    "mapping",
    "pre_initialization_adapter",
    "reports",
    "seeded_control_proof",
    "timings",
    *FLAGS,
}
SEEDED_CONTROL_PROOF_KEYS = {
    "schema",
    "adapter_class",
    "dimensions",
    "mapping",
    "seed",
    "state_rows",
    "pre_initialization_state_equal",
    "storage_aliased",
    "original_normalization_preserved",
    *FLAGS,
}


class ReplayPhaseError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
        raise ReplayPhaseError("file binding fields changed")
    p = Path(str(value["path"]))
    if (
        not p.is_absolute()
        or not p.is_file()
        or p.is_symlink()
        or p.stat().st_size != value["bytes"]
        or sha256(p) != value["sha256"]
    ):
        raise ReplayPhaseError(f"bound input changed: {p}")
    return p


def stat_check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise ReplayPhaseError("file binding fields changed")
    p = Path(str(value["path"]))
    if (
        not p.is_absolute()
        or not p.is_file()
        or p.is_symlink()
        or p.stat().st_size != value["bytes"]
    ):
        raise ReplayPhaseError(f"bound file identity changed: {p}")
    return p


def stat_identity(p: Path) -> dict[str, Any]:
    s = p.stat()
    return {
        "path": str(p),
        "bytes": s.st_size,
        "device": s.st_dev,
        "inode": s.st_ino,
        "mtime_ns": s.st_mtime_ns,
    }


def write(path: Path, value: Any) -> dict[str, Any]:
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    return binding(path)


def append(path: Path, value: Any) -> None:
    with path.open("a") as f:
        f.write(
            json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        )
        f.flush()
        os.fsync(f.fileno())


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ReplayPhaseError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_helpers(config: Mapping[str, Any]) -> dict[str, Any]:
    paths = {name: check(config["helpers"][name]) for name in HELPER_IMPORT_ORDER}
    for parent in reversed(list(dict.fromkeys(str(p.parent) for p in paths.values()))):
        if parent not in sys.path:
            sys.path.insert(0, parent)
    modules = {}
    for name in HELPER_IMPORT_ORDER:
        modules[name] = load_module(name, paths[name])
        if Path(str(modules[name].__file__)).resolve() != paths[name].resolve():
            raise ReplayPhaseError(
                f"helper import resolved outside binding: {name}"
            )
    return modules


def prepare_output(output: Path) -> None:
    output.mkdir(parents=False, exist_ok=False)


def _false(record: Mapping[str, Any], label: str) -> None:
    for key, value in FLAGS.items():
        if record.get(key) is not value:
            raise ReplayPhaseError(f"{label} {key} changed")


def _validate_update(
    row: Mapping[str, Any], case: Mapping[str, Any], step: int
) -> dict[str, Any]:
    granite = case["render_checks"]["granite"]
    prefix = granite["prefix_ids"]
    continuation = granite["continuation_ids"]
    target = granite["target_ids"]
    mapped = row.get("mapped_suffix_only_proof")
    teacher = row.get("teacher_full_prefix_proof")
    mapped_trace = row.get("mapped_forward_trace")
    teacher_trace = row.get("teacher_forward_trace")
    if (
        row.get("step") != step
        or row.get("epoch") != 1
        or row.get("case_id") != case["id"]
        or row.get("objective")
        != {"label": "pure_kl", "kl_weight": 1.0, "ce_weight": 0.0,
            "normalized_prefix_cache_mse_weight": 0.0, "weight_sweep": False}
        or row.get("scored_tokens") != 64
        or row.get("optimizer_updates") != 1
        or row.get("source_frozen") is not True
        or row.get("recipient_frozen") is not True
        or row.get("mapped_forward_calls") != 1
        or row.get("teacher_forward_calls") != 1
        or row.get("source_mappings") != 1
        or any(row.get(key) is not value for key, value in FLAGS.items())
        or isinstance(row.get("kl_native_to_mapped"), bool)
        or not isinstance(row.get("kl_native_to_mapped"), (int, float))
        or not math.isfinite(row["kl_native_to_mapped"])
        or row["kl_native_to_mapped"] < -1e-5
        or isinstance(row.get("ce"), bool)
        or not isinstance(row.get("ce"), (int, float))
        or not math.isfinite(row["ce"])
        or row.get("target_ids_sha256") != target["sha256"]
        or not isinstance(mapped, Mapping)
        or not isinstance(teacher, Mapping)
        or not isinstance(mapped_trace, list)
        or len(mapped_trace) != 1
        or not isinstance(teacher_trace, list)
        or len(teacher_trace) != 1
    ):
        raise ReplayPhaseError("selected historical training row changed")
    mapped_ids = mapped.get("consumed_input_ids")
    mapped_targets = mapped.get("target_ids")
    teacher_ids = teacher.get("consumed_input_ids")
    teacher_targets = teacher.get("target_ids")
    if (
        mapped.get("execution_kind") != "cached_suffix"
        or mapped.get("cache_tokens_consumed") != prefix["count"]
        or mapped.get("prefix_tokens") != prefix["count"]
        or mapped.get("input_tokens") != 64
        or mapped.get("scored_tokens") != 64
        or not isinstance(mapped_ids, list)
        or len(mapped_ids) != 64
        or not isinstance(mapped_targets, list)
        or len(mapped_targets) != 64
        or canonical(mapped_ids + [mapped_targets[-1]]) != continuation["sha256"]
        or mapped_ids[1:] != mapped_targets[:-1]
        or canonical(mapped_targets) != target["sha256"]
        or mapped.get("input_ids_sha256") != canonical([mapped_ids])
        or mapped.get("target_ids_sha256") != canonical([mapped_targets])
        or teacher.get("execution_kind") != "native_full"
        or teacher.get("cache_tokens_consumed") != 0
        or teacher.get("prefix_tokens") != prefix["count"]
        or teacher.get("input_tokens") != prefix["count"] + 64
        or teacher.get("scored_tokens") != 64
        or not isinstance(teacher_ids, list)
        or len(teacher_ids) != prefix["count"] + 64
        or not isinstance(teacher_targets, list)
        or teacher_targets != mapped_targets
        or canonical(teacher_ids[: prefix["count"]]) != prefix["sha256"]
        or canonical(teacher_ids[prefix["count"] :] + [teacher_targets[-1]])
        != continuation["sha256"]
        or teacher.get("input_ids_sha256") != canonical([teacher_ids])
        or teacher.get("target_ids_sha256") != canonical([teacher_targets])
    ):
        raise ReplayPhaseError("selected historical proof changed")
    mapped_event = mapped_trace[0]
    teacher_event = teacher_trace[0]
    if (
        mapped_event.get("model_id") != "granite"
        or mapped_event.get("model_artifacts_sha256") != TARGET_ARTIFACT
        or mapped_event.get("purpose") != "pure_kl_coverage_pure_kl_mapped"
        or mapped_event.get("cache_present") is not True
        or mapped_event.get("cache_seq_length") != prefix["count"]
        or mapped_event.get("prefix_tokens_forwarded") != 0
        or mapped_event.get("used_native_prefix") is not False
        or mapped_event.get("input_ids_sha256") != mapped.get("input_ids_sha256")
        or teacher_event.get("model_id") != "granite"
        or teacher_event.get("model_artifacts_sha256") != TARGET_ARTIFACT
        or teacher_event.get("purpose") != "pure_kl_coverage_pure_kl_teacher"
        or teacher_event.get("cache_present") is not False
        or teacher_event.get("cache_seq_length") != 0
        or teacher_event.get("prefix_tokens_forwarded") != prefix["count"]
        or teacher_event.get("used_native_prefix") is not True
        or teacher_event.get("input_ids_sha256") != teacher.get("input_ids_sha256")
    ):
        raise ReplayPhaseError("selected historical trace changed")
    return {
        "original_step": step,
        "kl_native_to_mapped": float(row["kl_native_to_mapped"]),
        "ce": float(row["ce"]),
        "target_ids_sha256": row["target_ids_sha256"],
        "mapped_input_ids_sha256": mapped["input_ids_sha256"],
        "teacher_input_ids_sha256": teacher["input_ids_sha256"],
        "comparison_is_descriptive_only": True,
    }


def _selected_inputs(
    data: Mapping[str, Any], selection: Mapping[str, Any], updates_path: Path,
    base_inputs: Mapping[str, Any]
) -> dict[str, Any]:
    expected_selection_keys = {
        "schema", "source_data_schema", "selection_basis", "runtime_seed",
        "buckets", "bucket_training_cases", "order_quartiles",
        "cases_per_bucket_quartile", "positions_within_each_quartile", "records",
        "records_sha256", "selected_ids", "selected_ids_sha256",
        "wrong_source_plan", "wrong_source_plan_sha256", "cases",
        "dev_or_validation_cases_accessed", "loss_or_metric_outcomes_used_for_selection",
        "selection_adaptive", *FLAGS,
    }
    records = selection.get("records")
    selected_ids = selection.get("selected_ids")
    if (
        set(selection) != expected_selection_keys
        or selection.get("schema") != "olmo-granite-train-replay-selection/v1"
        or selection.get("source_data_schema") != data.get("schema")
        or selection.get("selection_basis") != "original_training_order_only"
        or selection.get("runtime_seed") != SEED
        or selection.get("buckets") != list(BUCKETS)
        or selection.get("bucket_training_cases") != 1024
        or selection.get("order_quartiles") != 4
        or selection.get("cases_per_bucket_quartile") != 8
        or selection.get("positions_within_each_quartile") != list(POSITIONS)
        or selection.get("wrong_source_plan")
        != "cyclic_next_selected_case_within_bucket"
        or selection.get("cases") != 64
        or selection.get("dev_or_validation_cases_accessed") is not False
        or selection.get("loss_or_metric_outcomes_used_for_selection") is not False
        or selection.get("selection_adaptive") is not False
        or any(selection.get(key) is not value for key, value in FLAGS.items())
        or not isinstance(records, list)
        or len(records) != 64
        or selection.get("records_sha256") != canonical(records)
        or not isinstance(selected_ids, list)
        or len(selected_ids) != 64
        or len(set(selected_ids)) != 64
        or selection.get("selected_ids_sha256") != canonical(selected_ids)
        or selection.get("wrong_source_plan_sha256")
        != canonical([{"case_id": r["case_id"], "wrong_source_case_id": r["wrong_source_case_id"]} for r in records])
    ):
        raise ReplayPhaseError("TRAIN replay selection changed")
    training_cases = data.get("training_cases")
    training_order = data.get("training_order")
    if not isinstance(training_cases, list) or len(training_cases) != 2048 or not isinstance(training_order, list) or len(training_order) != 2048:
        raise ReplayPhaseError("accepted TRAIN data changed")
    cases = {row["id"]: row for row in training_cases}
    ordered = [(row["step"], row["case_id"]) for row in training_order]
    expected = []
    for bucket in BUCKETS:
        bucket_order = [(step, case_id) for step, case_id in ordered if cases[case_id]["prefix_bucket"] == bucket]
        if len(bucket_order) != 1024:
            raise ReplayPhaseError("TRAIN bucket inventory changed")
        bucket_selected = []
        for quartile in range(4):
            for position in POSITIONS:
                offset = quartile * 256 + position
                step, case_id = bucket_order[offset - 1]
                case = cases[case_id]
                bucket_selected.append((step, case))
        for index, (step, case) in enumerate(bucket_selected):
            wrong = bucket_selected[(index + 1) % len(bucket_selected)][1]
            expected.append({
                "case_id": case["id"], "article_sha256": case["article_sha256"],
                "prefix_bucket": bucket, "order_quartile": index // 8 + 1,
                "position_within_quartile": POSITIONS[index % 8],
                "quartile_offset": (index // 8) * 256,
                "bucket_order_position": (index // 8) * 256 + POSITIONS[index % 8],
                "original_step": step, "wrong_source_case_id": wrong["id"],
                "wrong_source_article_sha256": wrong["article_sha256"],
            })
    if records != expected or selected_ids != [row["case_id"] for row in expected]:
        raise ReplayPhaseError("TRAIN replay selection algorithm changed")
    rows = [json.loads(line) for line in updates_path.read_bytes().decode("utf8").splitlines() if line]
    if len(rows) != 2048 or any(row.get("step") != index for index, row in enumerate(rows, 1)):
        raise ReplayPhaseError("accepted training updates changed")
    source_by_id = base_inputs["source_by_id"]
    encounters = {}
    donors = {}
    selected_cases = []
    for record in records:
        case = cases[record["case_id"]]
        source = source_by_id.get(case["id"])
        wrong_source = source_by_id.get(record["wrong_source_case_id"])
        if (
            case.get("split") != "train"
            or case.get("study_split") != "training"
            or source is None
            or wrong_source is None
            or source.get("case_id") != case["id"]
            or source.get("article_sha256") != case["article_sha256"]
            or source.get("study_split") != "training"
            or wrong_source.get("study_split") != "training"
            or wrong_source.get("article_sha256") != record["wrong_source_article_sha256"]
            or wrong_source.get("case_id") == case["id"]
            or wrong_source.get("article_sha256") == case["article_sha256"]
        ):
            raise ReplayPhaseError("selected TRAIN source provenance changed")
        step = record["original_step"]
        encounters[case["id"]] = _validate_update(rows[step - 1], case, step)
        donors[case["id"]] = record["wrong_source_case_id"]
        selected_cases.append(case)
    return {
        **base_inputs,
        # Compatibility slot used only by the hash-pinned evaluation helpers. It
        # contains the frozen TRAIN replay cohort; no DEV record is forwarded.
        "dev": selected_cases,
        "donor": donors,
        "selection": selection,
        "selection_records": {row["case_id"]: row for row in records},
        "encounters": encounters,
    }


def validate_config(
    config: Mapping[str, Any], path: Path, claimed: str
) -> dict[str, Any]:
    if set(config) != TOP_KEYS or config.get("schema") != CONFIG_SCHEMA or sha256(path) != claimed:
        raise ReplayPhaseError("config contract or SHA changed")
    if (
        config.get("worker_id") != "h100"
        or config.get("seed") != SEED
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
        or config.get("flags") != FLAGS
        or config.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/olmo-granite-train-replay-v1/attempt-v1"
    ):
        raise ReplayPhaseError("fixed replay contract changed")
    if config.get("cuda") != {
        "device": "cuda:0", "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
        "protected_pid": 68068, "minimum_free_bytes": 50 << 30,
        "allocator_limit_bytes": 44 << 30, "process_ceiling_bytes": 43 << 30,
        "minimum_host_available_bytes": 64 << 30, "process_rss_ceiling_bytes": 64 << 30,
        "disk_reserve_bytes": 30 << 30,
    } or config.get("lock") != {
        "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
        "device": 64769, "inode": 30718008,
    }:
        raise ReplayPhaseError("resource contract changed")
    if set(config.get("code", {})) != {"driver", "launcher"}:
        raise ReplayPhaseError("code inventory changed")
    for record in (
        config["base_evaluation_driver"], config["base_evaluation_config"],
        config["selection"], config["training_updates"], config["manifest"],
        config["plan"], config["plan_approval"], *config["code"].values(),
    ):
        check(record)
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise ReplayPhaseError("active replay driver is not bound")
    if (
        config["base_evaluation_driver"].get("sha256") != BASE_DRIVER_SHA256
        or config["base_evaluation_config"].get("sha256") != BASE_CONFIG_SHA256
    ):
        raise ReplayPhaseError("accepted evaluation driver changed")
    base_path = check(config["base_evaluation_driver"])
    base = load_module("accepted_olmo_granite_evaluation", base_path)
    base_config_path = check(config["base_evaluation_config"])
    base_config = json.loads(base_config_path.read_text())
    base_inputs = base.validate_config(
        base_config, base_config_path, config["base_evaluation_config"]["sha256"]
    )
    if (
        base_config.get("seed") != SEED
        or base_config.get("cuda") != config["cuda"]
        or base_config.get("lock") != config["lock"]
        or any(
            base_config.get("manifest", {}).get(key) != config["manifest"].get(key)
            for key in ("bytes", "sha256")
        )
    ):
        raise ReplayPhaseError("accepted runtime contract changed")
    selection = json.loads(check(config["selection"]).read_text())
    plan_approval = json.loads(check(config["plan_approval"]).read_text())
    if (
        set(plan_approval)
        != {
            "schema", "verdict", "approved", "plan_sha256", "selection_sha256",
            "source_selector_sha256", *FLAGS,
        }
        or plan_approval.get("schema")
        != "olmo-granite-train-replay-plan-approval/v1"
        or plan_approval.get("verdict") != "APPROVE_FROZEN_TRAIN_REPLAY_PLAN"
        or plan_approval.get("approved") is not True
        or plan_approval.get("plan_sha256") != config["plan"]["sha256"]
        or plan_approval.get("selection_sha256") != config["selection"]["sha256"]
        or plan_approval.get("source_selector_sha256") != SELECTOR_SHA256
        or any(plan_approval.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ReplayPhaseError("replay plan approval changed")
    training_physical = json.loads(check(base_config["training_physical_closure"]).read_text())
    physical_files = training_physical.get("files")
    if not isinstance(physical_files, Mapping):
        raise ReplayPhaseError("accepted training physical closure changed")
    matching_updates = [
        value for key, value in physical_files.items()
        if key.endswith("/training/updates.jsonl")
    ]
    if len(matching_updates) != 1 or any(
        matching_updates[0].get(key) != config["training_updates"].get(key)
        for key in ("bytes", "sha256")
    ):
        raise ReplayPhaseError("accepted training updates binding changed")
    inputs = _selected_inputs(
        base_inputs["data"], selection, check(config["training_updates"]), base_inputs
    )
    return {"base": base, "base_config": base_config, "inputs": inputs}

def load_source(record: Mapping[str, Any], torch: Any) -> Mapping[str, Any]:
    p = stat_check(record["file"])
    if stat_identity(p) != record.get("stat_identity"):
        raise ReplayPhaseError("source stat identity changed")
    payload = torch.load(p, map_location="cpu", weights_only=True)
    expected = (
        None
        if record.get("provenance") == "accepted_fit_reuse"
        else "olmo-granite-route-source-capture/v1"
    )
    source = payload.get("source")
    if (
        payload.get("schema") != expected
        or payload.get("case_id") != record.get("case_id")
        or payload.get("source_geometry") != record.get("source_geometry")
        or payload.get("article_sha256") != record.get("article_sha256")
        or canonical(payload.get("prefix_ids")) != record.get("prefix_ids_sha256")
        or getattr(source, "ndim", None) != 3
        or list(source.shape) != record.get("shape")
        or str(source.dtype) != record.get("dtype")
        or source.requires_grad
        or not bool(torch.isfinite(source).all())
    ):
        raise ReplayPhaseError("source payload changed")
    return payload


def same_manifest_after_cpu_to_cuda(
    expected: Mapping[str, Any], observed: Mapping[str, Any]
) -> bool:
    manifest_keys = {"tensor_count", "finite", "tensors", "manifest_sha256"}
    tensor_keys = {
        "name",
        "shape",
        "count",
        "dtype",
        "device",
        "native_sha256",
        "finite",
    }
    if set(expected) != manifest_keys or set(observed) != manifest_keys:
        return False
    expected_count = expected.get("tensor_count")
    observed_count = observed.get("tensor_count")
    if (
        isinstance(expected_count, bool)
        or not isinstance(expected_count, int)
        or isinstance(observed_count, bool)
        or not isinstance(observed_count, int)
    ):
        return False
    expected_core = {key: expected[key] for key in manifest_keys - {"manifest_sha256"}}
    observed_core = {key: observed[key] for key in manifest_keys - {"manifest_sha256"}}
    if (
        expected.get("manifest_sha256") != canonical(expected_core)
        or observed.get("manifest_sha256") != canonical(observed_core)
        or expected_count != observed_count
        or expected.get("finite") is not True
        or observed.get("finite") is not True
        or not isinstance(expected.get("tensors"), list)
        or not isinstance(observed.get("tensors"), list)
        or len(expected["tensors"]) != expected_count
        or len(observed["tensors"]) != observed_count
    ):
        return False
    for expected_row, observed_row in zip(
        expected["tensors"], observed["tensors"], strict=True
    ):
        if (
            not isinstance(expected_row, Mapping)
            or not isinstance(observed_row, Mapping)
            or set(expected_row) != tensor_keys
            or set(observed_row) != tensor_keys
            or expected_row.get("device") != "cpu"
            or observed_row.get("device") != "cuda"
            or {key: expected_row[key] for key in tensor_keys - {"device"}}
            != {key: observed_row[key] for key in tensor_keys - {"device"}}
        ):
            return False
    return True


def load_adapter(
    config: Mapping[str, Any],
    label: str,
    mods: Mapping[str, Any],
    torch: Any,
    roster: Any,
) -> Any:
    key, metadata_key = {
        "initialized_start": (
            "initialized_checkpoint",
            "initialized_checkpoint_metadata",
        ),
        "endpoint": ("endpoint_checkpoint", "endpoint_checkpoint_metadata"),
        "seeded_untrained": (
            "seeded_untrained_checkpoint",
            "seeded_untrained_metadata",
        ),
    }[label]
    adapter_class = mods["selected_layer_training"].mapped_adapter_class(
        mods["mesh_adapter"].PositionAwareAdapter, "normalized_depth", torch
    )
    adapter = adapter_class(**DIMENSIONS).to(device="cpu", dtype=torch.float32)
    payload = torch.load(stat_check(config[key]), map_location="cpu", weights_only=True)
    wanted = {
        "initialized_start": ("initialized-start", 0),
        "endpoint": ("endpoint-02048", 2048),
        "seeded_untrained": ("seeded-untrained", 0),
    }[label]
    if (
        payload.get("label") != wanted[0]
        or payload.get("step") != wanted[1]
        or payload.get("dimensions") != DIMENSIONS
        or payload.get("mapping") != "normalized_depth"
        or payload.get("seed") != SEED
        or not isinstance(payload.get("state_dict"), Mapping)
    ):
        raise ReplayPhaseError(f"{label} checkpoint payload changed")
    adapter.load_state_dict(payload["state_dict"], strict=True)
    adapter.to("cuda:0", dtype=torch.float32).eval().requires_grad_(False)
    expected = config[metadata_key]
    metadata = json.loads(check(expected).read_text())
    observed_manifest = mods["fit_probe"]._manifest(torch, roster, adapter)
    manifest_matches = (
        same_manifest_after_cpu_to_cuda(
            metadata["adapter_manifest"], observed_manifest
        )
        if label == "seeded_untrained"
        else observed_manifest == metadata["adapter_manifest"]
    )
    if not manifest_matches:
        raise ReplayPhaseError(f"{label} adapter manifest changed")
    return adapter


def native_references(
    config: Mapping[str, Any],
    inputs: Mapping[str, Any],
    runtime: Any,
    out: Path,
    mods: Mapping[str, Any],
    torch: Any,
    resources: Path,
) -> dict[str, Any]:
    refs = {}
    written = 0
    for index, case in enumerate(inputs["dev"]):
        rendered = mods["fit_probe"]._render(runtime, case, mods["mesh_rendering"])
        logits = None
        cpu = None
        try:
            logits = mods["transfer_runtime"].continuation_logits(
                runtime, rendered, purpose="frozen_native_full"
            )
            proof = mods["continuation_scoring"].validate_execution(
                runtime.trace,
                len(rendered["prefix_ids"]),
                rendered["continuation_ids"],
                execution_kind="native_full",
                prefix_ids=rendered["prefix_ids"],
                model_id="granite",
                purpose="frozen_native_full",
            )
            cpu = logits.detach().float().cpu()
            if (
                cpu.ndim != 3
                or list(cpu.shape[:2]) != [1, 64]
                or int(cpu.shape[2]) != 49159
                or int(runtime.model.config.vocab_size) != 49159
                or not bool(torch.isfinite(cpu).all())
                or len(rendered["target_ids"]) != 64
            ):
                raise ReplayPhaseError("native reference logits changed")
            estimated = int(cpu.numel() * cpu.element_size()) + (2 << 20)
            if (
                written + estimated
                > config["tensor_budget"]["native_reference_bytes_maximum"]
                or shutil.disk_usage(out).free
                < estimated + config["tensor_budget"]["disk_reserve_bytes"]
            ):
                raise ReplayPhaseError("native reference tensor budget changed")
            path = out / f"{index:02d}.pt"
            with path.open("xb") as stream:
                torch.save(
                    {
                        "schema": "olmo-granite-train-replay-native-reference/v1",
                        "case_id": case["id"],
                        "article_sha256": case["article_sha256"],
                        "logits": cpu,
                        "target_ids": rendered["target_ids"],
                        "trace": list(runtime.trace),
                        "execution_proof": proof,
                    },
                    stream,
                )
            file = binding(path)
            written += file["bytes"]
            refs[case["id"]] = {
                "file": file,
                "logits": cpu,
                "target_ids_sha256": canonical(rendered["target_ids"]),
                "trace": list(runtime.trace),
                "execution_proof": proof,
                "shape": list(cpu.shape),
                "dtype": str(cpu.dtype),
            }
            append(
                resources,
                mods["fit_probe"].resource_row(
                    config,
                    mods["resource_guard"],
                    torch,
                    f"native-reference-{index + 1}",
                ),
            )
        finally:
            logits = cpu = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    if written > config["tensor_budget"]["native_reference_bytes_maximum"]:
        raise ReplayPhaseError("native reference bytes changed")
    manifest = {
        "schema": "olmo-granite-train-replay-native-reference-manifest/v1",
        "records": [
            {
                "case_id": case["id"],
                **{x: y for x, y in refs[case["id"]].items() if x != "logits"},
            }
            for case in inputs["dev"]
        ],
        "files": 64,
        "bytes": written,
        **FLAGS,
    }
    manifest_binding = write(out / "references.json", manifest)
    freeze = write(
        out / "NATIVE-REFERENCES-FROZEN.json",
        {
            "schema": "olmo-granite-train-replay-native-references-frozen/v1",
            "manifest": manifest_binding,
            "cases": 64,
            "bytes": written,
            "train_replay_observed": False,
            "dev_or_validation_observed": False,
            **FLAGS,
        },
    )
    return {"rows": refs, "manifest": manifest_binding, "freeze": freeze}


def normalized_row(
    raw: Mapping[str, Any], bucket: str, selection: Mapping[str, Any],
    encounter: Mapping[str, Any]
) -> dict[str, Any]:
    native = raw["arms"]["native_cached"]
    parity = native["parity"]
    native_metrics = native["metrics"]
    if (
        parity.get("passed") is not True
        or abs(parity.get("kl", float("inf"))) > 1e-5
        or abs(parity.get("nll_delta", float("inf"))) > 1e-4
        or parity.get("argmax_matches") != 64
    ):
        raise ReplayPhaseError("native parity changed")
    arms = {
        "native_cached": {
            "kl": native_metrics["kl_native_to_arm"],
            "nll_delta": native_metrics["nll_delta"],
            "evidence": {
                key: value
                for key, value in native.items()
                if key not in {"metrics", "parity"}
            },
        }
    }
    for name in (
        "mapped_correct_source",
        "physical_source_zero",
        "within_bucket_wrong_source",
        "seeded_untrained",
    ):
        item = raw["arms"][name]
        metrics = item["metrics"]
        kl = metrics["kl_native_to_arm"]
        nll = metrics["nll_delta"]
        if (
            isinstance(kl, bool)
            or isinstance(nll, bool)
            or not isinstance(kl, (int, float))
            or not isinstance(nll, (int, float))
            or not math.isfinite(kl)
            or not math.isfinite(nll)
            or kl < -1e-5
        ):
            raise ReplayPhaseError("evaluation metric changed")
        arms[name] = {
            "kl": kl,
            "nll_delta": nll,
            "evidence": {k: v for k, v in item.items() if k != "metrics"},
        }
    return {
        "schema": "olmo-granite-train-replay-measurement/v1",
        "case_id": raw["case_id"],
        "article_sha256": raw["article_sha256"],
        "bucket": bucket,
        "parity": parity,
        "arms": arms,
        "scope": "training_replay",
        "selection": dict(selection),
        "original_encounter": dict(encounter),
        "comparison_is_descriptive_only": True,
        **FLAGS,
    }


def evaluate_candidate(
    label: str,
    adapter: Any,
    untrained: Any,
    runtime: Any,
    config: Mapping[str, Any],
    inputs: Mapping[str, Any],
    refs: Mapping[str, Any],
    out: Path,
    mods: Mapping[str, Any],
    torch: Any,
    resources: Path,
    roster: Any,
) -> dict[str, Any]:
    rows = []
    path = out / f"{label}-measurements.jsonl"
    started = time.perf_counter()
    before = mods["fit_probe"]._manifest(torch, roster, adapter)
    before_binding = write(out / f"{label}-adapter-before.json", before)
    for index, case in enumerate(inputs["dev"]):
        correct = wrong = None
        try:
            correct = load_source(inputs["source_by_id"][case["id"]], torch)
            wrong_id = inputs["donor"][case["id"]]
            wrong = load_source(inputs["source_by_id"][wrong_id], torch)
            raw = mods["fit_probe"]._measure(
                runtime,
                case,
                {"cases": inputs["dev"]},
                {},
                {case["id"]: correct, wrong_id: wrong},
                refs,
                adapter,
                untrained,
                wrong_id,
                config,
                mods,
                torch,
            )
            row = normalized_row(
                raw,
                case["prefix_bucket"],
                inputs["selection_records"][case["id"]],
                inputs["encounters"][case["id"]],
            )
            append(path, row)
            rows.append(row)
            append(
                resources,
                mods["fit_probe"].resource_row(
                    config, mods["resource_guard"], torch,
                    f"replay-{label}-{index + 1}"
                ),
            )
        finally:
            correct = wrong = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    after = mods["fit_probe"]._manifest(torch, roster, adapter)
    if after != before:
        raise ReplayPhaseError(f"{label} adapter changed during evaluation")
    after_binding = write(out / f"{label}-adapter-after.json", after)
    return {
        "label": label,
        "rows": 64,
        "measurements": binding(path),
        "adapter_before": before_binding,
        "adapter_after": after_binding,
        "adapter_frozen": True,
        "evaluation_seconds": time.perf_counter() - started,
        "case_ids": [r["case_id"] for r in rows],
        **FLAGS,
    }


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    validated = validate_config(config, config_path, claimed)
    base = validated["base"]
    base_config = validated["base_config"]
    inputs = validated["inputs"]
    prepare_output(output)
    run = output
    write(
        run / "RUN.json",
        {
            "schema": "olmo-granite-train-replay-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "h100",
        },
    )
    mods = base.load_helpers(base_config)
    guard = mods["resource_guard"]
    write(
        run / "admission.json",
        {
            "schema": "olmo-granite-train-replay-admission/v1",
            **guard.resources(dict(base_config), admission=True),
        },
    )
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise ReplayPhaseError("CUDA environment changed")
    import torch
    import transformers

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.set_device(0)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        config["cuda"]["allocator_limit_bytes"] / total, 0
    )
    write(
        run / "runtime-controls.json",
        {
            "schema": "olmo-granite-train-replay-runtime-controls/v1",
            "seed": SEED,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            **FLAGS,
        },
    )
    resources = run / "resources.jsonl"
    native_dir = run / "native"
    native_dir.mkdir()
    replay = run / "replay"
    replay.mkdir()
    encounters_path = run / "original-encounters.jsonl"
    for case in inputs["dev"]:
        append(
            encounters_path,
            {
                "schema": "olmo-granite-train-replay-original-encounter/v1",
                "case_id": case["id"],
                "selection": inputs["selection_records"][case["id"]],
                **inputs["encounters"][case["id"]],
                **FLAGS,
            },
        )
    runtime = adapter = untrained = None
    primary = None
    checkpoint_before = {
        name: stat_identity(stat_check(base_config[name]))
        for name in (
            "initialized_checkpoint",
            "endpoint_checkpoint",
            "seeded_untrained_checkpoint",
        )
    }
    try:
        roster = mods["roster_runtime"]
        manifest = json.loads(check(base_config["manifest"]).read_text())
        runtime = mods["selected_layer_training"].build_bf16_runtime(
            manifest["models"]["granite"],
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
            raise ReplayPhaseError("Granite identity changed")
        model_before = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        if model_before != inputs["accepted_model_manifest"]:
            raise ReplayPhaseError("accepted Granite model manifest changed")
        write(run / "model-before.json", model_before)
        append(
            resources,
            mods["fit_probe"].resource_row(
                base_config, guard, torch, "target-model-loaded"
            ),
        )
        native = native_references(
            base_config, inputs, runtime, native_dir, mods, torch, resources
        )
        append(
            resources,
            mods["fit_probe"].resource_row(
                base_config, guard, torch, "native-references-frozen"
            ),
        )
        untrained = load_adapter(base_config, "seeded_untrained", mods, torch, roster)
        untrained_before = mods["fit_probe"]._manifest(torch, roster, untrained)
        untrained_before_binding = write(
            replay / "seeded-untrained-before.json", untrained_before
        )
        results = {}
        for label in LABELS:
            adapter = load_adapter(base_config, label, mods, torch, roster)
            append(
                resources,
                mods["fit_probe"].resource_row(
                    base_config, guard, torch, f"replay-{label}-loaded"
                ),
            )
            results[label] = evaluate_candidate(
                label,
                adapter,
                untrained,
                runtime,
                base_config,
                inputs,
                native["rows"],
                replay,
                mods,
                torch,
                resources,
                roster,
            )
            adapter.to("cpu")
            adapter = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            append(
                resources,
                mods["fit_probe"].resource_row(
                    base_config, guard, torch, f"replay-{label}-complete"
                ),
            )
        untrained_after = mods["fit_probe"]._manifest(torch, roster, untrained)
        if untrained_after != untrained_before:
            raise ReplayPhaseError(
                "seeded-untrained control changed during evaluation"
            )
        untrained_after_binding = write(
            replay / "seeded-untrained-after.json", untrained_after
        )
        model_after = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        write(run / "model-after.json", model_after)
        if model_before != model_after:
            raise ReplayPhaseError("Granite model changed")
        append(
            resources,
            mods["fit_probe"].resource_row(base_config, guard, torch, "completed"),
        )
        untrained.to("cpu")
        untrained = None
        gc.collect()
        cleanup = mods["fit_probe"]._cleanup(
            torch, roster, runtime, run / "cleanup.json"
        )
        runtime = None
        checkpoint_after = {
            name: stat_identity(stat_check(base_config[name])) for name in checkpoint_before
        }
        if checkpoint_after != checkpoint_before:
            raise ReplayPhaseError("checkpoint identity changed during evaluation")
        checkpoint_identities = write(
            run / "checkpoint-identities.json",
            {
                "schema": "olmo-granite-train-replay-checkpoint-identities/v1",
                "before": checkpoint_before,
                "after": checkpoint_after,
                "unchanged": True,
                **FLAGS,
            },
        )
        inventory = write(
            run / "tensor-inventory.json",
            {
                "schema": "olmo-granite-train-replay-tensor-inventory/v1",
                "records": [
                    {"case_id": case["id"], "file": native["rows"][case["id"]]["file"]}
                    for case in inputs["dev"]
                ],
                "files": 64,
                "bytes": sum(row["file"]["bytes"] for row in native["rows"].values()),
                **FLAGS,
            },
        )
        result = {
            "schema": RESULT_SCHEMA,
            "config_sha256": claimed,
            "native_references": native["manifest"],
            "native_references_frozen": native["freeze"],
            "tensor_inventory": inventory,
            "checkpoint_identities": checkpoint_identities,
            "seeded_untrained_before": untrained_before_binding,
            "seeded_untrained_after": untrained_after_binding,
            "seeded_untrained_frozen": True,
            "replays": results,
            "selection": config["selection"],
            "training_updates": config["training_updates"],
            "base_evaluation_driver": config["base_evaluation_driver"],
            "base_evaluation_config": config["base_evaluation_config"],
            "original_encounters": binding(encounters_path),
            "resources": binding(resources),
            "model_before": binding(run / "model-before.json"),
            "model_after": binding(run / "model-after.json"),
            "cleanup": binding(run / "cleanup.json"),
            "strict_zero": cleanup["strict_zero"],
            "replay_rows": 128,
            "replay_cases": 64,
            "training_performed": False,
            "train_replay_performed": True,
            "dev_evaluation_performed": False,
            "original_encounter_comparison_descriptive_only": True,
            "classification": "TRAIN_REPLAY_COMPLETE_UNQUALIFIED",
            **FLAGS,
        }
        rb = write(run / "result.json", result)
        write(
            run / "WORK-COMPLETE.json",
            {
                "schema": "olmo-granite-train-replay-work-complete/v1",
                "pid": os.getpid(),
                "completed_unix": time.time(),
                "config_sha256": claimed,
                "result": rb,
                "flags": FLAGS,
            },
        )
        return result
    except BaseException as error:
        primary = error
        try:
            write(
                run / "primary-error.json",
                {
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "traceback": traceback.format_exc(),
                    **FLAGS,
                },
            )
        except BaseException:
            pass
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        for value in (adapter, untrained):
            if value is not None:
                try:
                    value.to("cpu")
                except BaseException:
                    pass
        adapter = untrained = None
        gc.collect()
        if runtime is not None:
            try:
                mods["fit_probe"]._cleanup(
                    torch,
                    mods["roster_runtime"],
                    runtime,
                    run / "cleanup-error-state.json",
                )
            except BaseException as cleanup_error:
                try:
                    write(
                        run / "cleanup-error.json",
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


def validate_only(config_path: Path, claimed: str) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    validated = validate_config(config, config_path, claimed)
    imported = sorted(validated["base"].load_helpers(validated["base_config"]))
    import torch

    if torch.cuda.is_initialized():
        raise ReplayPhaseError("CPU validation initialized CUDA")
    return {
        "schema": "olmo-granite-train-replay-cpu-validation/v1",
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "imported_helpers": imported,
        "torch_imported": True,
        "cuda_initialized": False,
        **FLAGS,
    }


def install_signal_handlers() -> dict[signal.Signals, Any]:
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)
    previous = {x: signal.getsignal(x) for x in signals}

    def stop(signum: int, _frame: Any) -> None:
        raise ReplayPhaseError(f"received signal {signum}")

    for item in signals:
        signal.signal(item, stop)
    return previous


def restore_signal_handlers(previous: Mapping[signal.Signals, Any]) -> None:
    signal.setitimer(signal.ITIMER_REAL, 0)
    for item, handler in previous.items():
        signal.signal(item, handler)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--config-sha256", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--validate-only", action="store_true")
    a = p.parse_args()
    if a.validate_only:
        print(json.dumps(validate_only(a.config, a.config_sha256), sort_keys=True))
        return
    previous = install_signal_handlers()
    signal.setitimer(signal.ITIMER_REAL, INNER_TIMEOUT)
    try:
        execute(a.config, a.config_sha256, a.output)
    except BaseException as error:
        if a.output.is_dir() and not (a.output / "FAILED.json").exists():
            try:
                write(
                    a.output / "FAILED.json",
                    {
                        "schema": "olmo-granite-train-replay-failed/v1",
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        "traceback": traceback.format_exc(),
                        "config_sha256": a.config_sha256,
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
