#!/usr/bin/env python3
"""Collect metadata-only TRAIN calibration evidence without hashing tensors."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import time
from typing import Any, Mapping, Sequence


HERE = Path(__file__).resolve().parent
ROOT = HERE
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
ALGORITHM = {
    "fit_documents": 32,
    "selection_documents": 32,
    "outer_documents": 64,
    "samples_per_document": 8,
    "regular_positions": 128,
    "position_indices": [7, 23, 39, 55, 71, 87, 103, 119],
    "ridge_fraction": 0.01,
    "mapping": "monotone_maximum_sum",
    "forced_endpoints": False,
    "tie_break": "lowest_source_index",
    "selection_normalization": "fit32_only",
    "outer_refit_normalization": "fit_plus_selection64_only",
}
CUDA = {
    "allocator_limit_bytes": 44 << 30,
    "device": "cuda:0",
    "disk_reserve_bytes": 30 << 30,
    "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
    "minimum_free_bytes": 50 << 30,
    "minimum_host_available_bytes": 64 << 30,
    "process_ceiling_bytes": 43 << 30,
    "process_rss_ceiling_bytes": 64 << 30,
    "protected_pid": 68068,
}
LOCK = {
    "device": 64769,
    "inode": 30718008,
    "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
}
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "helpers",
    "code",
    "calibration_data",
    "cases",
    "source_manifest",
    "training_physical_closure",
    "manifest",
    "plan",
    "prospective_inputs",
    "prospective_approval",
    "preparer",
    "target_snapshot",
    "accepted_target_model_manifest",
    "algorithm",
    "cuda",
    "lock",
    "output_root",
    "timeout_seconds",
    "inner_timeout_seconds",
    "tensor_budget",
    "flags",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def binding(path: Path) -> dict[str, Any]:
    if path.suffix == ".pt" or path.is_symlink() or not path.is_file():
        raise ValueError("metadata binding requires a regular non-tensor file")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def stat_identity(path: Path) -> dict[str, Any]:
    observed = path.lstat()
    if path.is_symlink() or not stat.S_ISREG(observed.st_mode):
        raise ValueError("historical tensor is not a regular file")
    return {
        "path": str(path),
        "bytes": observed.st_size,
        "device": observed.st_dev,
        "inode": observed.st_ino,
        "mtime_ns": observed.st_mtime_ns,
    }


def read(path: Path) -> dict[str, Any]:
    if path.suffix == ".pt" or path.is_symlink() or not path.is_file():
        raise ValueError("metadata input changed")
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError("metadata object changed")
    return value


def json_lines(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("JSONL row changed")
    return rows


def false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError(f"{label} flags changed")


def same_content(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and type(left.get("bytes")) is int
        and left.get("bytes") == right.get("bytes")
        and isinstance(left.get("sha256"), str)
        and len(left["sha256"]) == 64
        and left.get("sha256") == right.get("sha256")
    )


def verify_binding(value: Any, label: str) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise ValueError(f"{label} binding fields changed")
    path = Path(str(value["path"]))
    if (
        not path.is_absolute()
        or path.suffix == ".pt"
        or path.is_symlink()
        or not path.is_file()
        or type(value["bytes"]) is not int
        or path.stat().st_size != value["bytes"]
        or not isinstance(value["sha256"], str)
        or len(value["sha256"]) != 64
        or sha256(path) != value["sha256"]
    ):
        raise ValueError(f"{label} binding changed")
    return path


def finite_tree(value: Any) -> bool:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(finite_tree(item) for item in value)
    if isinstance(value, Mapping):
        return all(finite_tree(item) for item in value.values())
    return False


def _matrix(value: Any, rows: int, columns: int) -> bool:
    return (
        isinstance(value, list)
        and len(value) == rows
        and all(
            isinstance(row, list)
            and len(row) == columns
            and all(
                not isinstance(item, bool)
                and isinstance(item, (int, float))
                and math.isfinite(item)
                for item in row
            )
            for row in value
        )
    )


def monotone_path(matrix: Sequence[Sequence[float]]) -> list[int]:
    if len(matrix) != 32 or any(len(row) != 40 for row in matrix):
        raise ValueError("selection score matrix geometry changed")
    states: list[tuple[float, tuple[int, ...]]] = [
        (float(matrix[source][0]), (source,)) for source in range(32)
    ]
    for target in range(1, 40):
        updated: list[tuple[float, tuple[int, ...]]] = []
        for source in range(32):
            candidates = [
                (score + float(matrix[source][target]), path + (source,))
                for score, path in states[: source + 1]
            ]
            best = max(score for score, _path in candidates)
            updated.append((best, min(path for score, path in candidates if score == best)))
        states = updated
    best = max(score for score, _path in states)
    return list(min(path for score, path in states if score == best))


def _mapping(value: Any, strategy: str, documents: int) -> list[int]:
    if not isinstance(value, Mapping):
        raise ValueError("mapping record changed")
    selected = value.get("source_by_target")
    if (
        set(value)
        != {"source_by_target", "strategy", "source_layers", "target_layers", "train_documents"}
        or value.get("strategy") != strategy
        or value.get("source_layers") != 32
        or value.get("target_layers") != 40
        or value.get("train_documents") != documents
        or not isinstance(selected, list)
        or len(selected) != 40
        or any(type(index) is not int or not 0 <= index < 32 for index in selected)
        or any(left > right for left, right in zip(selected, selected[1:]))
    ):
        raise ValueError("mapping record changed")
    return selected


def _probe(value: Any, *, fit_samples: int, documents: int) -> None:
    expected_keys = {
        "k_r2", "v_r2", "anchor_k_r2", "anchor_v_r2", "lambdas",
        "anchor_lambda", "fit_samples", "eval_samples", "regularization_fraction",
        "pooled_k_r2", "pooled_v_r2", "pooled_anchor_k_r2",
        "pooled_anchor_v_r2", "document_k_r2", "document_v_r2",
        "document_anchor_k_r2", "document_anchor_v_r2", "documents",
        "samples_per_document",
    }
    if not isinstance(value, Mapping) or set(value) != expected_keys or not finite_tree(value):
        raise ValueError("ridge probe changed")
    matrices = ("k_r2", "v_r2", "pooled_k_r2", "pooled_v_r2")
    anchors = (
        "anchor_k_r2", "anchor_v_r2", "pooled_anchor_k_r2", "pooled_anchor_v_r2"
    )
    document_matrices = ("document_k_r2", "document_v_r2")
    document_anchors = ("document_anchor_k_r2", "document_anchor_v_r2")
    if (
        value.get("fit_samples") != fit_samples
        or value.get("eval_samples") != documents * 8
        or value.get("documents") != documents
        or value.get("samples_per_document") != 8
        or value.get("regularization_fraction") != 0.01
        or not all(_matrix(value.get(name), 32, 40) for name in matrices)
        or not all(_matrix([value.get(name)], 1, 40) for name in anchors)
        or not all(
            isinstance(value.get(name), list)
            and len(value[name]) == documents
            and all(_matrix([row], 1, 40) for row in value[name])
            for name in document_anchors
        )
        or not all(
            isinstance(value.get(name), list)
            and len(value[name]) == documents
            and all(_matrix(row, 32, 40) for row in value[name])
            for name in document_matrices
        )
        or not isinstance(value.get("lambdas"), list)
        or len(value["lambdas"]) != 32
        or any(
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(item)
            for item in value["lambdas"]
        )
        or isinstance(value.get("anchor_lambda"), bool)
        or not isinstance(value.get("anchor_lambda"), (int, float))
        or not math.isfinite(value["anchor_lambda"])
    ):
        raise ValueError("ridge probe geometry changed")


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _close(left: Any, right: Any, *, tolerance: float = 1e-12) -> bool:
    return (
        not isinstance(left, bool)
        and not isinstance(right, bool)
        and isinstance(left, (int, float))
        and isinstance(right, (int, float))
        and math.isfinite(left)
        and math.isfinite(right)
        and abs(left - right) <= tolerance
    )


def validate_result_contract(
    result: Mapping[str, Any], frozen: Mapping[str, Any], data: Mapping[str, Any]
) -> None:
    result_keys = {
        "mapping", "normalized_depth", "selection_score_matrix", "outer_probe",
        "comparisons", "schema", "config_sha256", "frozen_mapping", "cases",
        "inputs", "code", "target_prefix_forwards", "suffix_forwards",
        "tensor_files_created", "feature_evidence", "features_destroyed",
        "training_performed", "dev_evaluation_performed", *FLAGS,
    }
    frozen_keys = {
        "schema", "mapping", "normalized_depth", "fit_case_ids",
        "selection_case_ids", "source_stat_identities", "case_ids_sha256",
        "algorithm", "outer_cases_opened", "selection_probe", *FLAGS,
    }
    if set(result) != result_keys or set(frozen) != frozen_keys:
        raise ValueError("calibration result fields changed")
    false_flags(result, "result")
    false_flags(frozen, "frozen mapping")
    records = data.get("records")
    if not isinstance(records, list) or len(records) != 128 or not all(
        isinstance(row, Mapping) for row in records
    ):
        raise ValueError("calibration data inventory changed")
    ids = [row.get("case_id") for row in records]
    if len(set(ids)) != 128 or any(not isinstance(case_id, str) for case_id in ids):
        raise ValueError("calibration case identity changed")
    fit_ids = [row["case_id"] for row in records if row.get("calibration_split") == "fit"]
    selection_ids = [
        row["case_id"] for row in records if row.get("calibration_split") == "selection"
    ]
    outer_ids = [
        row["case_id"]
        for row in records
        if row.get("calibration_split") == "outer_diagnostic"
    ]
    primary = _mapping(result.get("mapping"), "monotone_maximum_sum", 32)
    baseline = _mapping(result.get("normalized_depth"), "normalized_depth", 0)
    if (
        result.get("schema") != "olmo-granite-selected-layer-calibration-result/v1"
        or not isinstance(result.get("config_sha256"), str)
        or len(result["config_sha256"]) != 64
        or result.get("cases") != 128
        or result.get("target_prefix_forwards") != 128
        or result.get("suffix_forwards") != 0
        or result.get("tensor_files_created") != 0
        or result.get("training_performed") is not False
        or result.get("dev_evaluation_performed") is not False
        or frozen.get("schema") != "olmo-granite-selected-layer-frozen-mapping/v1"
        or frozen.get("mapping") != result.get("mapping")
        or frozen.get("normalized_depth") != result.get("normalized_depth")
        or frozen.get("fit_case_ids") != fit_ids
        or frozen.get("selection_case_ids") != selection_ids
        or frozen.get("source_stat_identities")
        != [row.get("source_stat_identity") for row in records]
        or frozen.get("case_ids_sha256") != _canonical(ids)
        or frozen.get("algorithm") != ALGORITHM
        or frozen.get("outer_cases_opened") is not False
        or len(fit_ids) != 32
        or len(selection_ids) != 32
        or len(outer_ids) != 64
    ):
        raise ValueError("calibration chronology or result changed")
    selection = frozen.get("selection_probe")
    outer = result.get("outer_probe")
    _probe(selection, fit_samples=256, documents=32)
    _probe(outer, fit_samples=512, documents=64)
    score = result.get("selection_score_matrix")
    if not _matrix(score, 32, 40):
        raise ValueError("selection score matrix changed")
    assert isinstance(selection, Mapping) and isinstance(score, list)
    for source in range(32):
        for target in range(40):
            expected = (
                (selection["k_r2"][source][target] + selection["v_r2"][source][target])
                / 2
                - (selection["anchor_k_r2"][target] + selection["anchor_v_r2"][target])
                / 2
            )
            if not _close(score[source][target], expected):
                raise ValueError("selection score derivation changed")
    if primary != monotone_path(score):
        raise ValueError("monotone dynamic-programming replay changed")
    expected_baseline = [round(target * 31 / 39) for target in range(40)]
    if baseline != expected_baseline:
        raise ValueError("normalized-depth baseline changed")
    comparisons = result.get("comparisons")
    if not isinstance(comparisons, Mapping) or set(comparisons) != {
        "primary_monotone", "normalized_depth"
    }:
        raise ValueError("outer comparison inventory changed")
    assert isinstance(outer, Mapping)
    for name, selected in (("primary_monotone", primary), ("normalized_depth", baseline)):
        candidate = comparisons[name]
        if not isinstance(candidate, Mapping) or set(candidate) != {"k", "v"}:
            raise ValueError("outer comparison changed")
        for kind in ("k", "v"):
            value = candidate[kind]
            if (
                not isinstance(value, Mapping)
                or set(value)
                != {"per_layer_r2", "mean_r2", "anchor_mean_r2", "paired_document_r2"}
                or not finite_tree(value)
            ):
                raise ValueError("outer comparison changed")
            per_layer = [outer[f"{kind}_r2"][source][target] for target, source in enumerate(selected)]
            paired = [
                math.fsum(
                    outer[f"document_{kind}_r2"][document][source][target]
                    for target, source in enumerate(selected)
                )
                / 40
                for document in range(64)
            ]
            anchor_mean = math.fsum(outer[f"anchor_{kind}_r2"]) / 40
            if (
                not isinstance(value.get("per_layer_r2"), list)
                or len(value["per_layer_r2"]) != 40
                or any(not _close(left, right) for left, right in zip(value["per_layer_r2"], per_layer))
                or not _close(value.get("mean_r2"), math.fsum(per_layer) / 40)
                or not _close(value.get("anchor_mean_r2"), anchor_mean)
                or not isinstance(value.get("paired_document_r2"), list)
                or len(value["paired_document_r2"]) != 64
                or any(
                    not _close(left, right)
                    for left, right in zip(value["paired_document_r2"], paired)
                )
            ):
                raise ValueError("outer comparison replay changed")
    evidence = result.get("feature_evidence")
    early_ids = [
        row["case_id"] for row in records if row.get("calibration_split") != "outer_diagnostic"
    ]
    if not isinstance(evidence, list) or not all(isinstance(row, Mapping) for row in evidence):
        raise ValueError("feature evidence changed")
    if [row.get("case_id") for row in evidence] != early_ids + outer_ids:
        raise ValueError("feature evidence order changed")
    by_id = {row["case_id"]: row for row in records}
    trace_keys = {
        "model_id", "process_id", "model_artifacts_sha256", "input_tokens",
        "input_ids_sha256", "cache_present", "cache_seq_length",
        "prefix_tokens_forwarded", "used_native_prefix", "generated_native_prefix",
        "purpose",
    }
    for row in evidence:
        expected = by_id[row["case_id"]]
        trace = row.get("target_trace")
        positions = row.get("positions")
        if (
            set(row)
            != {
                "case_id", "positions", "alignment_sha256", "target_trace",
                "target_prefix_ids_sha256", "target_batch_ids_sha256",
                "source_shape", "aligned_shape", "target_shape",
            }
            or row.get("source_shape") != expected.get("source_shape")
            or row.get("aligned_shape") != [32, 8, 8192]
            or row.get("target_shape") != [40, 8, 2048]
            or not isinstance(row.get("alignment_sha256"), str)
            or len(row["alignment_sha256"]) != 64
            or row.get("target_prefix_ids_sha256")
            != expected.get("target_prefix_ids_sha256")
            or not isinstance(row.get("target_batch_ids_sha256"), str)
            or len(row["target_batch_ids_sha256"]) != 64
            or not isinstance(positions, list)
            or len(positions) != 8
            or any(type(position) is not int for position in positions)
            or positions != sorted(positions)
            or any(not 0 <= position < expected.get("target_prefix_tokens", 0) for position in positions)
            or not isinstance(trace, list)
            or len(trace) != 1
            or not isinstance(trace[0], Mapping)
            or set(trace[0]) != trace_keys
            or trace[0].get("model_id") != "granite"
            or type(trace[0].get("process_id")) is not int
            or trace[0]["process_id"] <= 0
            or not isinstance(trace[0].get("model_artifacts_sha256"), str)
            or len(trace[0]["model_artifacts_sha256"]) != 64
            or trace[0].get("purpose") != "selected-layer-calibration-prefix"
            or trace[0].get("cache_present") is not False
            or trace[0].get("cache_seq_length") != 0
            or trace[0].get("generated_native_prefix") is not True
            or trace[0].get("used_native_prefix") is not True
            or trace[0].get("input_tokens") != expected.get("target_prefix_tokens")
            or trace[0].get("prefix_tokens_forwarded") != expected.get("target_prefix_tokens")
            or trace[0].get("input_ids_sha256") != row.get("target_batch_ids_sha256")
        ):
            raise ValueError("source proof or target prefix-only trace changed")


def _resource_row(
    row: Mapping[str, Any], *, pid: int, admission: bool, cleanup: bool = False
) -> None:
    base_keys = {
        "stage", "gpu", "host_memory", "processes", "own_bytes",
        "free_disk_bytes", "unix",
    }
    allocator_keys = {
        "allocated_bytes", "reserved_bytes", "peak_allocated_bytes",
        "peak_reserved_bytes",
    }
    if set(row) != (base_keys if admission else base_keys | allocator_keys):
        raise ValueError("resource row fields changed")
    gpu = row.get("gpu")
    host = row.get("host_memory")
    processes = row.get("processes")
    if (
        not isinstance(gpu, Mapping)
        or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
        or gpu.get("uuid") != CUDA["gpu_uuid"]
        or any(type(gpu.get(key)) is not int for key in ("free_bytes", "total_bytes"))
        or not isinstance(host, Mapping)
        or set(host) != {"available_bytes", "process_rss_bytes"}
        or any(type(host.get(key)) is not int for key in host)
        or host["available_bytes"] < CUDA["minimum_host_available_bytes"]
        or host["process_rss_bytes"] > CUDA["process_rss_ceiling_bytes"]
        or not isinstance(processes, list)
        or any(
            not isinstance(item, Mapping)
            or set(item) != {"pid", "used_bytes"}
            or type(item["pid"]) is not int
            or type(item["used_bytes"]) is not int
            or item["used_bytes"] < 0
            for item in processes
        )
        or len({item["pid"] for item in processes}) != len(processes)
        or type(row.get("own_bytes")) is not int
        or row["own_bytes"]
        != sum(item["used_bytes"] for item in processes if item["pid"] == pid)
        or row["own_bytes"] > CUDA["process_ceiling_bytes"]
        or type(row.get("free_disk_bytes")) is not int
        or row["free_disk_bytes"] < CUDA["disk_reserve_bytes"]
        or isinstance(row.get("unix"), bool)
        or not isinstance(row.get("unix"), (int, float))
        or not math.isfinite(row["unix"])
    ):
        raise ValueError("resource evidence changed")
    pids = {item["pid"] for item in processes}
    if admission:
        if pids != {CUDA["protected_pid"]} or row["own_bytes"] != 0:
            raise ValueError("admission process ownership changed")
        if gpu["free_bytes"] < CUDA["minimum_free_bytes"]:
            raise ValueError("admission free memory changed")
        return
    if cleanup:
        if pids not in ({CUDA["protected_pid"]}, {CUDA["protected_pid"], pid}):
            raise ValueError("cleanup process ownership changed")
    elif pids != {CUDA["protected_pid"], pid}:
        raise ValueError("active calibration owner changed")
    for key in allocator_keys:
        if type(row.get(key)) is not int or not 0 <= row[key] <= CUDA["allocator_limit_bytes"]:
            raise ValueError("CUDA allocator evidence changed")
    if row["allocated_bytes"] > row["peak_allocated_bytes"] or row["reserved_bytes"] > row["peak_reserved_bytes"]:
        raise ValueError("CUDA allocator peak evidence changed")
    if cleanup and (row["allocated_bytes"] != 0 or row["reserved_bytes"] != 0):
        raise ValueError("completed resource row is not strict-zero")


def remote_collect(root: Path, installed: Mapping[str, str]) -> dict[str, Any]:
    code = root / "code-v1"
    attempt = root / "attempt-v1"
    run = attempt / "run-v1"
    config_path = code / "protocol-h100-v1.json"
    for name, expected in installed.items():
        path = code / name
        if path.is_symlink() or not path.is_file() or sha256(path) != expected:
            raise ValueError(f"installed file changed: {name}")
    config = read(config_path)
    if (
        set(config) != TOP_KEYS
        or config.get("schema") != "olmo-granite-selected-layer-calibration-config/v1"
        or config.get("worker_id") != "h100"
        or config.get("seed") != 2026100304
        or config.get("algorithm") != ALGORITHM
        or config.get("cuda") != CUDA
        or config.get("lock") != LOCK
        or config.get("timeout_seconds") != 1800
        or config.get("inner_timeout_seconds") != 1680
        or config.get("tensor_budget")
        != {
            "metadata_max_bytes": 256 << 20,
            "disk_reserve_bytes": 30 << 30,
            "tensor_files_created": 0,
        }
        or config.get("flags") != FLAGS
        or set(config.get("code", {})) != {"driver", "launcher", "collector"}
    ):
        raise ValueError("frozen calibration config changed")
    for group, expected_names in (("code", {"driver", "launcher", "collector"}), ("helpers", {
        "roster_runtime", "resource_guard", "mesh_architectures", "mesh_rendering",
        "transfer_runtime", "selected_layer_training", "fit_probe", "layer_metrics",
        "prepare_audit",
    })):
        if set(config.get(group, {})) != expected_names:
            raise ValueError(f"{group} inventory changed")
        for name, value in config[group].items():
            verify_binding(value, f"{group}.{name}")
    metadata_names = (
        "calibration_data", "cases", "source_manifest", "training_physical_closure",
        "manifest", "plan", "prospective_inputs", "prospective_approval", "preparer",
        "accepted_target_model_manifest",
    )
    metadata_paths = {
        name: verify_binding(config[name], name) for name in metadata_names
    }
    if (
        config["code"]["collector"].get("sha256") != installed.get("collect_calibration.py")
        or Path(config["code"]["collector"]["path"]) != code / "collect_calibration.py"
        or Path(config["code"]["driver"]["path"]) != code / "calibrate_layers.py"
        or Path(config["code"]["launcher"]["path"]) != code / "launch_calibration.py"
        or config.get("output_root") != str(attempt)
    ):
        raise ValueError("active code or output binding changed")
    data = read(metadata_paths["calibration_data"])
    source_manifest = read(metadata_paths["source_manifest"])
    physical = read(metadata_paths["training_physical_closure"])
    accepted_model = read(metadata_paths["accepted_target_model_manifest"])
    for value, label in ((data, "data"), (physical, "physical"), (source_manifest, "source")):
        false_flags(value, label)
    records = data.get("records")
    if (
        data.get("schema") != "olmo-granite-selected-layer-calibration-data/v1"
        or not isinstance(records, list)
        or len(records) != 128
        or data.get("counts")
        != {"total": 128, "fit": 32, "selection": 32, "outer_diagnostic": 64, "per_bucket": 64}
        or source_manifest.get("schema") != "olmo-granite-route-source-combined-manifest/v1"
        or physical.get("schema") != "olmo-granite-route-training-physical-closure/v1"
        or physical.get("verdict") != "PASS_ROUTE_TRAINING_PHYSICAL_CLOSURE"
        or physical.get("historical_source_files_rehashed") != 0
        or accepted_model.get("finite") is not True
    ):
        raise ValueError("accepted calibration inputs changed")
    physical_stats = physical.get("source_stat_identities")
    source_rows = source_manifest.get("records")
    if (
        not isinstance(physical_stats, list)
        or len(physical_stats) != 2048
        or not all(isinstance(row, Mapping) for row in physical_stats)
        or not isinstance(source_rows, list)
        or len(source_rows) != 2112
        or not all(isinstance(row, Mapping) for row in source_rows)
    ):
        raise ValueError("accepted source inventories changed")
    physical_by_path = {row.get("path"): row for row in physical_stats}
    source_by_id = {row.get("case_id"): row for row in source_rows}
    if len(source_by_id) != 2112 or len(physical_by_path) != 2048:
        raise ValueError("accepted source identities changed")
    source_stats_before: list[dict[str, Any]] = []
    for row in records:
        source = source_by_id.get(row.get("case_id"))
        if (
            not isinstance(source, Mapping)
            or source.get("file") != row.get("source_file")
            or source.get("stat_identity") != row.get("source_stat_identity")
            or source.get("study_split") != "training"
            or physical_by_path.get(row["source_stat_identity"].get("path"))
            != row.get("source_stat_identity")
        ):
            raise ValueError("selected source crosslink changed")
        observed = stat_identity(Path(row["source_stat_identity"]["path"]))
        if observed != row["source_stat_identity"]:
            raise ValueError("selected source stat changed")
        source_stats_before.append(observed)
    dispatch = read(attempt / "dispatch.json")
    monitor = read(attempt / "monitor-launch.json")
    launch = read(attempt / "launch.json")
    end = read(attempt / "exit.json")
    runrow = read(run / "RUN.json")
    work = read(run / "WORK-COMPLETE.json")
    result = read(run / "result.json")
    frozen = read(run / "FROZEN-MAPPING.json")
    runtime_controls = read(run / "runtime-controls.json")
    features_destroyed = read(run / "FEATURES-DESTROYED.json")
    for value, label in (
        (dispatch, "dispatch"),
        (monitor, "monitor"),
        (launch, "launch"),
        (end, "exit"),
        (runrow, "run"),
        (work, "work"),
        (runtime_controls, "runtime controls"),
        (features_destroyed, "features destroyed"),
    ):
        false_flags(value, label)
    config_sha = sha256(config_path)
    dispatch_keys = {"schema", "monitor_pid", "unix", "config_sha256", "output", *FLAGS}
    monitor_keys = dispatch_keys | {"arguments"}
    launch_keys = {
        "pid", "monitor_pid", "started_unix", "timeout_seconds", "config_sha256",
        "cublas_workspace_config", *FLAGS,
    }
    exit_keys = launch_keys | {
        "finished_unix", "returncode", "timed_out", "signals_received",
        "signals_sent", "child_reaped",
    }
    if (
        set(dispatch) != dispatch_keys
        or set(monitor) != monitor_keys
        or set(launch) != launch_keys
        or set(end) != exit_keys
        or set(runrow) != {"schema", "pid", "config_sha256", *FLAGS}
        or set(work) != {"schema", "result", "cleanup", *FLAGS}
        or dispatch.get("schema") != "olmo-granite-selected-layer-calibration-dispatch/v1"
        or monitor.get("schema")
        != "olmo-granite-selected-layer-calibration-monitor-launch/v1"
        or runrow.get("schema") != "olmo-granite-selected-layer-calibration-run/v1"
        or work.get("schema")
        != "olmo-granite-selected-layer-calibration-work-complete/v1"
        or not dispatch.get("config_sha256")
        == monitor.get("config_sha256")
        == launch.get("config_sha256")
        == end.get("config_sha256")
        == runrow.get("config_sha256")
        == config_sha
        or not dispatch.get("monitor_pid")
        == monitor.get("monitor_pid")
        == launch.get("monitor_pid")
        or not launch.get("pid") == end.get("pid") == runrow.get("pid")
        or type(launch.get("pid")) is not int
        or launch["pid"] <= 0
        or type(launch.get("monitor_pid")) is not int
        or launch["monitor_pid"] <= 0
        or launch.get("timeout_seconds") != 1800
        or launch.get("cublas_workspace_config") != ":4096:8"
        or any(end.get(key) != value for key, value in launch.items())
        or end.get("returncode") != 0
        or end.get("timed_out") is not False
        or end.get("child_reaped") is not True
        or end.get("signals_received") != []
        or end.get("signals_sent") != []
        or dispatch.get("output") != str(run)
        or monitor.get("output") != str(run)
        or monitor.get("arguments")
        != [
            "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
            str(code / "launch_calibration.py"),
            "--config",
            str(config_path),
            "--config-sha256",
            config_sha,
            "--monitor",
        ]
        or isinstance(dispatch.get("unix"), bool)
        or not isinstance(dispatch.get("unix"), (int, float))
        or isinstance(launch.get("started_unix"), bool)
        or not isinstance(launch.get("started_unix"), (int, float))
        or isinstance(end.get("finished_unix"), bool)
        or not isinstance(end.get("finished_unix"), (int, float))
        or not all(
            math.isfinite(value)
            for value in (dispatch["unix"], launch["started_unix"], end["finished_unix"])
        )
        or not dispatch["unix"] <= launch["started_unix"] <= end["finished_unix"]
        or not same_content(work.get("result"), binding(run / "result.json"))
        or not same_content(work.get("cleanup"), binding(run / "cleanup.json"))
        or not same_content(result.get("frozen_mapping"), binding(run / "FROZEN-MAPPING.json"))
        or not same_content(
            result.get("features_destroyed"), binding(run / "FEATURES-DESTROYED.json")
        )
    ):
        raise ValueError("calibration lifecycle changed")
    for failure in ("FAILED.json", "error.json", "primary-error.json", "cleanup-error.json"):
        if (run / failure).exists():
            raise ValueError("calibration failure marker present")
    runtime_keys = {
        "schema", "seed", "cuda_seeded", "cublas_workspace_config",
        "cuda_visible_devices", "deterministic_algorithms", "matmul_allow_tf32",
        "cudnn_allow_tf32", "allocator_limit_bytes", "device_total_memory", *FLAGS,
    }
    if (
        set(runtime_controls) != runtime_keys
        or runtime_controls.get("schema")
        != "olmo-granite-selected-layer-calibration-runtime-controls/v1"
        or runtime_controls.get("seed") != 2026100304
        or runtime_controls.get("cuda_seeded") is not True
        or runtime_controls.get("cublas_workspace_config") != ":4096:8"
        or runtime_controls.get("cuda_visible_devices") != CUDA["gpu_uuid"]
        or runtime_controls.get("deterministic_algorithms") is not True
        or runtime_controls.get("matmul_allow_tf32") is not False
        or runtime_controls.get("cudnn_allow_tf32") is not False
        or runtime_controls.get("allocator_limit_bytes") != CUDA["allocator_limit_bytes"]
        or type(runtime_controls.get("device_total_memory")) is not int
        or runtime_controls["device_total_memory"] < CUDA["allocator_limit_bytes"]
    ):
        raise ValueError("runtime controls changed")
    if (
        set(features_destroyed)
        != {
            "schema", "case_feature_sets_destroyed", "tensor_files_created",
            "outer_diagnostic_read_after_mapping_freeze", *FLAGS,
        }
        or features_destroyed.get("schema")
        != "olmo-granite-selected-layer-calibration-features-destroyed/v1"
        or features_destroyed.get("case_feature_sets_destroyed") != 128
        or features_destroyed.get("tensor_files_created") != 0
        or features_destroyed.get("outer_diagnostic_read_after_mapping_freeze") is not True
    ):
        raise ValueError("transient feature destruction receipt changed")
    validate_result_contract(result, frozen, data)
    input_names = {
        "calibration_data", "cases", "source_manifest", "training_physical_closure",
        "manifest", "plan", "prospective_inputs", "prospective_approval", "preparer",
        "accepted_target_model_manifest",
    }
    if (
        result.get("config_sha256") != config_sha
        or not isinstance(result.get("inputs"), Mapping)
        or set(result["inputs"]) != input_names
        or any(
            not same_content(result["inputs"].get(name), config.get(name))
            for name in input_names
        )
        or result.get("code") != config.get("code")
    ):
        raise ValueError("result provenance bindings changed")
    model_before = read(run / "model-before.json")
    model_after = read(run / "model-after.json")
    cleanup = read(run / "cleanup.json")
    if (
        model_before != model_after
        or model_before != accepted_model
        or model_before.get("finite") is not True
        or cleanup != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
    ):
        raise ValueError("target model or strict-zero cleanup changed")
    resources = json_lines(run / "resources.jsonl")
    if [row.get("stage") for row in resources] != [
        "admission",
        "calibration-1",
        "calibration-64",
        "mapping-frozen-before-outer",
        "completed",
    ]:
        raise ValueError("resource stage order changed")
    for index, row in enumerate(resources):
        _resource_row(
            row,
            pid=launch["pid"],
            admission=index == 0,
            cleanup=index == len(resources) - 1,
        )
    expected_metadata = {
        "dispatch.json",
        "monitor-launch.json",
        "monitor.log",
        "launch.json",
        "run.log",
        "exit.json",
        "run-v1/RUN.json",
        "run-v1/runtime-controls.json",
        "run-v1/resources.jsonl",
        "run-v1/model-before.json",
        "run-v1/FROZEN-MAPPING.json",
        "run-v1/model-after.json",
        "run-v1/FEATURES-DESTROYED.json",
        "run-v1/result.json",
        "run-v1/cleanup.json",
        "run-v1/WORK-COMPLETE.json",
    }
    metadata_paths: dict[str, Path] = {}
    tensors: list[Path] = []
    for path in attempt.rglob("*"):
        if path.is_symlink():
            raise ValueError("symlink in calibration output")
        if path.is_file():
            if path.suffix == ".pt":
                tensors.append(path)
            else:
                metadata_paths[str(path.relative_to(attempt))] = path
    if tensors or set(metadata_paths) != expected_metadata:
        raise ValueError("calibration physical inventory changed")
    if sum(path.stat().st_size for path in metadata_paths.values()) > 256 << 20:
        raise ValueError("calibration metadata budget changed")
    source_stats: list[dict[str, Any]] = []
    for before in source_stats_before:
        after = stat_identity(Path(before["path"]))
        if after != before:
            raise ValueError("historical source changed during collection")
        source_stats.append(after)
    pids = {launch["pid"], launch["monitor_pid"]}
    if any(Path("/proc", str(pid)).exists() for pid in pids):
        raise ValueError("calibration task is still alive")
    with Path(config["lock"]["path"]).open("r") as lock:
        identity = os.fstat(lock.fileno())
        if (identity.st_dev, identity.st_ino) != (
            config["lock"]["device"],
            config["lock"]["inode"],
        ):
            raise ValueError("original H100 lock changed")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    owners = {
        int(parts[1].strip())
        for line in raw.splitlines()
        if line.strip()
        for parts in [line.split(",")]
        if parts[0].strip() == CUDA["gpu_uuid"]
    }
    if owners != {CUDA["protected_pid"]}:
        raise ValueError("protected H100 owner closure changed")
    files: dict[str, str] = {}
    file_bindings: dict[str, dict[str, Any]] = {}
    for name, path in sorted(metadata_paths.items()):
        raw_bytes = path.read_bytes()
        files[name] = raw_bytes.decode()
        file_bindings[name] = {
            "path": str(path),
            "bytes": len(raw_bytes),
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        }
    closure = {
        "schema": "olmo-granite-selected-layer-calibration-physical-closure/v1",
        "verdict": "PASS_SELECTED_LAYER_CALIBRATION_PHYSICAL_CLOSURE",
        "unix": time.time(),
        "config": binding(config_path),
        "result": binding(run / "result.json"),
        "work": binding(run / "WORK-COMPLETE.json"),
        "exit": binding(attempt / "exit.json"),
        "installed": dict(installed),
        "source_files_statted": 128,
        "source_stat_identities": source_stats,
        "historical_source_files_rehashed": 0,
        "tensor_files_created": 0,
        "historical_tensor_files_rehashed": 0,
        "metadata_files": 16,
        "task_pids_absent": sorted(pids),
        "original_lock_released": True,
        "protected_pid_preserved": CUDA["protected_pid"],
        "strict_zero_cleanup": True,
        "contains_tensors": False,
        "files": file_bindings,
        **FLAGS,
    }
    return {"files": files, "closure": closure}


REMOTE_BOOTSTRAP = r'''
import hashlib,importlib.util,json,pathlib,signal,sys
root=pathlib.Path(sys.argv[1]);installed=json.loads(sys.argv[2]);collector=root/'code-v1/collect_calibration.py'
if collector.is_symlink() or not collector.is_file() or hashlib.sha256(collector.read_bytes()).hexdigest()!=installed.get('collect_calibration.py'):raise RuntimeError('installed collector changed')
spec=importlib.util.spec_from_file_location('selected_layer_remote_collector',collector)
if spec is None or spec.loader is None:raise RuntimeError('collector import unavailable')
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('collector timeout')));signal.alarm(600)
print(json.dumps(module.remote_collect(root,installed),sort_keys=True))
'''


def record_failure(path: Path, failure: BaseException) -> None:
    def tail(name: str) -> str | None:
        value = getattr(failure, name, None)
        if value is None:
            return None
        if isinstance(value, bytes):
            value = value.decode(errors="replace")
        return str(value)[-65536:]

    with path.open("x") as stream:
        json.dump(
            {
                "schema": "olmo-granite-selected-layer-calibration-collector-error/v1",
                "error_type": type(failure).__name__,
                "returncode": getattr(failure, "returncode", None),
                "stdout_tail": tail("stdout"),
                "stderr_tail": tail("stderr"),
                "collector_sha256": sha256(Path(__file__)),
                **FLAGS,
            },
            stream,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        stream.write("\n")


def main() -> None:
    destination = ROOT / "retrieved-calibration-v1"
    receipt_path = ROOT / "calibration-physical-closure-v1.json"
    error_path = ROOT / "calibration-collector-error-v1.json"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("calibration collection output already exists")
    try:
        import operate  # pyright: ignore[reportMissingImports]

        manifest = read(ROOT / "upload-manifest-v1.json")
        entries = manifest.get("files")
        if (
            set(manifest) != {"schema", "remote_directory", "contains_tensors", "files"}
            or manifest.get("schema") != "selected-layer-upload/v1"
            or manifest.get("remote_directory") != str(operate.REMOTE / "code-v1")
            or manifest.get("contains_tensors") is not False
            or not isinstance(entries, Mapping)
        ):
            raise ValueError("upload manifest changed")
        installed = {
            str(name): str(value["sha256"])
            for name, value in entries.items()
            if isinstance(name, str)
            and isinstance(value, Mapping)
            and set(value) == {"path", "bytes", "sha256"}
        }
        if (
            len(installed) != len(entries)
            or not {"collect_calibration.py", "calibrate_layers.py", "launch_calibration.py", "protocol-h100-v1.json"}.issubset(installed)
            or any(Path(name).suffix == ".pt" for name in installed)
        ):
            raise ValueError("upload manifest file binding changed")
        response = operate.transport()._remote_python(
            "h100", REMOTE_BOOTSTRAP, [str(operate.REMOTE), json.dumps(installed)], timeout=600
        )
        payload = json.loads(response.stdout)
        closure = payload.get("closure")
        files = payload.get("files")
        if (
            not isinstance(closure, dict)
            or closure.get("schema")
            != "olmo-granite-selected-layer-calibration-physical-closure/v1"
            or closure.get("verdict")
            != "PASS_SELECTED_LAYER_CALIBRATION_PHYSICAL_CLOSURE"
            or closure.get("source_files_statted") != 128
            or closure.get("historical_source_files_rehashed") != 0
            or closure.get("tensor_files_created") != 0
            or closure.get("historical_tensor_files_rehashed") != 0
            or closure.get("strict_zero_cleanup") is not True
            or closure.get("contains_tensors") is not False
            or any(closure.get(key) is not value for key, value in FLAGS.items())
            or not isinstance(files, Mapping)
            or set(files) != set(closure.get("files", {}))
            or any(Path(name).suffix == ".pt" for name in files)
        ):
            raise ValueError("calibration closure response changed")
        destination.mkdir()
        for name, content in files.items():
            if not isinstance(name, str) or not isinstance(content, str):
                raise ValueError("transported metadata changed")
            path = destination / name
            if not path.resolve().is_relative_to(destination.resolve()):
                raise ValueError("metadata path escaped destination")
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = content.encode()
            expected = closure["files"][name]
            if len(raw) != expected["bytes"] or hashlib.sha256(raw).hexdigest() != expected["sha256"]:
                raise ValueError("metadata transport binding changed")
            with path.open("xb") as stream:
                stream.write(raw)
        closure["collector_sha256"] = sha256(Path(__file__))
        with receipt_path.open("x") as stream:
            json.dump(closure, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    except BaseException as failure:
        if not error_path.exists():
            record_failure(error_path, failure)
        raise RuntimeError(f"calibration collection failed; see {error_path}") from None
    print(json.dumps({"verdict": closure["verdict"], "files": len(files)}, sort_keys=True))


if __name__ == "__main__":
    main()
