"""Collect fresh DEV evaluation metadata without reading or hashing tensors."""

from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Mapping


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
LABELS = (
    "fresh_normalized_depth_endpoint_00960",
    "fresh_evaluated_direct_primary_monotone_2ff7d727_endpoint_00960",
)
NORMALIZED_MAP = [int(round(index * 35 / 39)) for index in range(40)]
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
MAPPINGS = dict(zip(LABELS, (NORMALIZED_MAP, DIRECT_MAP), strict=True))
MAPPING_SHA256 = {
    LABELS[0]: "b86162795edf2ca903da3fbcd42915b2d9349868b98d3a82e1a8e72a0e8a9da4",
    LABELS[1]: "2ff7d727acc096f666afd5fcad4b956732b4eced9d6d04860ab9cc95894369b9",
}

ARMS = {
    "native_cached",
    "mapped_correct_source",
    "physical_source_zero",
    "within_bucket_wrong_source",
    "seeded_untrained",
}

CONFIG_SCHEMA = "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-config/v1"
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "helpers",
    "data",
    "data_acceptance",
    "capture_acceptance",
    "capture_result",
    "capture_physical_closure",
    "source_manifest",
    "training_acceptance",
    "training_result",
    "training_physical_closure",
    f"{LABELS[0]}_checkpoint",
    f"{LABELS[0]}_metadata",
    f"{LABELS[1]}_checkpoint",
    f"{LABELS[1]}_metadata",
    "accepted_target_model_manifest",
    "checkpoint_stat_identities",
    "comparator",
    "manifest",
    "proposal",
    "proposal_review",
    "code",
    "cuda",
    "lock",
    "output_root",
    "timeout_seconds",
    "inner_timeout_seconds",
    "models",
    "dimensions",
    "parity",
    "tensor_budget",
    "flags",
}
HELPERS = {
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
    "exact_map_initializer",
}
DIMENSIONS = {
    "source_layers": 36,
    "source_width": 2048,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
CUDA = {
    "device": "cuda:0",
    "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
    "external_owner_baseline": [],
    "minimum_free_bytes": 50 << 30,
    "allocator_limit_bytes": 44 << 30,
    "process_ceiling_bytes": 43 << 30,
    "minimum_host_available_bytes": 64 << 30,
    "process_rss_ceiling_bytes": 64 << 30,
    "disk_reserve_bytes": 30 << 30,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def same_content(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return (
        type(left.get("bytes")) is int
        and left.get("bytes") == right.get("bytes")
        and isinstance(left.get("sha256"), str)
        and len(left["sha256"]) == 64
        and left.get("sha256") == right.get("sha256")
    )


def validate_historical_stat_closure(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    accepted: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate one historical tensor by stat identity without hashing bytes."""
    stat_keys = {"path", "bytes", "device", "inode", "mtime_ns", "mode"}
    if (
        set(before) != stat_keys
        or set(after) != stat_keys
        or set(accepted) != stat_keys
        or before != accepted
        or after != accepted
    ):
        raise ValueError("historical tensor identity changed")
    return dict(after)


def validate_dev_contract(
    data: Mapping[str, Any],
) -> tuple[list[Mapping[str, Any]], dict[str, str]]:
    cases = data.get("validation_cases")
    ids = data.get("validation_ids")
    donors = data.get("wrong_source_ids")
    evidence = data.get("wrong_source_evidence")
    if (
        not isinstance(cases, list)
        or not isinstance(ids, list)
        or not isinstance(donors, dict)
        or not isinstance(evidence, list)
        or len(cases) != 64
        or ids != [case.get("id") for case in cases]
        or data.get("validation_order_sha256") != canonical(ids)
        or len(set(ids)) != 64
        or len({case.get("article_sha256") for case in cases}) != 64
        or any(case.get("study_split") != "candidate_validation" for case in cases)
        or any(
            sum(
                case.get("prefix_bucket") == bucket
                and case.get("granite_prefix_quantile_stratum") == quartile
                for case in cases
            )
            != 8
            for bucket in ("approximately-256", "approximately-512")
            for quartile in ("q1", "q2", "q3", "q4")
        )
        or set(donors) != set(ids)
        or set(donors.values()) != set(ids)
        or [row.get("case_id") for row in evidence] != ids
    ):
        raise ValueError("frozen DEV order or wrong-source inventory changed")
    indexed = {str(case["id"]): case for case in cases}
    for row in evidence:
        case_id = str(row["case_id"])
        donor_id = donors[case_id]
        case = indexed[case_id]
        donor = indexed.get(donor_id)
        if (
            donor is None
            or donor_id == case_id
            or row.get("donor_case_id") != donor_id
            or row.get("method") != "cyclic_next_within_bucket"
            or row.get("prefix_bucket") != case.get("prefix_bucket")
            or donor.get("prefix_bucket") != case.get("prefix_bucket")
            or row.get("case_article_sha256") != case.get("article_sha256")
            or row.get("donor_article_sha256") != donor.get("article_sha256")
            or case.get("article_sha256") == donor.get("article_sha256")
        ):
            raise ValueError("frozen wrong-source semantics changed")
    return cases, {str(key): str(value) for key, value in donors.items()}


def validate_measurement_row(
    row: Mapping[str, Any],
    case: Mapping[str, Any],
    donor_id: str,
    *,
    donor_case: Mapping[str, Any],
    scope: str,
    selection: Mapping[str, Any] | None,
    native_reference: Mapping[str, Any],
) -> None:
    import math

    expected = {"case_id", "article_sha256", "bucket", "parity", "arms", *FLAGS}
    if scope == "train":
        expected |= {"scope", "granite_prefix_quantile_stratum", "selection"}
    if set(row) != expected:
        raise ValueError("measurement row fields changed")
    if any(row.get(key) is not value for key, value in FLAGS.items()):
        raise ValueError("measurement flags changed")
    if (
        row.get("case_id") != case.get("id")
        or row.get("article_sha256") != case.get("article_sha256")
        or row.get("bucket") != case.get("prefix_bucket")
        or set(row.get("arms", {})) != ARMS
        or (
            scope == "train"
            and (
                row.get("scope") != "training_fit_diagnostic"
                or row.get("granite_prefix_quantile_stratum")
                != case.get("granite_prefix_quantile_stratum")
                or row.get("selection") != selection
            )
        )
    ):
        raise ValueError("measurement identity changed")
    parity = row.get("parity", {})
    if (
        set(parity) != {"passed", "kl", "nll_delta", "argmax_matches"}
        or parity.get("passed") is not True
        or any(
            isinstance(parity.get(key), bool)
            or not isinstance(parity.get(key), (int, float))
            or not math.isfinite(parity[key])
            for key in ("kl", "nll_delta")
        )
        or abs(parity["kl"]) > 1e-5
        or abs(parity["nll_delta"]) > 1e-4
        or type(parity.get("argmax_matches")) is not int
        or parity["argmax_matches"] != 64
    ):
        raise ValueError("measurement parity changed")
    for name, arm in row["arms"].items():
        if set(arm) != {"kl", "nll_delta", "evidence"}:
            raise ValueError("measurement arm fields changed")
        if (
            any(
                isinstance(arm.get(key), bool)
                or not isinstance(arm.get(key), (int, float))
                or not math.isfinite(arm[key])
                for key in ("kl", "nll_delta")
            )
            or arm["kl"] < -1e-5
        ):
            raise ValueError("measurement score changed")
        evidence = arm["evidence"]
        expected_evidence = {
            "native_cached": {
                "prefix_trace",
                "prefix_proof",
                "suffix_trace",
                "suffix_proof",
                "frozen_native_reference",
            },
            "mapped_correct_source": {
                "source_case_id",
                "control_proof",
                "suffix_trace",
                "suffix_proof",
            },
            "physical_source_zero": {
                "source_case_id",
                "control_proof",
                "suffix_trace",
                "suffix_proof",
            },
            "within_bucket_wrong_source": {
                "source_case_id",
                "control_proof",
                "suffix_trace",
                "suffix_proof",
            },
            "seeded_untrained": {
                "source_case_id",
                "control_proof",
                "suffix_trace",
                "suffix_proof",
            },
        }[name]
        if not isinstance(evidence, Mapping) or set(evidence) != expected_evidence:
            raise ValueError("measurement evidence fields changed")
        proof = evidence.get("suffix_proof")
        trace = evidence.get("suffix_trace")
        if (
            not isinstance(proof, Mapping)
            or proof.get("execution_kind") != "cached_suffix"
            or proof.get("scored_tokens") != 64
            or not isinstance(trace, list)
            or len(trace) != 1
            or trace[0].get("cache_present") is not True
            or trace[0].get("prefix_tokens_forwarded") != 0
        ):
            raise ValueError("cached-suffix proof changed")
        if name == "native_cached":
            prefix_trace = evidence.get("prefix_trace")
            if (
                evidence.get("frozen_native_reference") != native_reference
                or not isinstance(prefix_trace, list)
                or len(prefix_trace) != 1
                or prefix_trace[0].get("purpose") != "native_prefix"
                or prefix_trace[0].get("cache_present") is not False
                or prefix_trace[0].get("used_native_prefix") is not True
            ):
                raise ValueError("native reference proof changed")
        elif name == "mapped_correct_source":
            control = evidence.get("control_proof", {})
            if evidence.get("source_case_id") != case["id"] or control != {
                "control": "correct_source",
                "source_case_id": case["id"],
                "recipient_case_id": case["id"],
            }:
                raise ValueError("correct source changed")
        elif name == "physical_source_zero":
            zero = evidence.get("control_proof", {})
            source_tokens = case["render_checks"]["qwen3"]["prefix_tokens"]
            if evidence.get("source_case_id") != case["id"] or zero != {
                "control": "physical_pre_adapter_source_zero",
                "source_case_id": case["id"],
                "recipient_case_id": case["id"],
                "method": "zeros_like_float32",
                "shape": [36, source_tokens, 2048],
                "dtype": "float32",
                "nonzero_values": 0,
                "applied_before_adapter": True,
                "input_mutated": False,
            }:
                raise ValueError("physical pre-adapter source-zero proof changed")
        elif name == "within_bucket_wrong_source":
            control = evidence.get("control_proof", {})
            source_tokens = donor_case["render_checks"]["qwen3"]["prefix_tokens"]
            target_tokens = case["render_checks"]["qwen3"]["prefix_tokens"]
            method = (
                "identity_clone"
                if source_tokens == target_tokens
                else "linear_interpolate_align_corners_false"
            )
            if evidence.get("source_case_id") != donor_id or control != {
                "control": "mismatched_shuffled_source",
                "source_case_id": donor_id,
                "recipient_case_id": case["id"],
                "method": method,
                "source_shape": [36, source_tokens, 2048],
                "result_shape": [36, target_tokens, 2048],
                "source_tokens": source_tokens,
                "target_source_tokens": target_tokens,
                "dtype": "float32",
                "align_corners": False if method.startswith("linear_") else None,
                "input_mutated": False,
                "wrong_source_case_id": donor_id,
                "alignment_geometry_case_id": case["id"],
            }:
                raise ValueError("wrong source changed")
        elif name == "seeded_untrained":
            control = evidence.get("control_proof", {})
            if evidence.get("source_case_id") != case["id"] or control != {
                "control": "correct_source",
                "source_case_id": case["id"],
                "recipient_case_id": case["id"],
            }:
                raise ValueError("seeded source changed")


def validate_token_proofs(
    native: Mapping[str, Any],
    measurement: Mapping[str, Any],
    case: Mapping[str, Any],
    *,
    launch_pid: int,
    target_artifact: str,
    native_launch_pid: int | None = None,
) -> None:
    """Replay native-full, cached-suffix, and native-prefix token domains."""
    target = case["render_checks"]["granite"]
    trace_keys = {
        "cache_present",
        "cache_seq_length",
        "generated_native_prefix",
        "input_ids_sha256",
        "input_tokens",
        "model_artifacts_sha256",
        "model_id",
        "prefix_tokens_forwarded",
        "process_id",
        "purpose",
        "used_native_prefix",
    }
    execution_keys = {
        "execution_kind",
        "prefix_tokens",
        "cache_tokens_consumed",
        "input_tokens",
        "consumed_input_ids",
        "input_ids_sha256",
        "target_ids",
        "target_ids_sha256",
        "scored_tokens",
    }
    trace = native.get("trace")
    proof = native.get("execution_proof")
    if (
        not isinstance(trace, list)
        or len(trace) != 1
        or not isinstance(trace[0], Mapping)
        or not isinstance(proof, Mapping)
    ):
        raise ValueError("native proof changed")
    event = trace[0]
    consumed = proof.get("consumed_input_ids")
    targets = proof.get("target_ids")
    prefix_count = target["prefix_ids"]["count"]
    if (
        set(event) != trace_keys
        or set(proof) != execution_keys
        or not isinstance(consumed, list)
        or not isinstance(targets, list)
        or len(consumed) != prefix_count + 64
        or len(targets) != 64
        or consumed[prefix_count + 1 :] != targets[:-1]
        or canonical(consumed[:prefix_count]) != target["prefix_ids"]["sha256"]
        or canonical(consumed[prefix_count:] + [targets[-1]])
        != target["continuation_ids"]["sha256"]
        or proof.get("input_ids_sha256") != canonical([consumed])
        or event.get("input_ids_sha256") != proof.get("input_ids_sha256")
        or proof.get("target_ids_sha256") != canonical([targets])
        or canonical(targets) != target["target_ids"]["sha256"]
        or native.get("target_ids_sha256") != target["target_ids"]["sha256"]
        or event.get("model_id") != "granite"
        or event.get("model_artifacts_sha256") != target_artifact
        or event.get("process_id")
        != (launch_pid if native_launch_pid is None else native_launch_pid)
        or event.get("purpose") != "frozen_native_full"
        or event.get("cache_present") is not False
        or event.get("used_native_prefix") is not True
        or proof.get("execution_kind") != "native_full"
        or proof.get("prefix_tokens") != prefix_count
        or proof.get("cache_tokens_consumed") != 0
        or proof.get("input_tokens") != prefix_count + 64
        or proof.get("scored_tokens") != 64
        or event.get("input_tokens") != prefix_count + 64
        or event.get("cache_seq_length") != 0
        or event.get("prefix_tokens_forwarded") != prefix_count
        or event.get("generated_native_prefix") is not True
    ):
        raise ValueError("native token proof changed")
    for arm_name, arm in measurement["arms"].items():
        evidence = arm["evidence"]
        suffix = evidence.get("suffix_proof")
        suffix_trace = evidence.get("suffix_trace")
        consumed = (
            suffix.get("consumed_input_ids") if isinstance(suffix, Mapping) else None
        )
        targets = suffix.get("target_ids") if isinstance(suffix, Mapping) else None
        if (
            not isinstance(suffix, Mapping)
            or set(suffix) != execution_keys
            or not isinstance(consumed, list)
            or not isinstance(targets, list)
            or len(consumed) != 64
            or len(targets) != 64
            or consumed[1:] != targets[:-1]
            or canonical(consumed + [targets[-1]])
            != target["continuation_ids"]["sha256"]
            or suffix.get("input_ids_sha256") != canonical([consumed])
            or suffix.get("target_ids_sha256") != canonical([targets])
            or canonical(targets) != target["target_ids"]["sha256"]
            or not isinstance(suffix_trace, list)
            or len(suffix_trace) != 1
            or suffix_trace[0].get("input_ids_sha256") != suffix.get("input_ids_sha256")
            or suffix_trace[0].get("process_id") != launch_pid
            or suffix_trace[0].get("model_id") != "granite"
            or suffix_trace[0].get("model_artifacts_sha256") != target_artifact
            or suffix_trace[0].get("purpose") != arm_name
            or suffix_trace[0].get("cache_present") is not True
            or suffix_trace[0].get("prefix_tokens_forwarded") != 0
            or suffix_trace[0].get("used_native_prefix") is not False
            or set(suffix_trace[0]) != trace_keys
            or suffix_trace[0].get("generated_native_prefix") is not False
            or suffix_trace[0].get("cache_seq_length") != prefix_count
            or suffix_trace[0].get("input_tokens") != 64
            or suffix.get("prefix_tokens") != prefix_count
            or suffix.get("cache_tokens_consumed") != prefix_count
            or suffix.get("input_tokens") != 64
            or suffix.get("scored_tokens") != 64
        ):
            raise ValueError("cached suffix token proof changed")
    native_evidence = measurement["arms"]["native_cached"]["evidence"]
    prefix = native_evidence.get("prefix_proof")
    prefix_trace = native_evidence.get("prefix_trace")
    prefix_ids = (
        prefix.get("consumed_input_ids") if isinstance(prefix, Mapping) else None
    )
    if (
        native_evidence.get("frozen_native_reference") != native.get("memory_reference")
        or not isinstance(prefix_ids, list)
        or not isinstance(prefix, Mapping)
        or set(prefix)
        != {
            "input_tokens",
            "consumed_input_ids",
            "input_ids_sha256",
            "resulting_cache_tokens",
        }
        or prefix.get("input_tokens") != prefix_count
        or prefix.get("resulting_cache_tokens") != prefix_count
        or canonical(prefix_ids) != target["prefix_ids"]["sha256"]
        or prefix.get("input_ids_sha256") != canonical([prefix_ids])
        or not isinstance(prefix_trace, list)
        or len(prefix_trace) != 1
        or prefix_trace[0].get("process_id") != launch_pid
        or prefix_trace[0].get("model_id") != "granite"
        or prefix_trace[0].get("model_artifacts_sha256") != target_artifact
        or prefix_trace[0].get("purpose") != "native_prefix"
        or prefix_trace[0].get("cache_present") is not False
        or prefix_trace[0].get("used_native_prefix") is not True
        or prefix_trace[0].get("generated_native_prefix") is not True
        or prefix_trace[0].get("input_ids_sha256") != prefix.get("input_ids_sha256")
        or set(prefix_trace[0]) != trace_keys
        or prefix_trace[0].get("input_tokens") != prefix_count
        or prefix_trace[0].get("cache_seq_length") != 0
        or prefix_trace[0].get("prefix_tokens_forwarded") != prefix_count
    ):
        raise ValueError("native prefix token proof changed")


def validate_native_inventory(attempt: Path, records: list[Mapping[str, Any]]) -> None:
    """Require exactly 64 RAM-only references and no tensor file in the attempt."""
    if len(records) != 64 or any(
        set(row.get("memory_reference", {}))
        != {"storage", "case_id", "bytes", "content_sha256"}
        or row["memory_reference"].get("storage") != "cpu_memory"
        or row["memory_reference"].get("case_id") != row.get("case_id")
        or row["memory_reference"].get("bytes") != 12_584_704
        or not isinstance(row["memory_reference"].get("content_sha256"), str)
        or len(row["memory_reference"]["content_sha256"]) != 64
        for row in records
    ):
        raise ValueError("RAM-only native reference inventory changed")
    if any(attempt.rglob("*.pt")):
        raise ValueError("evaluation attempt contains a tensor file")


def expected_resource_stages() -> list[str]:
    stages = ["target-model-loaded"]
    stages.extend(f"native-reference-{index}" for index in range(1, 65))
    stages.append("native-references-frozen")
    for label in LABELS:
        stages.append(f"candidate-{label}-loaded")
        stages.extend(f"case-{label}-{index}" for index in range(1, 65))
        stages.append(f"candidate-{label}-complete")
    stages.append("completed")
    return stages


def expected_metadata_inventory() -> set[str]:
    names = {
        "dispatch.json",
        "monitor-launch.json",
        "monitor.log",
        "launch.json",
        "run.log",
        "exit.json",
        "run-v1/RUN.json",
        "run-v1/admission.json",
        "run-v1/runtime-controls.json",
        "run-v1/resources.jsonl",
        "run-v1/model-before.json",
        "run-v1/model-after.json",
        "run-v1/cleanup.json",
        "run-v1/result.json",
        "run-v1/WORK-COMPLETE.json",
        "run-v1/checkpoint-identities.json",
        "run-v1/tensor-inventory.json",
        "run-v1/native/references.json",
        "run-v1/native/NATIVE-REFERENCES-FROZEN.json",
        "run-v1/evaluation/seeded-controls-proof.json",
    }
    names.update(
        f"run-v1/evaluation/{label}-{name}.{suffix}"
        for label in LABELS
        for name, suffix in (
            ("adapter-before", "json"),
            ("adapter-after", "json"),
            ("measurements", "jsonl"),
        )
    )
    names.update(
        f"run-v1/evaluation/seeded-{label}-{when}.json"
        for label in LABELS
        for when in ("before", "after")
    )
    return names


def validate_metadata_inventory(names: set[str]) -> None:
    if names != expected_metadata_inventory():
        raise ValueError("exact metadata inventory changed")


def validate_monitor_arguments(
    monitor: Mapping[str, Any],
    config: Mapping[str, Any],
    config_path: Path,
    config_sha: str,
) -> None:
    expected = [
        "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
        config["code"]["launcher"]["path"],
        "--config",
        str(config_path),
        "--config-sha256",
        config_sha,
        "--monitor",
    ]
    if monitor.get("arguments") != expected:
        raise ValueError("monitor launcher arguments changed")


def validate_runtime_evidence(
    *,
    admission: Mapping[str, Any],
    controls: Mapping[str, Any],
    resources: list[Mapping[str, Any]],
    launch_pid: int,
    config: Mapping[str, Any],
    result: Mapping[str, Any],
    native_manifest: Mapping[str, Any],
    native_freeze: Mapping[str, Any],
    tensor_inventory: Mapping[str, Any],
    seeded_controls: Mapping[str, tuple[Mapping[str, Any], Mapping[str, Any]]],
    seeded_proof: Mapping[str, Any],
    run_started_unix: float,
    work_completed_unix: float,
) -> None:
    """Validate the complete resource/control proof without tensor access."""
    cuda = config["cuda"]
    if (
        set(controls)
        != {
            "schema",
            "seed",
            "deterministic_algorithms",
            "cuda_visible_devices",
            "cublas_workspace_config",
            "matmul_allow_tf32",
            "cudnn_allow_tf32",
            *FLAGS,
        }
        or controls.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-runtime-controls/v1"
        or controls.get("seed") != 2026100222
        or controls.get("deterministic_algorithms") is not True
        or controls.get("cuda_visible_devices") != cuda["gpu_uuid"]
        or controls.get("cublas_workspace_config") != ":4096:8"
        or controls.get("matmul_allow_tf32") is not False
        or controls.get("cudnn_allow_tf32") is not False
        or any(controls.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("runtime controls changed")
    if set(admission) != {
        "schema",
        "gpu",
        "host_memory",
        "processes",
        "own_bytes",
        "free_disk_bytes",
        "unix",
    }:
        raise ValueError("admission fields changed")
    processes = admission.get("processes")
    gpu = admission.get("gpu")
    host = admission.get("host_memory")
    if (
        admission.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-admission/v1"
        or not isinstance(gpu, Mapping)
        or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
        or gpu.get("uuid") != cuda["gpu_uuid"]
        or any(type(gpu.get(key)) is not int for key in ("free_bytes", "total_bytes"))
        or gpu["free_bytes"] < cuda["minimum_free_bytes"]
        or gpu["total_bytes"] <= 0
        or gpu["free_bytes"] > gpu["total_bytes"]
        or not isinstance(host, Mapping)
        or set(host) != {"available_bytes", "process_rss_bytes"}
        or any(type(host.get(key)) is not int for key in host)
        or host["available_bytes"]
        < cuda["minimum_host_available_bytes"]
        + config["tensor_budget"]["native_reference_cpu_bytes_maximum"]
        or min(host.values()) < 0
        or host["process_rss_bytes"] > cuda["process_rss_ceiling_bytes"]
        or not isinstance(processes, list)
        or processes != cuda["external_owner_baseline"]
        or admission.get("own_bytes") != 0
        or type(admission.get("free_disk_bytes")) is not int
        or admission["free_disk_bytes"] < cuda["disk_reserve_bytes"]
        or not isinstance(admission.get("unix"), (int, float))
        or isinstance(admission.get("unix"), bool)
        or not math.isfinite(admission["unix"])
        or not run_started_unix <= admission["unix"] <= work_completed_unix
    ):
        raise ValueError("admission changed")
    if [row.get("stage") for row in resources] != expected_resource_stages():
        raise ValueError("resource stages changed")
    row_keys = {
        "stage",
        "gpu",
        "host_memory",
        "processes",
        "own_bytes",
        "free_disk_bytes",
        "unix",
        "allocated_bytes",
        "reserved_bytes",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
    }
    previous_unix = admission["unix"]
    for row in resources:
        row_processes = row.get("processes")
        row_gpu = row.get("gpu")
        row_host = row.get("host_memory")
        if (
            set(row) != row_keys
            or not isinstance(row_processes, list)
            or len(row_processes) != 1
            or not isinstance(row_processes[0], Mapping)
            or set(row_processes[0]) != {"pid", "used_bytes"}
            or row_processes[0].get("pid") != launch_pid
            or type(row_processes[0].get("used_bytes")) is not int
            or row_processes[0]["used_bytes"] < 0
            or row.get("own_bytes") != row_processes[0]["used_bytes"]
            or type(row.get("own_bytes")) is not int
            or row["own_bytes"] > cuda["process_ceiling_bytes"]
            or not isinstance(row_gpu, Mapping)
            or set(row_gpu) != {"uuid", "free_bytes", "total_bytes"}
            or row_gpu.get("uuid") != cuda["gpu_uuid"]
            or any(
                type(row_gpu.get(key)) is not int
                for key in ("free_bytes", "total_bytes")
            )
            or row_gpu["total_bytes"] != gpu["total_bytes"]
            or row_gpu["free_bytes"] < 0
            or row_gpu["free_bytes"] > row_gpu["total_bytes"]
            or not isinstance(row_host, Mapping)
            or set(row_host) != {"available_bytes", "process_rss_bytes"}
            or any(type(row_host.get(key)) is not int for key in row_host)
            or row_host["available_bytes"] < cuda["minimum_host_available_bytes"]
            or min(row_host.values()) < 0
            or row_host["process_rss_bytes"] > cuda["process_rss_ceiling_bytes"]
            or type(row.get("free_disk_bytes")) is not int
            or row["free_disk_bytes"] < cuda["disk_reserve_bytes"]
            or any(
                type(row.get(key)) is not int
                or row[key] < 0
                or row[key] > cuda["allocator_limit_bytes"]
                for key in (
                    "allocated_bytes",
                    "reserved_bytes",
                    "peak_allocated_bytes",
                    "peak_reserved_bytes",
                )
            )
            or not isinstance(row.get("unix"), (int, float))
            or isinstance(row.get("unix"), bool)
            or not math.isfinite(row["unix"])
            or not run_started_unix <= row["unix"] <= work_completed_unix
            or row["unix"] < previous_unix
            or not row["allocated_bytes"] <= row["reserved_bytes"]
            or not row["allocated_bytes"] <= row["peak_allocated_bytes"]
            or not row["reserved_bytes"] <= row["peak_reserved_bytes"]
        ):
            raise ValueError("resource evidence changed")
        previous_unix = row["unix"]
    records = native_manifest.get("records")
    serialized_controls = result.get("seeded_controls")
    if (
        native_manifest.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-native-reference-manifest/v1"
        or not isinstance(records, list)
        or len(records) != 64
        or native_manifest.get("cases") != 64
        or native_manifest.get("resident_cpu_tensor_bytes") != 805_421_056
        or native_manifest.get("resident_cpu_tensor_bytes_maximum") != 1 << 30
        or native_manifest.get("tensor_files") != 0
        or native_manifest.get("persisted_tensor_bytes") != 0
        or native_manifest.get("tensor_file_hashes") != 0
        or any(native_manifest.get(key) is not value for key, value in FLAGS.items())
        or native_freeze.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-native-references-frozen/v1"
        or native_freeze.get("cases") != 64
        or native_freeze.get("resident_cpu_tensor_bytes") != 805_421_056
        or native_freeze.get("tensor_files") != 0
        or native_freeze.get("persisted_tensor_bytes") != 0
        or native_freeze.get("tensor_file_hashes") != 0
        or native_freeze.get("candidate_evaluation_observed") is not False
        or any(native_freeze.get(key) is not value for key, value in FLAGS.items())
        or tensor_inventory.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-tensor-inventory/v1"
        or tensor_inventory.get("records") != []
        or tensor_inventory.get("new_tensor_files_written") != 0
        or tensor_inventory.get("native_reference_tensor_files") != 0
        or tensor_inventory.get("native_reference_file_hashes") != 0
        or tensor_inventory.get("persisted_native_reference_bytes") != 0
        or tensor_inventory.get("historical_tensor_files_hashed") != 0
        or any(tensor_inventory.get(key) is not value for key, value in FLAGS.items())
        or set(seeded_controls) != set(LABELS)
        or any(before != after for before, after in seeded_controls.values())
        or not isinstance(serialized_controls, Mapping)
        or set(serialized_controls) != set(LABELS)
        or any(
            not isinstance(serialized_controls[label], Mapping)
            or set(serialized_controls[label])
            != {
                "mapping",
                "mapping_sha256",
                "floating_state_sha256",
                "before",
                "after",
                "frozen",
                "optimizer_constructed",
            }
            or serialized_controls[label].get("mapping") != MAPPINGS[label]
            or serialized_controls[label].get("mapping_sha256") != MAPPING_SHA256[label]
            or serialized_controls[label].get("frozen") is not True
            or serialized_controls[label].get("optimizer_constructed") is not False
            or not isinstance(
                serialized_controls[label].get("floating_state_sha256"), str
            )
            or len(serialized_controls[label]["floating_state_sha256"]) != 64
            for label in LABELS
        )
        or serialized_controls[LABELS[0]]["floating_state_sha256"]
        != serialized_controls[LABELS[1]]["floating_state_sha256"]
        or set(seeded_proof)
        != {
            "schema",
            "candidate_order",
            "controls",
            "floating_state_byte_identical",
            "selected_maps_distinct",
            *FLAGS,
        }
        or seeded_proof.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-seeded-controls-proof/v1"
        or seeded_proof.get("candidate_order") != list(LABELS)
        or seeded_proof.get("controls") != serialized_controls
        or seeded_proof.get("floating_state_byte_identical") is not True
        or seeded_proof.get("selected_maps_distinct") is not True
        or any(seeded_proof.get(key) is not value for key, value in FLAGS.items())
        or result.get("seeded_float_state_byte_identical") is not True
    ):
        raise ValueError("native freeze, inventory, or seeded control changed")


# The remote checker validates metadata, lifecycle, stat identities, and the absence
# of tensor outputs. Its SHA-256 operations cover metadata/code only.
REMOTE_CHECK = r"""
import base64,fcntl,hashlib,json,math,os,pathlib,signal,subprocess,sys,time,types
root=pathlib.Path(sys.argv[1]);installed=json.loads(sys.argv[2]);code=root/'code-v1';attempt=root/'attempt-v1';run=attempt/'run-v1';config_path=code/'protocol-gh200-v1.json'
FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False};LABELS=('fresh_normalized_depth_endpoint_00960','fresh_evaluated_direct_primary_monotone_2ff7d727_endpoint_00960')
def timeout(_s,_f):raise TimeoutError('evaluation physical closure exceeded 600 seconds')
signal.signal(signal.SIGALRM,timeout);signal.alarm(600)
def raw_with_identity(path):
 fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
 try:
  a=os.fstat(fd)
  if not __import__('stat').S_ISREG(a.st_mode):raise RuntimeError('nonregular file: '+str(path))
  chunks=[]
  while True:
   block=os.read(fd,8<<20)
   if not block:break
   chunks.append(block)
  data=b''.join(chunks);b=os.fstat(fd);c=path.lstat()
  ident=lambda x:(x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns)
  if ident(a)!=ident(b) or ident(b)!=ident(c) or len(data)!=b.st_size:raise RuntimeError('file changed: '+str(path))
  return data,ident(b)
 finally:os.close(fd)
def raw(path):return raw_with_identity(path)[0]
snapshot_cache={};snapshot_identities={}
def snapshot(path):
 key=str(path)
 if key not in snapshot_cache:
  snapshot_cache[key],snapshot_identities[key]=raw_with_identity(path)
 return snapshot_cache[key]
def revalidate_snapshots():
 for key,expected in snapshot_identities.items():
  value=pathlib.Path(key).lstat();observed=(value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns)
  if observed!=expected or not __import__('stat').S_ISREG(value.st_mode):raise RuntimeError('snapshotted input changed: '+key)
def sha(path):return hashlib.sha256(snapshot(path)).hexdigest()
def snapshot_bind(path):
 data=snapshot(path);return {'path':str(path),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
def bind(path):
 data=raw(path);return {'path':str(path),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
def statid(path):
 value=path.lstat()
 if path.is_symlink() or not path.is_file():raise RuntimeError('nonregular path: '+str(path))
 return {'path':str(path),'bytes':value.st_size,'device':value.st_dev,'inode':value.st_ino,'mtime_ns':value.st_mtime_ns,'mode':value.st_mode}
def read(path):
 value=json.loads(snapshot(path))
 if not isinstance(value,dict):raise RuntimeError('metadata object changed')
 return value
def lines(path):return [json.loads(x) for x in snapshot(path).splitlines() if x.strip()]
def flags(value,label):
 if any(value.get(k) is not v for k,v in FLAGS.items()):raise RuntimeError(label+' flags changed')
def same(value,path):
 data=snapshot(path);return isinstance(value,dict) and value.get('bytes')==len(data) and value.get('sha256')==hashlib.sha256(data).hexdigest()
def module(name,path):
 data=snapshot(path);m=types.ModuleType(name);m.__file__=str(path);exec(compile(data,str(path),'exec'),m.__dict__);return m
config=read(config_path);config_sha=sha(config_path);producer=module('cache_eval_producer',code/'evaluate_phase.py');collector=module('cache_eval_collector',code/'collect_evaluation.py');inputs=producer.validate_config(config,config_path,config_sha)
collector.validate_dev_contract(inputs['data'])
if installed.get('evaluate_phase.py')!=sha(code/'evaluate_phase.py') or installed.get('collect_evaluation.py')!=sha(code/'collect_evaluation.py'):raise RuntimeError('installed evaluation code changed')
if sha(pathlib.Path(collector.__file__))!=installed.get('collect_evaluation.py'):raise RuntimeError('active collector differs from reviewed staged collector')
for name,digest in installed.items():
 path=code/name
 if not path.is_file() or path.is_symlink() or sha(path)!=digest:raise RuntimeError('installed file changed: '+name)
review=read(code/'evaluation-code-review-v1.json');review_files=review.get('files');review_names={'evaluate_phase.py','launch_evaluation.py','collect_evaluation.py','comparator.py','operate_evaluation.py'}
if set(review)!={'schema','verdict','approved','files','reviewed_by',*FLAGS} or review.get('schema')!='qwen-granite-fresh-map-initialization-fresh-dev-evaluation-code-review/v1' or review.get('verdict')!='APPROVE_FIXED_PAIRED_FRESH_MAP_EVALUATION_CODE' or review.get('approved') is not True or review.get('reviewed_by')!='/root/local_probe_review' or not isinstance(review_files,dict) or set(review_files)!=review_names:raise RuntimeError('evaluation code review changed')
flags(review,'evaluation code review')
for name in review_names:
 value=review_files[name]
 if not isinstance(value,dict) or set(value)!={'path','bytes','sha256'} or value.get('bytes')!=len(snapshot(code/name)) or value.get('sha256')!=hashlib.sha256(snapshot(code/name)).hexdigest():raise RuntimeError('evaluation code review binding changed')
exitv=read(attempt/'exit.json');launch=read(attempt/'launch.json');work=read(run/'WORK-COMPLETE.json');result=read(run/'result.json');dispatch=read(attempt/'dispatch.json')
monitor=read(attempt/'monitor-launch.json');runrow=read(run/'RUN.json')
for label,value in [('exit',exitv),('launch',launch),('dispatch',dispatch),('monitor',monitor),('result',result)]:flags(value,label)
if set(dispatch)!={'schema','monitor_pid','unix','config_sha256','output',*FLAGS} or set(monitor)!={*dispatch,'arguments'} or set(launch)!={'pid','monitor_pid','started_unix','timeout_seconds','config_sha256','cublas_workspace_config',*FLAGS} or set(exitv)!={*launch,'finished_unix','returncode','timed_out','signals_received','signals_sent','child_reaped'} or set(runrow)!={'schema','pid','started_unix','config_sha256','worker_id'} or set(work)!={'schema','pid','completed_unix','config_sha256','result','flags'}:raise RuntimeError('lifecycle fields changed')
collector.validate_monitor_arguments(monitor,config,config_path,config_sha)
result_keys={'schema','config_sha256','native_references','native_references_frozen','tensor_inventory','checkpoint_identities','seeded_controls','seeded_controls_proof','seeded_float_state_byte_identical','candidate_order','native_references_frozen_before_candidates','evaluations','resources','model_before','model_after','cleanup','strict_zero','evaluation_rows','resource_rows','native_reference_resident_cpu_bytes','native_reference_tensor_files','native_reference_file_hashes','new_tensor_files_written','historical_tensor_files_hashed','training_performed','dev_evaluation_performed',*FLAGS}
if set(result)!=result_keys:raise RuntimeError('result fields changed')
if dispatch.get('schema')!='qwen-granite-fresh-map-initialization-fresh-dev-evaluation-dispatch/v1' or monitor.get('schema')!='qwen-granite-fresh-map-initialization-fresh-dev-evaluation-monitor-launch/v1' or runrow.get('schema')!='qwen-granite-fresh-map-initialization-fresh-dev-evaluation-run/v1' or runrow.get('worker_id')!='gh200' or work.get('schema')!='qwen-granite-fresh-map-initialization-fresh-dev-evaluation-work-complete/v1' or work.get('flags')!=FLAGS or dispatch.get('output')!=str(run) or monitor.get('output')!=str(run) or not dispatch.get('config_sha256')==monitor.get('config_sha256')==launch.get('config_sha256')==exitv.get('config_sha256')==runrow.get('config_sha256')==work.get('config_sha256')==result.get('config_sha256')==config_sha or not dispatch.get('monitor_pid')==monitor.get('monitor_pid')==launch.get('monitor_pid') or not launch.get('pid')==exitv.get('pid')==runrow.get('pid')==work.get('pid') or launch.get('timeout_seconds')!=600 or launch.get('cublas_workspace_config')!=':4096:8' or any(exitv.get(k)!=launch.get(k) for k in launch) or exitv.get('returncode')!=0 or exitv.get('timed_out') is not False or exitv.get('child_reaped') is not True or exitv.get('signals_received')!=[] or exitv.get('signals_sent')!=[]:raise RuntimeError('launch lifecycle changed')
if any(type(v) is not int or v<=0 for v in (launch['pid'],launch['monitor_pid'])) or launch['pid']==launch['monitor_pid']:raise RuntimeError('lifecycle PIDs changed')
times=[dispatch['unix'],monitor['unix'],launch['started_unix'],runrow['started_unix'],work['completed_unix'],exitv['finished_unix']]
if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0 for v in times) or dispatch['unix']!=monitor['unix'] or dispatch['unix']>launch['started_unix'] or launch['started_unix']>runrow['started_unix'] or runrow['started_unix']>work['completed_unix'] or work['completed_unix']>exitv['finished_unix']:raise RuntimeError('lifecycle chronology changed')
if result.get('schema')!='qwen-granite-fresh-map-initialization-fresh-dev-evaluation-result/v1' or result.get('config_sha256')!=config_sha or result.get('evaluation_rows')!=128 or result.get('strict_zero') is not True or result.get('training_performed') is not False or result.get('dev_evaluation_performed') is not True or result.get('seeded_float_state_byte_identical') is not True or result.get('candidate_order')!=list(LABELS) or result.get('native_references_frozen_before_candidates') is not True or result.get('resource_rows')!=199 or result.get('native_reference_resident_cpu_bytes')!=805421056 or result.get('native_reference_tensor_files')!=0 or result.get('native_reference_file_hashes')!=0 or result.get('new_tensor_files_written')!=0 or result.get('historical_tensor_files_hashed')!=0:raise RuntimeError('result contract changed')
if not same(work.get('result'),run/'result.json') or work.get('config_sha256')!=config_sha:raise RuntimeError('work receipt changed')
if not same(result.get('cleanup'),run/'cleanup.json') or not same(result.get('model_before'),run/'model-before.json') or not same(result.get('model_after'),run/'model-after.json') or not same(result.get('resources'),run/'resources.jsonl') or not same(result.get('checkpoint_identities'),run/'checkpoint-identities.json') or not same(result.get('tensor_inventory'),run/'tensor-inventory.json') or not same(result.get('native_references_frozen'),run/'native/NATIVE-REFERENCES-FROZEN.json') or not same(result.get('seeded_controls_proof'),run/'evaluation/seeded-controls-proof.json'):raise RuntimeError('result metadata binding changed')
if read(run/'cleanup.json')!={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}:raise RuntimeError('strict-zero cleanup changed')
if raw(run/'model-before.json')!=raw(run/'model-after.json'):raise RuntimeError('Granite model changed')
checkpoint_identity=read(run/'checkpoint-identities.json')
flags(checkpoint_identity,'checkpoint identities')
if checkpoint_identity.get('schema')!='qwen-granite-fresh-map-initialization-fresh-dev-evaluation-checkpoint-identities/v1':raise RuntimeError('checkpoint identity schema changed')
if checkpoint_identity.get('unchanged') is not True or checkpoint_identity.get('before')!=checkpoint_identity.get('after') or checkpoint_identity.get('before')!=inputs['checkpoint_stats']:raise RuntimeError('checkpoint identities changed')
source_stats=[]
for case in inputs['dev']:
 record=inputs['source_by_id'][case['id']];observed=statid(pathlib.Path(record['file']['path']))
 if observed!=record.get('stat_identity'):raise RuntimeError('source stat identity changed')
 source_stats.append(observed)
if len(source_stats)!=64 or len({(row['device'],row['inode']) for row in source_stats})!=64:raise RuntimeError('source inventory changed')
refs_path=pathlib.Path(result['native_references']['path']);refs=read(refs_path);dev_records=refs.get('records')
if refs_path!=run/'native/references.json':raise RuntimeError('native reference path changed')
if not same(result['native_references'],refs_path):raise RuntimeError('native manifest binding changed')
if refs.get('schema')!='qwen-granite-fresh-map-initialization-fresh-dev-native-reference-manifest/v1' or not isinstance(dev_records,list) or len(dev_records)!=64:raise RuntimeError('DEV native manifest changed')
if [r.get('case_id') for r in dev_records]!=[c['id'] for c in inputs['dev']]:raise RuntimeError('native reference order changed')
dev_by_id={row['case_id']:row for row in dev_records};collector.validate_native_inventory(attempt,dev_records)
evaluations=result.get('evaluations');cases=inputs['dev'];native_by_id=dev_by_id
if not isinstance(evaluations,dict) or set(evaluations)!=set(LABELS):raise RuntimeError('candidate inventory changed')
for label in LABELS:
  meta=evaluations[label];flags(meta,label)
  meta_keys={'label','rows','measurements','adapter_before','adapter_after','adapter_frozen','evaluation_seconds','case_ids',*FLAGS}
  if set(meta)!=meta_keys or isinstance(meta.get('evaluation_seconds'),bool) or not isinstance(meta.get('evaluation_seconds'),(int,float)) or not math.isfinite(meta['evaluation_seconds']) or meta['evaluation_seconds']<=0:raise RuntimeError('candidate metadata fields changed')
  if meta.get('label')!=label or meta.get('rows')!=64 or meta.get('case_ids')!=[case['id'] for case in cases] or meta.get('adapter_frozen') is not True:raise RuntimeError('candidate metadata changed')
  before=pathlib.Path(meta['adapter_before']['path']);after=pathlib.Path(meta['adapter_after']['path']);measure_path=pathlib.Path(meta['measurements']['path'])
  if before!=run/'evaluation'/f'{label}-adapter-before.json' or after!=run/'evaluation'/f'{label}-adapter-after.json' or measure_path!=run/'evaluation'/f'{label}-measurements.jsonl':raise RuntimeError('candidate evidence path changed')
  if not same(meta['adapter_before'],before) or not same(meta['adapter_after'],after) or not same(meta['measurements'],measure_path):raise RuntimeError('candidate metadata binding changed')
  if raw(before)!=raw(after):raise RuntimeError('adapter changed')
  measured=lines(measure_path)
  if len(measured)!=64:raise RuntimeError('measurement count changed')
  for case,row in zip(cases,measured,strict=True):
   donor_id=inputs['donor'][case['id']];donor_case=next(item for item in cases if item['id']==donor_id)
   collector.validate_measurement_row(row,case,donor_id,donor_case=donor_case,scope='dev',selection=None,native_reference=native_by_id[case['id']]['memory_reference'])
   collector.validate_token_proofs(native_by_id[case['id']],row,case,launch_pid=launch['pid'],target_artifact=producer.TARGET_ARTIFACT)
seeded=result.get('seeded_controls');seeded_proof=read(run/'evaluation/seeded-controls-proof.json')
if not isinstance(seeded,dict) or set(seeded)!=set(LABELS):raise RuntimeError('seeded control inventory changed')
seeded_pairs={}
for label in LABELS:
 control=seeded[label];expected_mapping=producer.MAPPINGS[label]
 if not isinstance(control,dict) or set(control)!={'mapping','mapping_sha256','floating_state_sha256','before','after','frozen','optimizer_constructed'} or control.get('mapping')!=expected_mapping or control.get('mapping_sha256')!=producer.canonical(expected_mapping) or control.get('frozen') is not True or control.get('optimizer_constructed') is not False:raise RuntimeError('seeded control changed')
 before=run/'evaluation'/f'seeded-{label}-before.json';after=run/'evaluation'/f'seeded-{label}-after.json'
 if not same(control.get('before'),before) or not same(control.get('after'),after) or raw(before)!=raw(after):raise RuntimeError('seeded control manifest changed')
 seeded_pairs[label]=(read(before),read(after))
if seeded[LABELS[0]]['floating_state_sha256']!=seeded[LABELS[1]]['floating_state_sha256'] or seeded[LABELS[0]]['mapping']==seeded[LABELS[1]]['mapping']:raise RuntimeError('seeded FLOAT/map proof changed')
admission=read(run/'admission.json');controls=read(run/'runtime-controls.json');resources=lines(run/'resources.jsonl');freeze=read(run/'native/NATIVE-REFERENCES-FROZEN.json');inventory=read(run/'tensor-inventory.json');cuda=config['cuda']
collector.validate_runtime_evidence(admission=admission,controls=controls,resources=resources,launch_pid=launch['pid'],config=config,result=result,native_manifest=refs,native_freeze=freeze,tensor_inventory=inventory,seeded_controls=seeded_pairs,seeded_proof=seeded_proof,run_started_unix=runrow['started_unix'],work_completed_unix=work['completed_unix'])
if not same(freeze.get('manifest'),run/'native/references.json'):raise RuntimeError('native freeze manifest binding changed')
metadata={};metadata_bindings={}
for path in sorted(attempt.rglob('*')):
 if path.is_symlink():raise RuntimeError('symlink in attempt')
 if path.is_file() and path.suffix!='.pt':
  data=snapshot(path);name=str(path.relative_to(attempt));metadata[name]=base64.b64encode(data).decode('ascii');metadata_bindings[name]={'path':str(path),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
collector.validate_metadata_inventory(set(metadata))
pids={launch['pid'],launch['monitor_pid']}
for pid in pids:
 try:os.kill(pid,0)
 except ProcessLookupError:pass
 else:raise RuntimeError('task pid remains')
with pathlib.Path(config['lock']['path']).open('a+b') as lock:
 identity=os.fstat(lock.fileno())
 if (identity.st_dev,identity.st_ino)!=(config['lock']['device'],config['lock']['inode']):raise RuntimeError('lock identity changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw_gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=15);owners={int(parts[1].strip()) for line in raw_gpu.splitlines() if line.strip() for parts in [line.split(',')] if parts[0].strip()==cuda['gpu_uuid']}
if owners!=set(cuda['external_owner_baseline']):raise RuntimeError('GPU owner closure changed')
revalidate_snapshots()
claim=root/'evaluation-collector-once.claim'
fd=os.open(claim,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o644)
try:
 os.write(fd,(json.dumps({'config_sha256':config_sha,'installed':installed},sort_keys=True)+'\n').encode());os.fsync(fd)
finally:os.close(fd)
collector.validate_native_inventory(attempt,dev_records)
with pathlib.Path(config['lock']['path']).open('a+b') as lock:
 identity=os.fstat(lock.fileno())
 if (identity.st_dev,identity.st_ino)!=(config['lock']['device'],config['lock']['inode']):raise RuntimeError('lock changed after metadata validation')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
source_after=[statid(pathlib.Path(inputs['source_by_id'][case['id']]['file']['path'])) for case in inputs['dev']]
if source_after!=source_stats:raise RuntimeError('source identity changed during closure')
checkpoint_after=[statid(pathlib.Path(config[key]['path'])) for key in tuple(label+'_checkpoint' for label in LABELS)]
if checkpoint_after!=list(inputs['checkpoint_stats'].values()):raise RuntimeError('checkpoint identity changed during closure')
revalidate_snapshots()
raw_gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=15);owners={int(parts[1].strip()) for line in raw_gpu.splitlines() if line.strip() for parts in [line.split(',')] if parts[0].strip()==cuda['gpu_uuid']}
if owners!=set(cuda['external_owner_baseline']):raise RuntimeError('GPU owner closure changed after metadata validation')
for pid in pids:
 try:os.kill(pid,0)
 except ProcessLookupError:pass
 else:raise RuntimeError('task pid returned during closure')
receipt={'schema':'qwen-granite-fresh-map-initialization-fresh-dev-evaluation-physical-closure/v1','verdict':'PASS_FRESH_DEV_EVALUATION_PHYSICAL_CLOSURE','unix':time.time(),'config':snapshot_bind(config_path),'result':snapshot_bind(run/'result.json'),'work':snapshot_bind(run/'WORK-COMPLETE.json'),'exit':snapshot_bind(attempt/'exit.json'),'installed':installed,'metadata_validated_before_physical_closure':True,'source_files_statted':64,'source_stat_identities':source_stats,'historical_source_files_rehashed':0,'checkpoint_files_statted':2,'checkpoint_stat_identities':list(inputs['checkpoint_stats'].values()),'historical_checkpoint_files_rehashed':0,'new_native_reference_files_rehashed':0,'new_native_reference_bytes_rehashed':0,'native_reference_bindings':[],'native_reference_stat_identities':[],'task_pids_absent':sorted(pids),'original_lock_released':True,'external_owner_baseline_preserved':True,'strict_zero_cleanup':True,'contains_tensors':False,'files':metadata_bindings,**FLAGS}
signal.alarm(0);print(json.dumps({'files':metadata,'closure':receipt},sort_keys=True))
"""


def read_regular_identity(path: Path) -> tuple[bytes, tuple[int, int, int, int]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"regular file required: {path}")
        chunks: list[bytes] = []
        while True:
            block = os.read(descriptor, 8 << 20)
            if not block:
                break
            chunks.append(block)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise ValueError(f"file changed during read: {path}")
        return raw, identity(after)
    finally:
        os.close(descriptor)


def read_regular(path: Path) -> bytes:
    return read_regular_identity(path)[0]


def revalidate_identity(path: Path, expected: tuple[int, int, int, int]) -> None:
    current = path.lstat()
    observed = (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns)
    if not stat.S_ISREG(current.st_mode) or observed != expected:
        raise RuntimeError(f"trusted file identity changed: {path}")


def revalidate_response(
    path: Path, expected_raw: bytes, expected_identity: tuple[int, int, int, int]
) -> None:
    raw, identity = read_regular_identity(path)
    if identity != expected_identity or raw != expected_raw:
        raise RuntimeError("persisted collector response changed")


def raw_binding(path: Path, raw: bytes) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _json_object(raw: bytes, label: str) -> dict[str, Any]:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"{label} is not a JSON object")
    return value


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_exclusive(path: Path, raw: bytes) -> tuple[int, int]:
    temporary: Path | None = None
    staged_identity: tuple[int, int] | None = None
    linked = False
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            view = memoryview(raw)
            while view:
                written = os.write(stream.fileno(), view)
                if written <= 0:
                    raise OSError("zero-progress metadata write")
                view = view[written:]
            stream.flush()
            os.fsync(stream.fileno())
        if read_regular(temporary) != raw:
            raise OSError("metadata write verification failed")
        staged = temporary.lstat()
        staged_identity = (staged.st_dev, staged.st_ino)
        os.link(temporary, path)
        linked = True
        fsync_directory(path.parent)
        current = path.lstat()
        if (
            not stat.S_ISREG(current.st_mode)
            or (current.st_dev, current.st_ino) != staged_identity
            or read_regular(path) != raw
        ):
            raise RuntimeError("published metadata was replaced")
        return staged_identity
    except BaseException as primary:
        if linked and staged_identity is not None:
            try:
                rollback_published_file(path, staged_identity)
            except BaseException as cleanup:
                raise RuntimeError(
                    f"exclusive publication failed and rollback was incomplete: {cleanup}"
                ) from primary
        raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def rename_directory_exclusive(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    source_raw, destination_raw = os.fsencode(source), os.fsencode(destination)
    if sys.platform == "darwin":
        function = getattr(libc, "renamex_np", None)
        if function is None:
            raise RuntimeError("exclusive directory publication unsupported")
        result = function(source_raw, destination_raw, 4)
    elif sys.platform.startswith("linux"):
        function = getattr(libc, "renameat2", None)
        if function is None:
            raise RuntimeError("exclusive directory publication unsupported")
        result = function(-100, source_raw, -100, destination_raw, 1)
    else:
        raise RuntimeError("exclusive directory publication unsupported")
    if result != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(destination))


def publish_metadata_tree(
    destination: Path, decoded: Mapping[str, bytes]
) -> tuple[int, int]:
    if destination.exists():
        raise FileExistsError(f"evaluation metadata destination exists: {destination}")
    staging = Path(
        tempfile.mkdtemp(dir=destination.parent, prefix=".evaluation-metadata-")
    )
    published = False
    try:
        for name, raw in decoded.items():
            relative = Path(name)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or str(relative) != name
            ):
                raise ValueError("metadata path escaped")
            path = staging / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                view = memoryview(raw)
                while view:
                    written = os.write(stream.fileno(), view)
                    if written <= 0:
                        raise OSError("zero-progress metadata tree write")
                    view = view[written:]
                stream.flush()
                os.fsync(stream.fileno())
            if read_regular(path) != raw:
                raise OSError("metadata tree write verification failed")
        for directory in sorted(
            (item for item in staging.rglob("*") if item.is_dir()),
            key=lambda item: len(item.parts),
            reverse=True,
        ):
            fsync_directory(directory)
        fsync_directory(staging)
        value = staging.lstat()
        identity = (value.st_dev, value.st_ino)
        rename_directory_exclusive(staging, destination)
        published = True
        fsync_directory(destination.parent)
        current = destination.lstat()
        if (
            not stat.S_ISDIR(current.st_mode)
            or (current.st_dev, current.st_ino) != identity
        ):
            raise RuntimeError("published evaluation metadata tree was replaced")
        for name, raw in decoded.items():
            if read_regular(destination / name) != raw:
                raise RuntimeError("published evaluation metadata content changed")
        return identity
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)


def _expected_tree_inventory(decoded: Mapping[str, bytes]) -> set[tuple[str, str]]:
    inventory = {(name, "file") for name in decoded}
    for name in decoded:
        parent = Path(name).parent
        while str(parent) != ".":
            inventory.add((str(parent), "directory"))
            parent = parent.parent
    return inventory


def _tree_inventory(destination: Path) -> set[tuple[str, str]]:
    inventory: set[tuple[str, str]] = set()
    for path in destination.rglob("*"):
        kind = (
            "symlink"
            if path.is_symlink()
            else "directory"
            if path.is_dir()
            else "file"
            if path.is_file()
            else "other"
        )
        inventory.add((str(path.relative_to(destination)), kind))
    return inventory


def rollback_published_tree(
    destination: Path, identity: tuple[int, int], decoded: Mapping[str, bytes]
) -> None:
    if not destination.exists():
        return
    marker = tempfile.NamedTemporaryFile(dir=destination.parent, delete=False)
    quarantine = Path(marker.name)
    marker.close()
    quarantine.unlink()
    rename_directory_exclusive(destination, quarantine)
    current = quarantine.lstat()
    if (current.st_dev, current.st_ino) != identity:
        try:
            rename_directory_exclusive(quarantine, destination)
        finally:
            fsync_directory(destination.parent)
        raise RuntimeError("refusing to remove unowned evaluation metadata tree")
    if _tree_inventory(quarantine) != _expected_tree_inventory(decoded) or any(
        read_regular(quarantine / name) != raw for name, raw in decoded.items()
    ):
        rename_directory_exclusive(quarantine, destination)
        raise RuntimeError(
            "refusing to remove evaluation tree with concurrent contents"
        )
    for name in sorted(decoded, key=lambda value: len(Path(value).parts), reverse=True):
        (quarantine / name).unlink()
    for directory in sorted(
        (item for item in quarantine.rglob("*") if item.is_dir()),
        key=lambda item: len(item.parts),
        reverse=True,
    ):
        directory.rmdir()
    try:
        quarantine.rmdir()
    except OSError:
        rename_directory_exclusive(quarantine, destination)
        raise RuntimeError("refusing to remove nonempty evaluation metadata tree")
    fsync_directory(destination.parent)


def verify_published_tree(
    destination: Path,
    decoded: Mapping[str, bytes],
    identity: tuple[int, int],
) -> None:
    current = destination.lstat()
    if (
        not stat.S_ISDIR(current.st_mode)
        or (current.st_dev, current.st_ino) != identity
        or _tree_inventory(destination) != _expected_tree_inventory(decoded)
        or any(read_regular(destination / name) != raw for name, raw in decoded.items())
    ):
        raise RuntimeError("published evaluation metadata tree changed")


def rollback_published_file(path: Path, identity: tuple[int, int]) -> None:
    try:
        current = path.lstat()
    except FileNotFoundError:
        return
    if (
        not stat.S_ISREG(current.st_mode)
        or (current.st_dev, current.st_ino) != identity
    ):
        raise RuntimeError("refusing to remove unowned evaluation receipt")
    quarantine = path.with_name(f".{path.name}.rollback-{os.getpid()}-{time.time_ns()}")
    rename_directory_exclusive(path, quarantine)
    moved = quarantine.lstat()
    if not stat.S_ISREG(moved.st_mode) or (moved.st_dev, moved.st_ino) != identity:
        try:
            rename_directory_exclusive(quarantine, path)
        except OSError:
            pass
        raise RuntimeError("refusing to remove raced replacement evaluation receipt")
    quarantine.unlink()
    fsync_directory(path.parent)


def publish_collection(
    destination: Path,
    decoded: Mapping[str, bytes],
    receipt_path: Path,
    receipt_raw: bytes,
) -> None:
    destination_identity: tuple[int, int] | None = None
    receipt_identity: tuple[int, int] | None = None
    try:
        destination_identity = publish_metadata_tree(destination, decoded)
        receipt_identity = publish_exclusive(receipt_path, receipt_raw)
        verify_published_tree(destination, decoded, destination_identity)
        current_receipt = receipt_path.lstat()
        if (
            not stat.S_ISREG(current_receipt.st_mode)
            or (current_receipt.st_dev, current_receipt.st_ino) != receipt_identity
            or read_regular(receipt_path) != receipt_raw
        ):
            raise RuntimeError("published evaluation receipt changed")
    except BaseException as primary:
        cleanup_errors: list[BaseException] = []
        if receipt_identity is not None:
            try:
                rollback_published_file(receipt_path, receipt_identity)
            except BaseException as error:
                cleanup_errors.append(error)
        if destination_identity is not None:
            try:
                rollback_published_tree(destination, destination_identity, decoded)
            except BaseException as error:
                cleanup_errors.append(error)
        if cleanup_errors:
            details = "; ".join(
                f"{type(error).__name__}: {error}" for error in cleanup_errors
            )
            raise RuntimeError(
                f"publication failed and rollback was incomplete: {details}"
            ) from primary
        raise


def _bound_names(value: Any, remote_code: Path) -> set[str]:
    names: set[str] = set()
    if isinstance(value, Mapping):
        if set(value) == {"path", "bytes", "sha256"}:
            path = Path(str(value.get("path")))
            if path.parent == remote_code and path.name:
                names.add(path.name)
        else:
            for child in value.values():
                names |= _bound_names(child, remote_code)
    elif isinstance(value, list):
        for child in value:
            names |= _bound_names(child, remote_code)
    return names


def validate_config_contract(config: Mapping[str, Any], remote_root: Path) -> None:
    if (
        set(config) != TOP_KEYS
        or config.get("schema") != CONFIG_SCHEMA
        or config.get("worker_id") != "gh200"
        or config.get("seed") != 2026100222
        or config.get("timeout_seconds") != 600
        or config.get("inner_timeout_seconds") != 480
        or config.get("dimensions") != DIMENSIONS
        or config.get("cuda") != CUDA
        or config.get("parity")
        != {"argmax_matches": 64, "kl_maximum": 1e-5, "nll_delta_maximum": 1e-4}
        or config.get("tensor_budget")
        != {
            "native_reference_cpu_bytes_maximum": 1 << 30,
            "disk_reserve_bytes": 30 << 30,
        }
        or config.get("flags") != FLAGS
        or config.get("lock")
        != {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 19190451,
        }
        or set(config.get("helpers", {})) != HELPERS
        or set(config.get("code", {})) != {"driver", "launcher", "collector"}
        or config.get("output_root") != str(remote_root / "attempt-v1")
    ):
        raise ValueError("fixed evaluation config changed")
    models = config.get("models")
    if models != {
        "source": {
            "alias": "qwen3",
            "identity": "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554",
            "artifact_manifest_sha256": "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553",
            "load_dtype": "float16",
            "execution_dtype": "float32",
        },
        "target": {
            "alias": "granite",
            "identity": "ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b",
            "artifact_manifest_sha256": "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a",
            "load_dtype": "bfloat16",
            "execution_dtype": "float32",
        },
    }:
        raise ValueError("fixed evaluation model contract changed")


def validate_upload_manifest(
    raw: bytes,
    stage: Path,
    remote_code: Path,
    protocol_raw: bytes | None = None,
    snapshots: Mapping[str, bytes] | None = None,
) -> dict[str, str]:
    manifest = json.loads(raw)
    files = manifest.get("files")
    if protocol_raw is None:
        protocol_raw = read_regular(stage / "protocol-gh200-v1.json")
    config = _json_object(protocol_raw, "protocol")
    validate_config_contract(config, remote_code.parent)
    expected_names = _bound_names(config, remote_code) | {
        "historical_evaluation_config.json",
        "protocol-gh200-v1.json",
        "operate_evaluation.py",
        "evaluation-code-review-v1.json",
    }
    if (
        set(manifest)
        != {"schema", "remote_directory", "contains_tensors", "files", *FLAGS}
        or manifest.get("schema") != "selected-layer-upload/v1"
        or manifest.get("remote_directory") != str(remote_code)
        or manifest.get("contains_tensors") is not False
        or any(manifest.get(k) is not v for k, v in FLAGS.items())
        or not isinstance(files, dict)
        or set(files) != expected_names
    ):
        raise ValueError("upload manifest inventory changed")
    installed: dict[str, str] = {}
    for name, value in files.items():
        content = (
            snapshots[name] if snapshots is not None else read_regular(stage / name)
        )
        expected = raw_binding(remote_code / name, content)
        if (
            Path(name).name != name
            or not isinstance(value, Mapping)
            or dict(value) != expected
        ):
            raise ValueError("upload manifest member changed")
        installed[name] = expected["sha256"]
    review = _json_object(
        snapshots["evaluation-code-review-v1.json"]
        if snapshots is not None
        else read_regular(stage / "evaluation-code-review-v1.json"),
        "evaluation code review",
    )
    review_files = review.get("files")
    review_names = {
        "evaluate_phase.py",
        "launch_evaluation.py",
        "collect_evaluation.py",
        "comparator.py",
        "operate_evaluation.py",
    }
    if (
        set(review) != {"schema", "verdict", "approved", "files", "reviewed_by", *FLAGS}
        or review.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-code-review/v1"
        or review.get("verdict") != "APPROVE_FIXED_PAIRED_FRESH_MAP_EVALUATION_CODE"
        or review.get("approved") is not True
        or review.get("reviewed_by") != "/root/local_probe_review"
        or not isinstance(review_files, Mapping)
        or set(review_files) != review_names
        or any(review.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("evaluation code review changed")
    for staged_name in review_names:
        value = review_files[staged_name]
        raw_member = (
            snapshots[staged_name]
            if snapshots is not None
            else read_regular(stage / staged_name)
        )
        if (
            not isinstance(value, Mapping)
            or set(value) != {"path", "bytes", "sha256"}
            or Path(str(value.get("path"))).name
            not in {
                staged_name,
                "bounded_launcher.py"
                if staged_name == "launch_evaluation.py"
                else staged_name,
                "compare_fresh_map.py"
                if staged_name == "comparator.py"
                else staged_name,
            }
            or not same_content(
                value, raw_binding(Path(str(value["path"])), raw_member)
            )
        ):
            raise ValueError("evaluation code review binding changed")
    active_raw = read_regular(Path(__file__))
    if hashlib.sha256(active_raw).hexdigest() != installed["collect_evaluation.py"]:
        raise ValueError("active collector differs from staged reviewed collector")
    if {path.name for path in stage.iterdir()} != set(files) or any(
        not path.is_file() or path.is_symlink() for path in stage.iterdir()
    ):
        raise ValueError("local staged inventory changed")
    return installed


def _valid_stat(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and set(value) == {"path", "bytes", "device", "inode", "mtime_ns", "mode"}
        and isinstance(value.get("path"), str)
        and bool(value["path"])
        and all(
            type(value.get(key)) is int and value[key] >= 0
            for key in ("bytes", "device", "inode", "mtime_ns", "mode")
        )
    )


def _valid_producer_stat(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and set(value) == {"path", "bytes", "device", "inode", "mtime_ns"}
        and isinstance(value.get("path"), str)
        and bool(value["path"])
        and all(
            type(value.get(key)) is int and value[key] >= 0
            for key in ("bytes", "device", "inode", "mtime_ns")
        )
    )


def decode_remote_payload(
    raw_response: bytes, installed: Mapping[str, str], remote_root: Path
) -> tuple[dict[str, bytes], dict[str, Any]]:
    payload = json.loads(raw_response)
    transported, receipt = payload.get("files"), payload.get("closure")
    closure_keys = {
        "schema",
        "verdict",
        "unix",
        "config",
        "result",
        "work",
        "exit",
        "installed",
        "metadata_validated_before_physical_closure",
        "source_files_statted",
        "source_stat_identities",
        "historical_source_files_rehashed",
        "checkpoint_files_statted",
        "checkpoint_stat_identities",
        "historical_checkpoint_files_rehashed",
        "new_native_reference_files_rehashed",
        "new_native_reference_bytes_rehashed",
        "native_reference_bindings",
        "native_reference_stat_identities",
        "task_pids_absent",
        "original_lock_released",
        "external_owner_baseline_preserved",
        "strict_zero_cleanup",
        "contains_tensors",
        "files",
        *FLAGS,
    }
    if (
        not isinstance(transported, dict)
        or not isinstance(receipt, dict)
        or set(receipt) != closure_keys
        or set(transported) != expected_metadata_inventory()
        or set(receipt.get("files", {})) != expected_metadata_inventory()
        or receipt.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-physical-closure/v1"
        or receipt.get("verdict") != "PASS_FRESH_DEV_EVALUATION_PHYSICAL_CLOSURE"
        or receipt.get("installed") != dict(installed)
        or receipt.get("contains_tensors") is not False
        or receipt.get("metadata_validated_before_physical_closure") is not True
        or receipt.get("source_files_statted") != 64
        or receipt.get("historical_source_files_rehashed") != 0
        or receipt.get("checkpoint_files_statted") != 2
        or receipt.get("historical_checkpoint_files_rehashed") != 0
        or receipt.get("new_native_reference_files_rehashed") != 0
        or receipt.get("new_native_reference_bytes_rehashed") != 0
        or receipt.get("original_lock_released") is not True
        or receipt.get("external_owner_baseline_preserved") is not True
        or receipt.get("strict_zero_cleanup") is not True
        or any(receipt.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("metadata transport inventory changed")
    if (
        not isinstance(receipt.get("unix"), (int, float))
        or isinstance(receipt["unix"], bool)
        or not math.isfinite(receipt["unix"])
        or receipt["unix"] <= 0
        or not isinstance(receipt.get("task_pids_absent"), list)
        or len(receipt["task_pids_absent"]) != 2
        or any(type(pid) is not int or pid <= 0 for pid in receipt["task_pids_absent"])
        or len(set(receipt["task_pids_absent"])) != 2
    ):
        raise ValueError("physical closure evidence changed")
    source_stats = receipt.get("source_stat_identities")
    checkpoint_stats = receipt.get("checkpoint_stat_identities")
    native_stats = receipt.get("native_reference_stat_identities")
    native_bindings = receipt.get("native_reference_bindings")
    if (
        not isinstance(source_stats, list)
        or len(source_stats) != 64
        or not all(_valid_stat(x) for x in source_stats)
        or len({x["path"] for x in source_stats}) != 64
        or not isinstance(checkpoint_stats, list)
        or len(checkpoint_stats) != 2
        or not all(_valid_stat(x) for x in checkpoint_stats)
        or len({x["path"] for x in checkpoint_stats}) != 2
        or not isinstance(native_stats, list)
        or native_stats != []
        or not isinstance(native_bindings, list)
        or native_bindings != []
    ):
        raise ValueError("physical stat closure changed")
    remote_attempt = remote_root / "attempt-v1"
    expected_bindings = {
        "config": remote_root / "code-v1/protocol-gh200-v1.json",
        "result": remote_attempt / "run-v1/result.json",
        "work": remote_attempt / "run-v1/WORK-COMPLETE.json",
        "exit": remote_attempt / "exit.json",
    }
    for key, path in expected_bindings.items():
        value = receipt.get(key)
        if (
            not isinstance(value, Mapping)
            or set(value) != {"path", "bytes", "sha256"}
            or value.get("path") != str(path)
            or type(value.get("bytes")) is not int
            or value["bytes"] <= 0
            or not isinstance(value.get("sha256"), str)
            or len(value["sha256"]) != 64
        ):
            raise ValueError("closure binding changed")
    if receipt["config"]["sha256"] != installed.get("protocol-gh200-v1.json"):
        raise ValueError("closure config binding changed")
    decoded: dict[str, bytes] = {}
    for name, encoded in transported.items():
        relative = Path(name)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or str(relative) != name
            or not isinstance(encoded, str)
        ):
            raise ValueError("metadata transport encoding changed")
        raw = base64.b64decode(encoded, validate=True)
        expected = receipt["files"].get(name)
        if not isinstance(expected, Mapping) or expected != raw_binding(
            remote_attempt / relative, raw
        ):
            raise ValueError("metadata transport changed")
        decoded[name] = raw
    for key, name in {
        "result": "run-v1/result.json",
        "work": "run-v1/WORK-COMPLETE.json",
        "exit": "exit.json",
    }.items():
        if receipt[key] != receipt["files"][name]:
            raise ValueError("closure metadata binding changed")
    return decoded, receipt


def validate_decoded_metadata(
    decoded: Mapping[str, bytes],
    receipt: Mapping[str, Any],
    config_raw: bytes,
    remote_root: Path,
    bound_metadata: Mapping[str, bytes],
) -> None:
    """Replay the remote scientific checks using only transported metadata bytes.

    The replay cannot access a tensor or a remote path. Physical identities come
    from the independently checked closure and are compared with frozen anchors.
    """
    validate_metadata_inventory(set(decoded))
    config = json.loads(config_raw)
    if not isinstance(config, Mapping):
        raise ValueError("local replay protocol changed")
    validate_config_contract(config, remote_root)
    code = remote_root / "code-v1"
    attempt = remote_root / "attempt-v1"
    run = attempt / "run-v1"
    config_path = code / "protocol-gh200-v1.json"
    config_sha = hashlib.sha256(config_raw).hexdigest()
    if receipt["config"] != raw_binding(config_path, config_raw):
        raise ValueError("local replay config changed")

    def input_json(key: str) -> dict[str, Any]:
        reference = config[key]
        raw = bound_metadata.get(key)
        if not isinstance(raw, bytes) or not same_content(
            reference, raw_binding(Path(reference["path"]), raw)
        ):
            raise ValueError("local replay input changed: " + key)
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("local replay input object changed")
        return value

    evaluator_raw = bound_metadata.get("__evaluate_phase__")
    if not isinstance(evaluator_raw, bytes):
        raise ValueError("local replay evaluator source missing")
    evaluator_namespace: dict[str, Any] = {"__file__": str(code / "evaluate_phase.py")}
    exec(compile(evaluator_raw, "<reviewed-evaluator>", "exec"), evaluator_namespace)

    def offline_bound_bytes(record: Mapping[str, Any]) -> tuple[Path, bytes]:
        matches = [
            raw
            for key, raw in bound_metadata.items()
            if not key.startswith("__")
            and same_content(record, raw_binding(Path(record["path"]), raw))
        ]
        if len(matches) != 1:
            raise ValueError("local replay bound input was absent or ambiguous")
        return Path(str(record["path"])), matches[0]

    stat_by_path = {
        row["path"]: row
        for kind in ("source_stat_identities", "checkpoint_stat_identities")
        for row in receipt[kind]
    }
    evaluator_namespace["bound_bytes"] = offline_bound_bytes
    evaluator_namespace["stat_check"] = lambda record: Path(str(record["path"]))
    evaluator_namespace["stat_identity"] = lambda path: stat_by_path[str(path)]
    prerequisites = evaluator_namespace["validate_prerequisites"](config)

    data = input_json("data")
    cases, donors = validate_dev_contract(data)
    source = input_json("source_manifest")
    records = source.get("records")
    if (
        source.get("schema")
        != "qwen-granite-fresh-map-initialization-source-combined-manifest/v1"
        or not isinstance(records, list)
        or [row.get("case_id") for row in records] != [row["id"] for row in cases]
        or any(not _valid_producer_stat(row.get("stat_identity")) for row in records)
        or any(
            {
                key: observed[key]
                for key in ("path", "bytes", "device", "inode", "mtime_ns")
            }
            != row["stat_identity"]
            for row, observed in zip(
                records, receipt["source_stat_identities"], strict=True
            )
        )
    ):
        raise ValueError("local replay source anchors changed")
    anchor = input_json("checkpoint_stat_identities")
    keys = tuple(f"{label}_checkpoint" for label in LABELS)
    if (
        anchor.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-checkpoint-stat-anchors/v1"
        or anchor.get("training_physical_closure_sha256")
        != config["training_physical_closure"]["sha256"]
        or anchor.get("historical_files_hashed") != 0
        or anchor.get("files") != receipt["checkpoint_stat_identities"]
        or [item["path"] for item in anchor["files"]]
        != [config[key]["path"] for key in keys]
    ):
        raise ValueError("local replay checkpoint anchors changed")
    model = input_json("accepted_target_model_manifest")
    if json.loads(decoded["run-v1/model-before.json"]) != model:
        raise ValueError("local replay Granite model manifest changed")
    inputs = {
        "data": data,
        "dev": cases,
        "donor": donors,
        "source_by_id": {
            row["case_id"]: {**row, "stat_identity": observed}
            for row, observed in zip(
                records, receipt["source_stat_identities"], strict=True
            )
        },
        "checkpoint_stats": dict(zip(keys, anchor["files"], strict=True)),
    }
    if (
        prerequisites["data"] != data
        or prerequisites["dev"] != cases
        or prerequisites["donor"] != donors
        or prerequisites["source_by_id"] != inputs["source_by_id"]
        or prerequisites["checkpoint_stats"] != inputs["checkpoint_stats"]
    ):
        raise ValueError("local replay accepted prerequisite semantics changed")
    snapshots = {str(attempt / name): value for name, value in decoded.items()}
    snapshots[str(config_path)] = config_raw
    identities = {
        item["path"]: item
        for kind in (
            "source_stat_identities",
            "checkpoint_stat_identities",
            "native_reference_stat_identities",
        )
        for item in receipt[kind]
    }

    def snapshot(path: Path) -> bytes:
        try:
            return snapshots[str(path)]
        except KeyError as error:
            raise ValueError("local replay attempted an untransported path") from error

    def read(path: Path) -> dict[str, Any]:
        value = json.loads(snapshot(path))
        if not isinstance(value, dict):
            raise ValueError("local replay metadata object changed")
        return value

    def same(value: Mapping[str, Any], path: Path) -> bool:
        return value == raw_binding(path, snapshot(path))

    def flags(value: Mapping[str, Any], label: str) -> None:
        if any(value.get(key) is not expected for key, expected in FLAGS.items()):
            raise ValueError(label + " flags changed")

    def native_inventory(_attempt: Path, records: list[Mapping[str, Any]]) -> None:
        validate_native_inventory(Path("/__offline_no_files__"), records)

    collector = SimpleNamespace(
        validate_native_inventory=native_inventory,
        validate_measurement_row=validate_measurement_row,
        validate_token_proofs=validate_token_proofs,
        validate_runtime_evidence=validate_runtime_evidence,
        validate_monitor_arguments=validate_monitor_arguments,
    )
    namespace: dict[str, Any] = {
        "pathlib": __import__("pathlib"),
        "math": math,
        "read": read,
        "raw": snapshot,
        "same": same,
        "flags": flags,
        "lines": lambda path: [
            json.loads(row) for row in snapshot(path).splitlines() if row.strip()
        ],
        "statid": lambda path: identities[str(path)],
        "config": config,
        "config_sha": config_sha,
        "config_path": config_path,
        "attempt": attempt,
        "run": run,
        "inputs": inputs,
        "collector": collector,
        "producer": SimpleNamespace(
            TARGET_ARTIFACT=config["models"]["target"]["artifact_manifest_sha256"],
            MAPPINGS=MAPPINGS,
            canonical=canonical,
        ),
        "FLAGS": FLAGS,
        "LABELS": LABELS,
    }
    start = REMOTE_CHECK.index("exitv=read(attempt/'exit.json')")
    stop = REMOTE_CHECK.index("metadata={};metadata_bindings={}")
    exec(
        compile(REMOTE_CHECK[start:stop], "<local-evaluation-metadata-replay>", "exec"),
        namespace,
    )
    if set(receipt["task_pids_absent"]) != {
        namespace["launch"]["pid"],
        namespace["launch"]["monitor_pid"],
    }:
        raise ValueError("local replay physical process closure changed")
    if receipt["native_reference_bindings"] != []:
        raise ValueError("local replay unexpectedly hashed native tensors")


def staged_replay_inputs(
    config: Mapping[str, Any], stage: Path, snapshots: Mapping[str, bytes] | None = None
) -> dict[str, bytes]:
    values: dict[str, bytes] = {}
    for key in (
        "data",
        "data_acceptance",
        "capture_acceptance",
        "capture_result",
        "capture_physical_closure",
        "source_manifest",
        "training_acceptance",
        "training_result",
        "training_physical_closure",
        f"{LABELS[0]}_metadata",
        f"{LABELS[1]}_metadata",
        "checkpoint_stat_identities",
        "accepted_target_model_manifest",
        "proposal",
        "proposal_review",
    ):
        record = config[key]
        path = stage / Path(record["path"]).name
        raw = snapshots[path.name] if snapshots is not None else read_regular(path)
        if not same_content(record, raw_binding(path, raw)):
            raise ValueError("staged replay metadata changed: " + key)
        values[key] = raw
    evaluator_name = Path(config["code"]["driver"]["path"]).name
    evaluator_raw = (
        snapshots[evaluator_name]
        if snapshots is not None
        else read_regular(stage / evaluator_name)
    )
    if not same_content(
        config["code"]["driver"],
        raw_binding(Path(config["code"]["driver"]["path"]), evaluator_raw),
    ):
        raise ValueError("staged replay evaluator binding changed")
    values["__evaluate_phase__"] = evaluator_raw
    return values


def claim_payload(
    installed: Mapping[str, str], config_raw: bytes, remote_root: Path
) -> bytes:
    value = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-local-collector-claim/v1",
        "collector_sha256": sha256(Path(__file__)),
        "config": raw_binding(
            remote_root / "code-v1/protocol-gh200-v1.json", config_raw
        ),
        "installed": dict(installed),
        **FLAGS,
    }
    return (json.dumps(value, sort_keys=True) + "\n").encode()


def read_claim(path: Path, expected: bytes) -> tuple[int, int, int, int]:
    raw, identity = read_regular_identity(path)
    if raw != expected:
        raise RuntimeError("collector durable claim changed")
    return identity


def record_failure(error_path: Path, failure: BaseException) -> None:
    def bounded(name: str) -> str | None:
        value = getattr(failure, name, None)
        if value is None:
            return None
        if isinstance(value, bytes):
            value = value.decode("utf8", errors="replace")
        return str(value)[-65536:]

    raw = (
        json.dumps(
            {
                "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-collector-error/v1",
                "error_type": type(failure).__name__,
                "returncode": getattr(failure, "returncode", None),
                "stdout_tail": bounded("stdout"),
                "stderr_tail": bounded("stderr"),
                "collector_sha256": sha256(Path(__file__)),
                **FLAGS,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode()
    publish_exclusive(error_path, raw)


def _collect() -> None:
    import operate_evaluation  # pyright: ignore[reportMissingImports]

    destination = ROOT / "retrieved-evaluation-v1"
    receipt_path = ROOT / "evaluation-physical-closure-v1.json"
    error_path = ROOT / "evaluation-collector-error-v1.json"
    recovery_path = ROOT / "evaluation-collector-response-v1.json"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("evaluation collection output already exists")
    remote_root = Path(str(operate_evaluation.REMOTE))
    stage = ROOT / "upload-v1"
    manifest_path = ROOT / "upload-manifest-v1.json"
    manifest_raw, manifest_identity = read_regular_identity(manifest_path)
    manifest = _json_object(manifest_raw, "upload manifest")
    files = manifest.get("files")
    if not isinstance(files, Mapping):
        raise ValueError("upload manifest files changed")
    snapshots: dict[str, bytes] = {}
    identities: dict[str, tuple[int, int, int, int]] = {}
    for name in files:
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError("upload manifest name changed")
        snapshots[name], identities[name] = read_regular_identity(stage / name)
    config_raw = snapshots.get("protocol-gh200-v1.json")
    if not isinstance(config_raw, bytes):
        raise ValueError("protocol missing from upload")
    config = _json_object(config_raw, "protocol")
    installed = validate_upload_manifest(
        manifest_raw,
        stage,
        remote_root / "code-v1",
        config_raw,
        snapshots,
    )
    claim_path = ROOT / "evaluation-collector-once.claim"
    if recovery_path.exists() and not claim_path.exists():
        raise RuntimeError("collector response exists without durable claim")
    expected_claim = claim_payload(installed, config_raw, remote_root)
    if recovery_path.exists():
        claim_identity = read_claim(claim_path, expected_claim)
        raw_response, response_identity = read_regular_identity(recovery_path)
    else:
        if claim_path.exists():
            raise RuntimeError("collector claim exists without persisted response")
        publish_exclusive(claim_path, expected_claim)
        claim_identity = read_claim(claim_path, expected_claim)
        try:
            response = operate_evaluation.transport()._remote_python(
                "gh200",
                REMOTE_CHECK,
                [str(remote_root), json.dumps(installed)],
                timeout=600,
            )
        except BaseException as failure:
            record_failure(error_path, failure)
            raise RuntimeError(f"evaluation closure failed; see {error_path}") from None
        stdout = response.stdout
        raw_response = stdout if isinstance(stdout, bytes) else stdout.encode()
        publish_exclusive(recovery_path, raw_response)
        persisted, response_identity = read_regular_identity(recovery_path)
        if persisted != raw_response:
            raise RuntimeError("persisted collector response changed")
    decoded, receipt = decode_remote_payload(raw_response, installed, remote_root)
    revalidate_response(recovery_path, raw_response, response_identity)
    validate_decoded_metadata(
        decoded,
        receipt,
        config_raw,
        remote_root,
        staged_replay_inputs(config, stage, snapshots),
    )
    revalidate_identity(manifest_path, manifest_identity)
    for name, identity in identities.items():
        revalidate_identity(stage / name, identity)
    revalidate_identity(claim_path, claim_identity)
    revalidate_response(recovery_path, raw_response, response_identity)
    receipt_raw = (
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    publish_collection(destination, decoded, receipt_path, receipt_raw)
    revalidate_response(recovery_path, raw_response, response_identity)
    print(
        json.dumps(
            {"verdict": receipt["verdict"], "files": len(receipt["files"])},
            sort_keys=True,
        )
    )


def main() -> None:
    _collect()


if __name__ == "__main__":
    main()
