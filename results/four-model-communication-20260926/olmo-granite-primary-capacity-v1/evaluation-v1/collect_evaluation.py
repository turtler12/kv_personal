"""Collect evaluation metadata and physically close exactly 64 new native tensors.

The remote checker validates all metadata before it hashes any new tensor. Historical
source-cache and checkpoint tensors are stat-only and never transported.
"""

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
    "fixed_primary_control_endpoint_02048",
    "independent_rank64_treatment_endpoint_02048",
)

ARMS = {
    "native_cached",
    "mapped_correct_source",
    "physical_source_zero",
    "within_bucket_wrong_source",
    "seeded_untrained",
}
LOCAL_REPLAY_BINDINGS = (
    "fresh_dev_cases",
    "source_manifest",
    "checkpoint_stat_identities",
    "accepted_target_model_manifest",
)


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


def validate_native_stat_closure(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    declared: Mapping[str, Any],
    observed: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind one new native hash to an unchanged regular-file identity."""
    stat_keys = {"path", "bytes", "device", "inode", "mtime_ns"}
    if (
        set(before) != stat_keys
        or set(after) != stat_keys
        or before != after
        or not same_content(declared, observed)
        or before.get("path") != observed.get("path")
        or before.get("bytes") != observed.get("bytes")
    ):
        raise ValueError("native tensor identity changed during closure")
    return dict(after)


def validate_historical_stat_closure(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    accepted: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate one historical tensor by stat identity without hashing bytes."""
    stat_keys = {"path", "bytes", "device", "inode", "mtime_ns"}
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
        proof = arm["evidence"].get("suffix_proof")
        trace = arm["evidence"].get("suffix_trace")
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
        evidence = arm["evidence"]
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
            if (
                evidence.get("source_case_id") != case["id"]
                or control.get("control") != "correct_source"
                or control.get("source_case_id") != case["id"]
                or control.get("recipient_case_id") != case["id"]
            ):
                raise ValueError("correct source changed")
        elif name == "physical_source_zero":
            zero = evidence.get("control_proof", {})
            if (
                evidence.get("source_case_id") != case["id"]
                or zero.get("control") != "physical_pre_adapter_source_zero"
                or zero.get("nonzero_values") != 0
                or zero.get("applied_before_adapter") is not True
            ):
                raise ValueError("physical pre-adapter source-zero proof changed")
        elif name == "within_bucket_wrong_source":
            control = evidence.get("control_proof", {})
            if (
                evidence.get("source_case_id") != donor_id
                or control.get("control") != "mismatched_shuffled_source"
                or control.get("wrong_source_case_id") != donor_id
                or control.get("recipient_case_id") != case["id"]
            ):
                raise ValueError("wrong source changed")
        elif name == "seeded_untrained":
            control = evidence.get("control_proof", {})
            if (
                evidence.get("source_case_id") != case["id"]
                or control.get("control") != "correct_source"
            ):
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
    trace = native.get("trace")
    proof = native.get("execution_proof")
    if not isinstance(trace, list) or len(trace) != 1 or not isinstance(proof, Mapping):
        raise ValueError("native proof changed")
    event = trace[0]
    consumed = proof.get("consumed_input_ids")
    targets = proof.get("target_ids")
    prefix_count = target["prefix_ids"]["count"]
    if (
        not isinstance(consumed, list)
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
            not isinstance(consumed, list)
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
        ):
            raise ValueError("cached suffix token proof changed")
    native_evidence = measurement["arms"]["native_cached"]["evidence"]
    prefix = native_evidence.get("prefix_proof")
    prefix_trace = native_evidence.get("prefix_trace")
    prefix_ids = (
        prefix.get("consumed_input_ids") if isinstance(prefix, Mapping) else None
    )
    if (
        native_evidence.get("frozen_native_reference") != native.get("file")
        or not isinstance(prefix_ids, list)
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
    ):
        raise ValueError("native prefix token proof changed")


def validate_native_inventory(attempt: Path, declared: list[Path]) -> None:
    """Reject an extra/omitted/symlinked .pt before any tensor hashing."""
    declared_resolved: set[Path] = set()
    native_root = (attempt / "run-v1/native").resolve()
    for path in declared:
        if path.is_symlink() or not path.is_file():
            raise ValueError("declared native tensor is not a regular file")
        resolved = path.resolve()
        if not resolved.is_relative_to(native_root):
            raise ValueError("native tensor escaped native subtree")
        declared_resolved.add(resolved)
    observed: set[Path] = set()
    for path in attempt.rglob("*.pt"):
        if path.is_symlink() or not path.is_file():
            raise ValueError("symlink or nonregular tensor in attempt")
        observed.add(path.resolve())
    if len(declared_resolved) != 64 or observed != declared_resolved:
        raise ValueError(
            "physical .pt inventory differs from exactly 64 declared natives"
        )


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
        "run-v1/evaluation/seeded-untrained-before.json",
        "run-v1/evaluation/seeded-untrained-after.json",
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
    names.add(f"run-v1/evaluation/{LABELS[1]}-branch-contributions.jsonl")
    return names


def validate_metadata_inventory(names: set[str]) -> None:
    if names != expected_metadata_inventory():
        raise ValueError("exact metadata inventory changed")


def validate_branch_contributions(
    rows: list[Mapping[str, Any]],
    summary: Mapping[str, Any],
    cases: list[Mapping[str, Any]],
) -> None:
    if len(rows) != 64 or [row.get("case_id") for row in rows] != [
        case["id"] for case in cases
    ]:
        raise ValueError("branch contribution case order changed")
    norms = []
    for row in rows:
        norm = row.get("norm")
        if (
            set(row) != {"case_id", "norm", "units", "finite", "nonzero", *FLAGS}
            or isinstance(norm, bool)
            or not isinstance(norm, (int, float))
            or not math.isfinite(norm)
            or norm <= 0
            or row.get("units") != "scaled_target_cache_l2"
            or row.get("finite") is not True
            or row.get("nonzero") is not True
            or any(row.get(key) is not value for key, value in FLAGS.items())
        ):
            raise ValueError("branch contribution execution evidence changed")
        norms.append(norm)
    if summary != {
        "cases": 64,
        "units": "scaled_target_cache_l2",
        "minimum_norm": min(norms),
        "maximum_norm": max(norms),
        "all_finite": True,
        "all_nonzero": True,
    }:
        raise ValueError("branch contribution summary changed")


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
    seeded_before: Mapping[str, Any],
    seeded_after: Mapping[str, Any],
    run_started_unix: float,
    work_completed_unix: float,
) -> None:
    """Validate the complete resource/control proof before any tensor hash."""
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
        != "olmo-granite-primary-capacity-evaluation-runtime-controls/v1"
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
        != "olmo-granite-primary-capacity-evaluation-admission/v1"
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
        or host["available_bytes"] < cuda["minimum_host_available_bytes"]
        or min(host.values()) < 0
        or host["process_rss_bytes"] > cuda["process_rss_ceiling_bytes"]
        or not isinstance(processes, list)
        or len(processes) != 1
        or not isinstance(processes[0], Mapping)
        or set(processes[0]) != {"pid", "used_bytes"}
        or processes[0].get("pid") != cuda["protected_pid"]
        or type(processes[0].get("used_bytes")) is not int
        or processes[0]["used_bytes"] < 0
        or admission.get("own_bytes") != 0
        or type(admission.get("free_disk_bytes")) is not int
        or admission["free_disk_bytes"] < sum(config["tensor_budget"].values())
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
            or len(row_processes) != 2
            or any(
                not isinstance(process, Mapping)
                or set(process) != {"pid", "used_bytes"}
                or type(process.get("pid")) is not int
                or process["pid"] <= 0
                or type(process.get("used_bytes")) is not int
                or process["used_bytes"] < 0
                for process in row_processes
            )
            or {process["pid"] for process in row_processes}
            != {cuda["protected_pid"], launch_pid}
            or row.get("own_bytes")
            != next(
                process["used_bytes"]
                for process in row_processes
                if process["pid"] == launch_pid
            )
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
    if (
        native_manifest.get("schema")
        != "olmo-granite-primary-capacity-native-reference-manifest/v1"
        or not isinstance(records, list)
        or len(records) != 64
        or native_manifest.get("files") != 64
        or native_manifest.get("bytes")
        != sum(record.get("file", {}).get("bytes", -1) for record in records)
        or any(native_manifest.get(key) is not value for key, value in FLAGS.items())
        or native_freeze.get("schema")
        != "olmo-granite-primary-capacity-native-references-frozen/v1"
        or native_freeze.get("cases") != 64
        or native_freeze.get("bytes") != native_manifest.get("bytes")
        or native_freeze.get("candidate_evaluation_observed") is not False
        or any(native_freeze.get(key) is not value for key, value in FLAGS.items())
        or tensor_inventory.get("schema")
        != "olmo-granite-primary-capacity-evaluation-tensor-inventory/v1"
        or tensor_inventory.get("files") != 64
        or tensor_inventory.get("bytes") != native_manifest.get("bytes")
        or tensor_inventory.get("records")
        != [{"case_id": row.get("case_id"), "file": row.get("file")} for row in records]
        or any(tensor_inventory.get(key) is not value for key, value in FLAGS.items())
        or seeded_before != seeded_after
        or result.get("seeded_untrained_frozen") is not True
    ):
        raise ValueError("native freeze, inventory, or seeded control changed")


# This checker is sent to the already-authorized H100. It deliberately performs
# metadata, lifecycle, stat-identity, and exact .pt inventory checks before sha256.
# Frozen remote checker: validate all metadata/stat identities before hashing natives.
REMOTE_CHECK = r"""
import base64,fcntl,hashlib,json,math,os,pathlib,signal,subprocess,sys,time,types
root=pathlib.Path(sys.argv[1]);installed=json.loads(sys.argv[2]);code=root/'code-v1';attempt=root/'attempt-v1';run=attempt/'run-v1';config_path=code/'protocol-h100-v1.json'
FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False};LABELS=('fixed_primary_control_endpoint_02048','independent_rank64_treatment_endpoint_02048')
def timeout(_s,_f):raise TimeoutError('evaluation physical closure exceeded 600 seconds')
signal.signal(signal.SIGALRM,timeout);signal.alarm(600)
def raw(path):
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
  return data
 finally:os.close(fd)
snapshot_cache={}
def snapshot(path):
 key=str(path)
 if key not in snapshot_cache:snapshot_cache[key]=raw(path)
 return snapshot_cache[key]
def sha(path):return hashlib.sha256(snapshot(path)).hexdigest()
def snapshot_bind(path):
 data=snapshot(path);return {'path':str(path),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
def bind(path):
 data=raw(path);return {'path':str(path),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
def statid(path):
 value=path.lstat()
 if path.is_symlink() or not path.is_file():raise RuntimeError('nonregular path: '+str(path))
 return {'path':str(path),'bytes':value.st_size,'device':value.st_dev,'inode':value.st_ino,'mtime_ns':value.st_mtime_ns}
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
config=read(config_path);config_sha=sha(config_path);producer=module('primary_capacity_eval_producer',code/'evaluate_phase.py');collector=module('primary_capacity_eval_collector',code/'collect_evaluation.py');inputs=producer.validate_config(config,config_path,config_sha)
collector.validate_dev_contract(inputs['data'])
if installed.get('evaluate_phase.py')!=sha(code/'evaluate_phase.py') or installed.get('collect_evaluation.py')!=sha(code/'collect_evaluation.py'):raise RuntimeError('installed evaluation code changed')
for name,digest in installed.items():
 path=code/name
 if not path.is_file() or path.is_symlink() or sha(path)!=digest:raise RuntimeError('installed file changed: '+name)
exitv=read(attempt/'exit.json');launch=read(attempt/'launch.json');work=read(run/'WORK-COMPLETE.json');result=read(run/'result.json');dispatch=read(attempt/'dispatch.json')
monitor=read(attempt/'monitor-launch.json');runrow=read(run/'RUN.json')
for label,value in [('exit',exitv),('launch',launch),('dispatch',dispatch),('monitor',monitor),('result',result)]:flags(value,label)
if set(dispatch)!={'schema','monitor_pid','unix','config_sha256','output',*FLAGS} or set(monitor)!={*dispatch,'arguments'} or set(launch)!={'pid','monitor_pid','started_unix','timeout_seconds','config_sha256','cublas_workspace_config',*FLAGS} or set(exitv)!={*launch,'finished_unix','returncode','timed_out','signals_received','signals_sent','child_reaped'} or set(runrow)!={'schema','pid','started_unix','config_sha256','worker_id'} or set(work)!={'schema','pid','completed_unix','config_sha256','result','flags'}:raise RuntimeError('lifecycle fields changed')
result_keys={'schema','config_sha256','native_references','native_references_frozen','tensor_inventory','checkpoint_identities','seeded_untrained_before','seeded_untrained_after','seeded_untrained_frozen','candidate_order','native_references_frozen_before_candidates','evaluations','resources','model_before','model_after','cleanup','strict_zero','evaluation_rows','training_performed','dev_evaluation_performed',*FLAGS}
if set(result)!=result_keys:raise RuntimeError('result fields changed')
expected_monitor_arguments=['/home/ubuntu/model-mesh-20260926/runtime/bin/python',str(code/'launch_evaluation.py'),'--config',str(config_path),'--config-sha256',config_sha,'--monitor']
if dispatch.get('schema')!='olmo-granite-primary-capacity-evaluation-dispatch/v1' or monitor.get('schema')!='olmo-granite-primary-capacity-evaluation-monitor-launch/v1' or monitor.get('arguments')!=expected_monitor_arguments or runrow.get('schema')!='olmo-granite-primary-capacity-evaluation-run/v1' or runrow.get('worker_id')!='h100' or work.get('schema')!='olmo-granite-primary-capacity-evaluation-work-complete/v1' or work.get('flags')!=FLAGS or dispatch.get('output')!=str(run) or monitor.get('output')!=str(run) or not dispatch.get('config_sha256')==monitor.get('config_sha256')==launch.get('config_sha256')==exitv.get('config_sha256')==runrow.get('config_sha256')==work.get('config_sha256')==result.get('config_sha256')==config_sha or not dispatch.get('monitor_pid')==monitor.get('monitor_pid')==launch.get('monitor_pid') or not launch.get('pid')==exitv.get('pid')==runrow.get('pid')==work.get('pid') or launch.get('timeout_seconds')!=1800 or launch.get('cublas_workspace_config')!=':4096:8' or any(exitv.get(k)!=launch.get(k) for k in launch) or exitv.get('returncode')!=0 or exitv.get('timed_out') is not False or exitv.get('child_reaped') is not True or exitv.get('signals_received')!=[] or exitv.get('signals_sent')!=[]:raise RuntimeError('launch lifecycle changed')
if any(type(v) is not int or v<=0 for v in (launch['pid'],launch['monitor_pid'])) or launch['pid']==launch['monitor_pid']:raise RuntimeError('lifecycle PIDs changed')
times=[dispatch['unix'],monitor['unix'],launch['started_unix'],runrow['started_unix'],work['completed_unix'],exitv['finished_unix']]
if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0 for v in times) or dispatch['unix']!=monitor['unix'] or dispatch['unix']>launch['started_unix'] or launch['started_unix']>runrow['started_unix'] or runrow['started_unix']>work['completed_unix'] or work['completed_unix']>exitv['finished_unix']:raise RuntimeError('lifecycle chronology changed')
if result.get('schema')!='olmo-granite-primary-capacity-evaluation-result/v1' or result.get('config_sha256')!=config_sha or result.get('evaluation_rows')!=128 or result.get('strict_zero') is not True or result.get('training_performed') is not False or result.get('dev_evaluation_performed') is not True or result.get('seeded_untrained_frozen') is not True or result.get('candidate_order')!=list(LABELS) or result.get('native_references_frozen_before_candidates') is not True:raise RuntimeError('result contract changed')
if not same(work.get('result'),run/'result.json') or work.get('config_sha256')!=config_sha:raise RuntimeError('work receipt changed')
if not same(result.get('cleanup'),run/'cleanup.json') or not same(result.get('model_before'),run/'model-before.json') or not same(result.get('model_after'),run/'model-after.json') or not same(result.get('resources'),run/'resources.jsonl') or not same(result.get('checkpoint_identities'),run/'checkpoint-identities.json') or not same(result.get('tensor_inventory'),run/'tensor-inventory.json') or not same(result.get('native_references_frozen'),run/'native/NATIVE-REFERENCES-FROZEN.json') or not same(result.get('seeded_untrained_before'),run/'evaluation/seeded-untrained-before.json') or not same(result.get('seeded_untrained_after'),run/'evaluation/seeded-untrained-after.json'):raise RuntimeError('result metadata binding changed')
if read(run/'cleanup.json')!={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}:raise RuntimeError('strict-zero cleanup changed')
if raw(run/'model-before.json')!=raw(run/'model-after.json'):raise RuntimeError('Granite model changed')
checkpoint_identity=read(run/'checkpoint-identities.json')
flags(checkpoint_identity,'checkpoint identities')
if checkpoint_identity.get('schema')!='olmo-granite-primary-capacity-evaluation-checkpoint-identities/v1':raise RuntimeError('checkpoint identity schema changed')
if checkpoint_identity.get('unchanged') is not True or checkpoint_identity.get('before')!=checkpoint_identity.get('after') or checkpoint_identity.get('before')!=inputs['checkpoint_stats']:raise RuntimeError('checkpoint identities changed')
source_stats=[]
for case in inputs['dev']:
 record=inputs['source_by_id'][case['id']];observed=statid(pathlib.Path(record['file']['path']))
 if observed!=record.get('stat_identity'):raise RuntimeError('source stat identity changed')
 source_stats.append(observed)
if len(source_stats)!=64 or len({(row['device'],row['inode']) for row in source_stats})!=64:raise RuntimeError('source inventory changed')
for case in inputs['dev']:
 record=inputs['source_by_id'][case['id']]
 if record.get('shape')!=[32,case['render_checks']['olmo2']['prefix_ids']['count'],8192] or record.get('dtype')!='torch.float32' or record.get('study_split')!='candidate_validation':raise RuntimeError('source geometry changed')
refs_path=pathlib.Path(result['native_references']['path']);refs=read(refs_path);dev_records=refs.get('records')
if refs_path!=run/'native/references.json':raise RuntimeError('native reference path changed')
if not same(result['native_references'],refs_path):raise RuntimeError('native manifest binding changed')
if refs.get('schema')!='olmo-granite-primary-capacity-native-reference-manifest/v1' or not isinstance(dev_records,list) or len(dev_records)!=64:raise RuntimeError('DEV native manifest changed')
if [r.get('case_id') for r in dev_records]!=[c['id'] for c in inputs['dev']]:raise RuntimeError('native reference order changed')
dev_by_id={row['case_id']:row for row in dev_records};declared=[pathlib.Path(row['file']['path']) for row in dev_records];collector.validate_native_inventory(attempt,declared);dev_stats=[statid(path) for path in declared]
evaluations=result.get('evaluations');cases=inputs['dev'];native_by_id=dev_by_id
if not isinstance(evaluations,dict) or set(evaluations)!=set(LABELS):raise RuntimeError('candidate inventory changed')
for label in LABELS:
  meta=evaluations[label];flags(meta,label)
  meta_keys={'label','rows','measurements','adapter_before','adapter_after','adapter_frozen','evaluation_seconds','case_ids',*FLAGS}
  if label==LABELS[1]:meta_keys|={'branch_contributions','branch_contribution_summary'}
  if set(meta)!=meta_keys or isinstance(meta.get('evaluation_seconds'),bool) or not isinstance(meta.get('evaluation_seconds'),(int,float)) or not math.isfinite(meta['evaluation_seconds']) or meta['evaluation_seconds']<=0:raise RuntimeError('candidate metadata fields changed')
  if label==LABELS[1]:
   branch_path=run/'evaluation'/f'{label}-branch-contributions.jsonl'
   if not same(meta['branch_contributions'],branch_path):raise RuntimeError('branch contribution binding changed')
   collector.validate_branch_contributions(lines(branch_path),meta['branch_contribution_summary'],cases)
  if meta.get('label')!=label or meta.get('rows')!=64 or meta.get('case_ids')!=[case['id'] for case in cases] or meta.get('adapter_frozen') is not True:raise RuntimeError('candidate metadata changed')
  before=pathlib.Path(meta['adapter_before']['path']);after=pathlib.Path(meta['adapter_after']['path']);measure_path=pathlib.Path(meta['measurements']['path'])
  if before!=run/'evaluation'/f'{label}-adapter-before.json' or after!=run/'evaluation'/f'{label}-adapter-after.json' or measure_path!=run/'evaluation'/f'{label}-measurements.jsonl':raise RuntimeError('candidate evidence path changed')
  if not same(meta['adapter_before'],before) or not same(meta['adapter_after'],after) or not same(meta['measurements'],measure_path):raise RuntimeError('candidate metadata binding changed')
  if raw(before)!=raw(after):raise RuntimeError('adapter changed')
  measured=lines(measure_path)
  if len(measured)!=64:raise RuntimeError('measurement count changed')
  for case,row in zip(cases,measured,strict=True):
   collector.validate_measurement_row(row,case,inputs['donor'][case['id']],scope='dev',selection=None,native_reference=native_by_id[case['id']]['file'])
   collector.validate_token_proofs(native_by_id[case['id']],row,case,launch_pid=launch['pid'],target_artifact=producer.TARGET_ARTIFACT)
admission=read(run/'admission.json');controls=read(run/'runtime-controls.json');resources=lines(run/'resources.jsonl');freeze=read(run/'native/NATIVE-REFERENCES-FROZEN.json');inventory=read(run/'tensor-inventory.json');seeded_before=read(run/'evaluation/seeded-untrained-before.json');seeded_after=read(run/'evaluation/seeded-untrained-after.json');cuda=config['cuda']
collector.validate_runtime_evidence(admission=admission,controls=controls,resources=resources,launch_pid=launch['pid'],config=config,result=result,native_manifest=refs,native_freeze=freeze,tensor_inventory=inventory,seeded_before=seeded_before,seeded_after=seeded_after,run_started_unix=runrow['started_unix'],work_completed_unix=work['completed_unix'])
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
if owners!={cuda['protected_pid']}:raise RuntimeError('GPU owner closure changed')
claim=root/'evaluation-collector-once.claim'
fd=os.open(claim,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o644)
try:
 os.write(fd,(json.dumps({'config_sha256':config_sha,'installed':installed},sort_keys=True)+'\n').encode());os.fsync(fd)
finally:os.close(fd)
native_bindings=[]
for path,before,record in zip(declared,dev_stats,dev_records,strict=True):
 observed=bind(path);after=statid(path);collector.validate_native_stat_closure(before,after,record['file'],observed);native_bindings.append(observed)
with pathlib.Path(config['lock']['path']).open('a+b') as lock:
 identity=os.fstat(lock.fileno())
 if (identity.st_dev,identity.st_ino)!=(config['lock']['device'],config['lock']['inode']):raise RuntimeError('lock changed after hash')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
source_after=[statid(pathlib.Path(inputs['source_by_id'][case['id']]['file']['path'])) for case in inputs['dev']]
if source_after!=source_stats:raise RuntimeError('source identity changed during closure')
checkpoint_after=[statid(pathlib.Path(config[key]['path'])) for key in ('fixed_primary_control_endpoint_02048_checkpoint','independent_rank64_treatment_endpoint_02048_checkpoint','seeded_untrained_checkpoint')]
if checkpoint_after!=list(inputs['checkpoint_stats'].values()):raise RuntimeError('checkpoint identity changed during closure')
raw_gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=15);owners={int(parts[1].strip()) for line in raw_gpu.splitlines() if line.strip() for parts in [line.split(',')] if parts[0].strip()==cuda['gpu_uuid']}
if owners!={cuda['protected_pid']}:raise RuntimeError('GPU owner closure changed after hash')
for pid in pids:
 try:os.kill(pid,0)
 except ProcessLookupError:pass
 else:raise RuntimeError('task pid returned during closure')
receipt={'schema':'olmo-granite-primary-capacity-evaluation-physical-closure/v1','verdict':'PASS_PRIMARY_CAPACITY_EVALUATION_PHYSICAL_CLOSURE','unix':time.time(),'config':snapshot_bind(config_path),'result':snapshot_bind(run/'result.json'),'work':snapshot_bind(run/'WORK-COMPLETE.json'),'exit':snapshot_bind(attempt/'exit.json'),'installed':installed,'prehash_metadata_validated':True,'source_files_statted':64,'source_stat_identities':source_stats,'historical_source_files_rehashed':0,'checkpoint_files_statted':3,'checkpoint_stat_identities':list(inputs['checkpoint_stats'].values()),'historical_checkpoint_files_rehashed':0,'new_native_reference_files_rehashed':64,'new_native_reference_bytes_rehashed':sum(row['bytes'] for row in native_bindings),'native_reference_bindings':native_bindings,'native_reference_stat_identities':dev_stats,'task_pids_absent':sorted(pids),'original_lock_released':True,'protected_pid_preserved':cuda['protected_pid'],'strict_zero_cleanup':True,'contains_tensors':False,'files':metadata_bindings,**FLAGS}
signal.alarm(0);print(json.dumps({'files':metadata,'closure':receipt},sort_keys=True))
"""


def read_regular(path: Path) -> bytes:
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
        return raw
    finally:
        os.close(descriptor)


def read_and_validate_claim(
    path: Path, installed: Mapping[str, str]
) -> tuple[bytes, tuple[int, int, int, int]]:
    """Read the one-shot claim once and bind recovery to that exact inode."""
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("collector claim is not a regular file")
        chunks: list[bytes] = []
        while block := os.read(descriptor, 1 << 20):
            chunks.append(block)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return (
                value.st_dev,
                value.st_ino,
                value.st_size,
                value.st_mtime_ns,
            )

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise ValueError("collector claim changed during read")
        value = json.loads(raw)
        if (
            not isinstance(value, Mapping)
            or set(value) != {"collector_sha256", "installed"}
            or value.get("collector_sha256") != sha256(Path(__file__))
            or value.get("installed") != dict(installed)
        ):
            raise ValueError("collector claim changed")
        return raw, identity(after)
    finally:
        os.close(descriptor)


def validate_claim_identity(path: Path, expected: tuple[int, int, int, int]) -> None:
    current = path.lstat()
    if (
        path.is_symlink()
        or not path.is_file()
        or (
            current.st_dev,
            current.st_ino,
            current.st_size,
            current.st_mtime_ns,
        )
        != expected
    ):
        raise ValueError("collector claim identity changed")


def raw_binding(path: Path, raw: bytes) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_exclusive(path: Path, raw: bytes) -> None:
    temporary: Path | None = None
    linked = False
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        linked = True
        fsync_directory(path.parent)
    except BaseException:
        if linked:
            path.unlink(missing_ok=True)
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
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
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
        return identity
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)


def rollback_published_tree(destination: Path, identity: tuple[int, int]) -> None:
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
    shutil.rmtree(quarantine)
    fsync_directory(destination.parent)


def validate_upload_manifest(
    raw: bytes, stage: Path, remote_code: Path
) -> dict[str, str]:
    manifest = json.loads(raw)
    files = manifest.get("files")
    if (
        set(manifest)
        != {"schema", "remote_directory", "contains_tensors", "files", *FLAGS}
        or manifest.get("schema") != "selected-layer-upload/v1"
        or manifest.get("remote_directory") != str(remote_code)
        or manifest.get("contains_tensors") is not False
        or any(manifest.get(k) is not v for k, v in FLAGS.items())
        or not isinstance(files, dict)
        or not files
        or {"evaluate_phase.py", "collect_evaluation.py", "protocol-h100-v1.json"}
        - set(files)
    ):
        raise ValueError("upload manifest inventory changed")
    installed: dict[str, str] = {}
    for name, value in files.items():
        path = stage / name
        content = read_regular(path)
        expected = raw_binding(remote_code / name, content)
        if (
            Path(name).name != name
            or not isinstance(value, Mapping)
            or dict(value) != expected
        ):
            raise ValueError("upload manifest member changed")
        installed[name] = expected["sha256"]
    if {path.name for path in stage.iterdir()} != set(files) or any(
        not path.is_file() or path.is_symlink() for path in stage.iterdir()
    ):
        raise ValueError("local staged inventory changed")
    return installed


def _valid_stat(value: Any) -> bool:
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
        "prehash_metadata_validated",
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
        "protected_pid_preserved",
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
        != "olmo-granite-primary-capacity-evaluation-physical-closure/v1"
        or receipt.get("verdict") != "PASS_PRIMARY_CAPACITY_EVALUATION_PHYSICAL_CLOSURE"
        or receipt.get("installed") != dict(installed)
        or receipt.get("contains_tensors") is not False
        or receipt.get("prehash_metadata_validated") is not True
        or receipt.get("source_files_statted") != 64
        or receipt.get("historical_source_files_rehashed") != 0
        or receipt.get("checkpoint_files_statted") != 3
        or receipt.get("historical_checkpoint_files_rehashed") != 0
        or receipt.get("new_native_reference_files_rehashed") != 64
        or receipt.get("original_lock_released") is not True
        or receipt.get("protected_pid_preserved") != 68068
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
        or len(checkpoint_stats) != 3
        or not all(_valid_stat(x) for x in checkpoint_stats)
        or len({x["path"] for x in checkpoint_stats}) != 3
        or not isinstance(native_stats, list)
        or len(native_stats) != 64
        or not all(_valid_stat(x) for x in native_stats)
        or not isinstance(native_bindings, list)
        or len(native_bindings) != 64
        or any(
            not isinstance(x, Mapping)
            or set(x) != {"path", "bytes", "sha256"}
            or type(x["bytes"]) is not int
            or x["bytes"] <= 0
            or not isinstance(x["sha256"], str)
            or len(x["sha256"]) != 64
            for x in native_bindings
        )
        or receipt.get("new_native_reference_bytes_rehashed")
        != sum(x["bytes"] for x in native_bindings)
        or [(x["path"], x["bytes"]) for x in native_bindings]
        != [(x["path"], x["bytes"]) for x in native_stats]
    ):
        raise ValueError("physical stat closure changed")
    remote_attempt = remote_root / "attempt-v1"
    expected_bindings = {
        "config": remote_root / "code-v1/protocol-h100-v1.json",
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
    if receipt["config"]["sha256"] != installed.get("protocol-h100-v1.json"):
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
    code = remote_root / "code-v1"
    attempt = remote_root / "attempt-v1"
    run = attempt / "run-v1"
    config_path = code / "protocol-h100-v1.json"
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

    data = input_json("fresh_dev_cases")
    cases, donors = validate_dev_contract(data)
    source = input_json("source_manifest")
    records = source.get("records")
    if (
        source.get("schema")
        != "olmo-granite-primary-capacity-source-combined-manifest/v1"
        or not isinstance(records, list)
        or [row.get("case_id") for row in records] != [row["id"] for row in cases]
        or any(not _valid_stat(row.get("stat_identity")) for row in records)
        or any(
            row.get("shape")
            != [
                32,
                case["render_checks"]["olmo2"]["prefix_ids"]["count"],
                8192,
            ]
            or row.get("dtype") != "torch.float32"
            or row.get("study_split") != "candidate_validation"
            for row, case in zip(records, cases, strict=True)
        )
        or receipt["source_stat_identities"]
        != [row["stat_identity"] for row in records]
    ):
        raise ValueError("local replay source anchors changed")
    anchor = input_json("checkpoint_stat_identities")
    keys = tuple(f"{label}_checkpoint" for label in LABELS) + (
        "seeded_untrained_checkpoint",
    )
    if (
        anchor.get("schema")
        != "olmo-granite-primary-capacity-evaluation-checkpoint-stat-anchors/v1"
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
        "source_by_id": {row["case_id"]: row for row in records},
        "checkpoint_stats": dict(zip(keys, anchor["files"], strict=True)),
    }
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

    def native_inventory(_attempt: Path, declared: list[Path]) -> None:
        expected = [Path(row["path"]) for row in receipt["native_reference_bindings"]]
        if (
            declared != expected
            or len(set(declared)) != 64
            or any(not path.is_relative_to(run / "native") for path in declared)
        ):
            raise ValueError("local replay native inventory changed")

    collector = SimpleNamespace(
        validate_native_inventory=native_inventory,
        validate_measurement_row=validate_measurement_row,
        validate_token_proofs=validate_token_proofs,
        validate_runtime_evidence=validate_runtime_evidence,
        validate_branch_contributions=validate_branch_contributions,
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
        "code": code,
        "attempt": attempt,
        "run": run,
        "inputs": inputs,
        "collector": collector,
        "producer": SimpleNamespace(
            TARGET_ARTIFACT=config["models"]["target"]["artifact_manifest_sha256"]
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
    if receipt["native_reference_bindings"] != [
        row["file"] for row in namespace["dev_records"]
    ]:
        raise ValueError("local replay native producer hashes changed")


def staged_replay_inputs(config: Mapping[str, Any], stage: Path) -> dict[str, bytes]:
    values: dict[str, bytes] = {}
    for key in LOCAL_REPLAY_BINDINGS:
        record = config[key]
        path = stage / Path(record["path"]).name
        raw = read_regular(path)
        if not same_content(record, raw_binding(path, raw)):
            raise ValueError("staged replay metadata changed: " + key)
        values[key] = raw
    return values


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
                "schema": "olmo-granite-primary-capacity-evaluation-collector-error/v1",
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
    manifest_raw = read_regular(ROOT / "upload-manifest-v1.json")
    installed = validate_upload_manifest(
        manifest_raw, ROOT / "upload-v1", remote_root / "code-v1"
    )
    claim_path = ROOT / "evaluation-collector-once.claim"
    if recovery_path.exists() and not claim_path.exists():
        raise RuntimeError("collector response exists without durable claim")
    claim_identity: tuple[int, int, int, int]
    if recovery_path.exists():
        _, claim_identity = read_and_validate_claim(claim_path, installed)
        raw_response = read_regular(recovery_path)
    else:
        publish_exclusive(
            claim_path,
            (
                json.dumps(
                    {
                        "collector_sha256": sha256(Path(__file__)),
                        "installed": installed,
                    },
                    sort_keys=True,
                )
                + "\n"
            ).encode(),
        )
        _, claim_identity = read_and_validate_claim(claim_path, installed)
        try:
            response = operate_evaluation.transport()._remote_python(
                "h100",
                REMOTE_CHECK,
                [str(remote_root), json.dumps(installed)],
                timeout=600,
            )
        except BaseException as failure:
            record_failure(error_path, failure)
            raise RuntimeError(f"evaluation closure failed; see {error_path}") from None
        raw_response = response.stdout.encode()
        publish_exclusive(recovery_path, raw_response)
    decoded, receipt = decode_remote_payload(raw_response, installed, remote_root)
    config_raw = read_regular(ROOT / "upload-v1/protocol-h100-v1.json")
    config = json.loads(config_raw)
    validate_decoded_metadata(
        decoded,
        receipt,
        config_raw,
        remote_root,
        staged_replay_inputs(config, ROOT / "upload-v1"),
    )
    validate_claim_identity(claim_path, claim_identity)
    receipt_raw = (
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    destination_identity: tuple[int, int] | None = None
    receipt_published = False
    try:
        destination_identity = publish_metadata_tree(destination, decoded)
        publish_exclusive(receipt_path, receipt_raw)
        receipt_published = True
    except BaseException:
        if destination_identity is not None:
            rollback_published_tree(destination, destination_identity)
        if receipt_published:
            receipt_path.unlink()
            fsync_directory(ROOT)
        raise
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
