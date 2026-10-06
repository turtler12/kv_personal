"""Metadata-only physical closure for the four feasibility probes."""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parent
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
ARMS = (
    "contemporaneous_primary_pure_kl",
    "two_source_scalar_gate_pure_kl",
    "contemporaneous_primary_pure_kl",
    "two_source_scalar_gate_pure_kl",
)
EXTREMES = ("maximum_source", "maximum_source", "maximum_target", "maximum_target")
RESOURCE_STAGES = tuple(
    f"probe-{probe}-{suffix}"
    for probe in range(1, 5)
    for suffix in (
        "target-model-loaded",
        "initializer-loaded",
        "first-step-complete",
        "moments-resident-pass-complete",
    )
)
TARGET_MODEL_ID = "granite"
TARGET_ARTIFACT = "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a"
EXPECTED_INSTALLED = {
    "ALLOCATOR-AMENDMENT.md",
    "BIT-PRESERVATION-AMENDMENT.md",
    "MEMORY-AMENDMENT.md",
    "PLAN.md",
    "bit-preservation-diagnostic-acceptance.json",
    "bit-preservation-diagnostic-closure.json",
    "bit-preservation-diagnostic-result.json",
    "bit-preservation-plan-review-v1.json",
    "build_bundle.py",
    "calibration-result.json",
    "code-review-v1.json",
    "collect_feasibility.py",
    "exact_zero_gate.py",
    "feasibility-resource-amendment-review-v1.json",
    "feasibility-resource-amendment-v1.json",
    "feasibility_phase.py",
    "fresh-dev-cases-v1.json",
    "fresh-dev-independent-acceptance-v1.json",
    "launch_feasibility.py",
    "memory-failure-evidence-v1.json",
    "memory-plan-review-v1.json",
    "operate.py",
    "original_exact_zero_gate.py",
    "predecessor-config.json",
    "previous-failure-evidence-v1.json",
    "prospective-inputs-v1.json",
    "prospective-plan-review-v1.json",
    "protocol-h100-v1.json",
    "retry-amendment-v1.json",
    "allocator-plan-review-v1.json",
    "allocator-failure-evidence-v1.json",
    "allocator-raw-failure-response-v1.json",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def same_content(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError(label + " flags changed")


def finite(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and __import__("math").isfinite(value)
    )


def valid_memory_snapshot(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and set(value)
        == {
            "allocated_bytes",
            "reserved_bytes",
            "peak_allocated_bytes",
            "peak_reserved_bytes",
        }
        and all(type(value[key]) is int and value[key] >= 0 for key in value)
        and value["allocated_bytes"] <= value["reserved_bytes"]
        and value["allocated_bytes"] <= value["peak_allocated_bytes"]
        and value["reserved_bytes"] <= value["peak_reserved_bytes"]
        and value["peak_allocated_bytes"] <= value["peak_reserved_bytes"]
    )


def validate_optimizer_state(value: Mapping[str, Any]) -> None:
    false_flags(value, "optimizer state")
    if (
        set(value)
        != {
            "schema",
            "fully_initialized",
            "expected_step",
            "parameters",
            "rows",
            *FLAGS,
        }
        or value.get("schema")
        != "olmo-granite-two-source-gate-feasibility-optimizer-state/v1"
        or value.get("fully_initialized") is not True
        or value.get("expected_step") != 1
        or type(value.get("parameters")) is not int
        or value["parameters"] <= 0
        or not isinstance(value.get("rows"), list)
        or len(value["rows"]) != value["parameters"]
    ):
        raise ValueError("optimizer state inventory changed")
    names: set[str] = set()
    for row in value["rows"]:
        fields = {
            "name",
            "shape",
            "step",
            "exp_avg_present",
            "exp_avg_sq_present",
            "exp_avg_finite",
            "exp_avg_sq_finite",
            "exp_avg_sq_nonnegative",
            "exp_avg_dtype",
            "exp_avg_sq_dtype",
            "exp_avg_device",
            "exp_avg_sq_device",
            "exp_avg_data_ptr",
            "exp_avg_sq_data_ptr",
            "exp_avg_version",
            "exp_avg_sq_version",
        }
        if (
            not isinstance(row, Mapping)
            or set(row) != fields
            or not isinstance(row.get("name"), str)
            or row["name"] in names
            or not isinstance(row.get("shape"), list)
            or not row["shape"]
            or any(type(item) is not int or item <= 0 for item in row["shape"])
            or row.get("step") != 1.0
            or any(
                row.get(key) is not True
                for key in (
                    "exp_avg_present",
                    "exp_avg_sq_present",
                    "exp_avg_finite",
                    "exp_avg_sq_finite",
                    "exp_avg_sq_nonnegative",
                )
            )
            or row.get("exp_avg_dtype") != "torch.float32"
            or row.get("exp_avg_sq_dtype") != "torch.float32"
            or row.get("exp_avg_device") != "cuda:0"
            or row.get("exp_avg_sq_device") != "cuda:0"
            or any(
                type(row.get(key)) is not int or row[key] <= 0
                for key in (
                    "exp_avg_data_ptr",
                    "exp_avg_sq_data_ptr",
                )
            )
            or any(
                type(row.get(key)) is not int or row[key] < 0
                for key in (
                    "exp_avg_version",
                    "exp_avg_sq_version",
                )
            )
        ):
            raise ValueError("full AdamW state changed")
        names.add(row["name"])
    pointers = {
        row[key]
        for row in value["rows"]
        for key in ("exp_avg_data_ptr", "exp_avg_sq_data_ptr")
    }
    if len(pointers) != 2 * value["parameters"]:
        raise ValueError("AdamW moment storage aliases")


def validate_probe(value: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    false_flags(value, "probe")
    required = {
        "schema",
        "probe",
        "arm",
        "extreme",
        "training_step",
        "case_id",
        "olmo2_prefix_tokens",
        "granite_prefix_tokens",
        "source_stat",
        "initialized_checkpoint_stat",
        "seeded_control_checkpoint_stat",
        "secondary_mapping_sha256",
        "first_pass",
        "moments_resident_pass",
        "optimizer_state",
        "source_only",
        "recipient_frozen",
        "source_frozen",
        *FLAGS,
    }
    if set(value) != required:
        raise ValueError("probe fields changed")
    number = expected["probe"]
    if (
        value.get("schema") != "olmo-granite-two-source-gate-feasibility-probe/v1"
        or value.get("probe") != number
        or value.get("arm") != expected["arm"]
        or value.get("extreme") != expected["extreme"]
        or value.get("case_id") != expected["case_id"]
        or value.get("training_step") != expected["training_step"]
        or value.get("olmo2_prefix_tokens") != expected["olmo2_prefix_tokens"]
        or value.get("granite_prefix_tokens") != expected["granite_prefix_tokens"]
        or value.get("source_only") is not True
        or value.get("recipient_frozen") is not True
        or value.get("source_frozen") is not True
        or not isinstance(value.get("secondary_mapping_sha256"), str)
        or len(value["secondary_mapping_sha256"]) != 64
    ):
        raise ValueError("probe identity changed")
    first = value["first_pass"]
    moments = value["moments_resident_pass"]
    if (
        not isinstance(first, Mapping)
        or set(first)
        != {
            "schema",
            "identity_digests",
            "normal_gradient_digests",
            "normal_gradient_norm",
            "alpha_gradient",
            "loss",
            "nll",
            "teacher_trace",
            "teacher_proof",
            "mapped_trace",
            "mapped_proof",
            "identity_matches_control",
            "normal_gradients_match_control",
            "pre_clip_grad_norm",
            "clip_norm",
            "clip_applied",
            "forward_backward_passes",
            "optimizer_steps",
            "peak_before_step",
        }
        or first.get("schema")
        != "olmo-granite-two-source-gate-feasibility-first-pass/v1"
        or first.get("forward_backward_passes") != 1
        or first.get("optimizer_steps") != 1
        or not finite(first.get("loss"))
        or not finite(first.get("pre_clip_grad_norm"))
        or first["pre_clip_grad_norm"] < 0
        or first.get("clip_norm") != 1.0
        or first.get("clip_applied") is not (first.get("pre_clip_grad_norm", 0) > 1.0)
        or type(first.get("clip_applied")) is not bool
        or not isinstance(first.get("identity_digests"), Mapping)
        or set(first["identity_digests"])
        != {
            "feature",
            "normalized_feature",
            "encoded_latent",
            "aligned_latent",
            "decoded_content",
            "mapped_cache",
            "logits",
            "kl",
            "nll",
        }
        or any(
            not isinstance(digest, str) or len(digest) != 64
            for digest in first["identity_digests"].values()
        )
        or not isinstance(first.get("normal_gradient_digests"), Mapping)
        or not first["normal_gradient_digests"]
        or any(
            not isinstance(digest, str) or len(digest) != 64
            for digest in first["normal_gradient_digests"].values()
        )
        or not finite(first.get("normal_gradient_norm"))
        or first["normal_gradient_norm"] <= 0
        or first.get("identity_matches_control") is not True
        or first.get("normal_gradients_match_control") is not True
        or not isinstance(first.get("teacher_trace"), list)
        or len(first["teacher_trace"]) != 1
        or not isinstance(first.get("teacher_proof"), Mapping)
        or not isinstance(first.get("mapped_trace"), list)
        or len(first["mapped_trace"]) != 1
        or not isinstance(first.get("mapped_proof"), Mapping)
        or not valid_memory_snapshot(first.get("peak_before_step"))
    ):
        raise ValueError("first forward/backward proof changed")
    treatment = value["arm"] == "two_source_scalar_gate_pure_kl"
    alpha = first.get("alpha_gradient")
    if not isinstance(alpha, Mapping) or set(alpha) != {"present", "finite", "norm"}:
        raise ValueError("alpha gradient proof changed")
    if treatment:
        if (
            alpha.get("present") is not True
            or alpha.get("finite") is not True
            or not finite(alpha.get("norm"))
            or alpha["norm"] <= 0
        ):
            raise ValueError("treatment alpha gradient changed")
    elif alpha != {"present": False, "finite": True, "norm": 0.0}:
        raise ValueError("control gained alpha gradient")
    if (
        not isinstance(moments, Mapping)
        or set(moments)
        != {
            "schema",
            "loss",
            "nll",
            "finite_gradients",
            "parameter_versions_unchanged",
            "optimizer_state_unchanged",
            "adamw_step",
            "forward_backward_passes",
            "optimizer_steps",
            "peak_with_moments",
        }
        or moments.get("schema")
        != "olmo-granite-two-source-gate-feasibility-moments-resident-pass/v1"
        or not finite(moments.get("loss"))
        or moments.get("finite_gradients") is not True
        or moments.get("parameter_versions_unchanged") is not True
        or moments.get("optimizer_state_unchanged") is not True
        or moments.get("adamw_step") != 1
        or moments.get("forward_backward_passes") != 1
        or moments.get("optimizer_steps") != 0
        or not valid_memory_snapshot(moments.get("peak_with_moments"))
    ):
        raise ValueError("moments-resident pass changed")
    validate_optimizer_state(value["optimizer_state"])


def validate_probe_sequence(
    probes: list[Mapping[str, Any]], expected: list[Mapping[str, Any]]
) -> None:
    if len(probes) != 4 or len(expected) != 4:
        raise ValueError("four-probe sequence changed")
    for row, frozen in zip(probes, expected, strict=True):
        validate_probe(row, frozen)
    for control_index, treatment_index in ((0, 1), (2, 3)):
        control = probes[control_index]
        treatment = probes[treatment_index]
        if (
            treatment["first_pass"]["identity_digests"]
            != control["first_pass"]["identity_digests"]
            or treatment["first_pass"]["normal_gradient_digests"]
            != control["first_pass"]["normal_gradient_digests"]
            or treatment["source_stat"] != control["source_stat"]
        ):
            raise ValueError("paired alpha-zero identity proof changed")
        control_names = {row["name"] for row in control["optimizer_state"]["rows"]}
        treatment_names = {row["name"] for row in treatment["optimizer_state"]["rows"]}
        if (
            treatment_names != control_names | {"alpha"}
            or treatment["optimizer_state"]["parameters"]
            != control["optimizer_state"]["parameters"] + 1
        ):
            raise ValueError("treatment optimizer roster changed")
    if {row["name"] for row in probes[0]["optimizer_state"]["rows"]} != {
        row["name"] for row in probes[2]["optimizer_state"]["rows"]
    } or {row["name"] for row in probes[1]["optimizer_state"]["rows"]} != {
        row["name"] for row in probes[3]["optimizer_state"]["rows"]
    }:
        raise ValueError("optimizer roster changed across extreme cases")
    initialized = {
        json.dumps(row["initialized_checkpoint_stat"], sort_keys=True) for row in probes
    }
    seeded = {
        json.dumps(row["seeded_control_checkpoint_stat"], sort_keys=True)
        for row in probes
    }
    mappings = {row["secondary_mapping_sha256"] for row in probes}
    if len(initialized) != 1 or len(seeded) != 1 or len(mappings) != 1:
        raise ValueError("shared probe lineage changed")


def validate_source_stat_bindings(
    probes: list[Mapping[str, Any]],
    expected: list[Mapping[str, Any]],
    source_records: Mapping[str, Mapping[str, Any]],
    current_stats: Mapping[str, Mapping[str, Any]],
) -> None:
    if len(probes) != 4 or len(expected) != 4:
        raise ValueError("four-probe source inventory changed")
    for probe, frozen in zip(probes, expected, strict=True):
        case_id = str(frozen["case_id"])
        record = source_records.get(case_id)
        file_record = record.get("file") if isinstance(record, Mapping) else None
        path = file_record.get("path") if isinstance(file_record, Mapping) else None
        if (
            probe.get("case_id") != case_id
            or not isinstance(path, str)
            or probe.get("source_stat") != current_stats.get(path)
        ):
            raise ValueError("probe source stat binding changed")


def validate_secondary_mapping(
    probes: list[Mapping[str, Any]], secondary_mapping: Any
) -> None:
    expected = canonical(secondary_mapping)
    if len(probes) != 4 or any(
        probe.get("secondary_mapping_sha256") != expected for probe in probes
    ):
        raise ValueError("secondary mapping binding changed")


def validate_cleanup(value: Mapping[str, Any], probe: int) -> None:
    del probe
    if value != {
        "allocated_bytes": 0,
        "reserved_bytes": 0,
        "strict_zero": True,
    }:
        raise ValueError("per-probe strict-zero cleanup changed")


def validate_execution_proofs(
    probe: Mapping[str, Any], target: Mapping[str, Any], pid: int
) -> None:
    first = probe["first_pass"]
    prefix = target.get("prefix_ids", {}).get("count")
    prefix_sha256 = target.get("prefix_ids", {}).get("sha256")
    continuation_sha256 = target.get("continuation_ids", {}).get("sha256")
    flat_target = target.get("target_ids", {}).get("sha256")
    if (
        type(prefix) is not int
        or prefix <= 0
        or any(
            not isinstance(value, str) or len(value) != 64
            for value in (prefix_sha256, continuation_sha256, flat_target)
        )
    ):
        raise ValueError("frozen target render proof changed")
    for trace_key, proof_key, cached, purpose in (
        (
            "teacher_trace",
            "teacher_proof",
            False,
            "two_source_gate_feasibility_teacher",
        ),
        (
            "mapped_trace",
            "mapped_proof",
            True,
            "two_source_gate_feasibility_mapped",
        ),
    ):
        trace = first[trace_key]
        proof = first[proof_key]
        event = trace[0]
        target_ids = proof.get("target_ids")
        consumed = proof.get("consumed_input_ids")
        if (
            not isinstance(event, Mapping)
            or set(event)
            != {
                "model_id",
                "purpose",
                "process_id",
                "input_tokens",
                "input_ids_sha256",
                "cache_present",
                "cache_seq_length",
                "prefix_tokens_forwarded",
                "generated_native_prefix",
                "used_native_prefix",
                "model_artifacts_sha256",
            }
            or not isinstance(proof, Mapping)
            or set(proof)
            != {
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
            or not isinstance(consumed, list)
            or not isinstance(target_ids, list)
            or any(type(token) is not int or token < 0 for token in consumed)
            or any(type(token) is not int or token < 0 for token in target_ids)
            or len(target_ids) != 64
            or len(consumed) != (64 if cached else prefix + 64)
            or proof.get("input_tokens") != len(consumed)
            or consumed[-63:] != target_ids[:-1]
            or canonical(consumed[-64:] + [target_ids[-1]]) != continuation_sha256
            or canonical([consumed]) != proof.get("input_ids_sha256")
            or canonical(target_ids) != flat_target
            or proof.get("target_ids_sha256") != canonical([target_ids])
            or proof.get("scored_tokens") != 64
            or event.get("process_id") != pid
            or event.get("model_id") != TARGET_MODEL_ID
            or event.get("model_artifacts_sha256") != TARGET_ARTIFACT
            or event.get("purpose") != purpose
            or event.get("input_ids_sha256") != proof.get("input_ids_sha256")
            or event.get("cache_present") is not cached
        ):
            raise ValueError("forward token proof changed")
        if cached:
            if (
                proof.get("execution_kind") != "cached_suffix"
                or proof.get("prefix_tokens") != prefix
                or proof.get("cache_tokens_consumed") != prefix
                or event.get("input_tokens") != 64
                or event.get("cache_seq_length") != prefix
                or event.get("prefix_tokens_forwarded") != 0
                or event.get("generated_native_prefix") is not False
                or event.get("used_native_prefix") is not False
            ):
                raise ValueError("mapped suffix-only proof changed")
        elif (
            proof.get("execution_kind") != "native_full"
            or proof.get("prefix_tokens") != prefix
            or proof.get("cache_tokens_consumed") != 0
            or event.get("input_tokens") != prefix + 64
            or event.get("cache_seq_length") != 0
            or event.get("prefix_tokens_forwarded") != prefix
            or event.get("generated_native_prefix") is not True
            or event.get("used_native_prefix") is not True
            or canonical(consumed[:-64]) != prefix_sha256
        ):
            raise ValueError("teacher native-full proof changed")


def validate_admission(row: Mapping[str, Any], config: Mapping[str, Any]) -> None:
    false_flags(row, "admission")
    if (
        set(row)
        != {
            "schema",
            "gpu",
            "host_memory",
            "processes",
            "own_bytes",
            "free_disk_bytes",
            "unix",
            *FLAGS,
        }
        or row.get("schema") != "olmo-granite-two-source-gate-feasibility-admission/v1"
    ):
        raise ValueError("admission fields changed")
    cuda = config["cuda"]
    gpu = row.get("gpu")
    host = row.get("host_memory")
    processes = row.get("processes")
    if (
        not isinstance(gpu, Mapping)
        or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
        or gpu.get("uuid") != cuda["gpu_uuid"]
        or any(
            type(gpu.get(key)) is not int or gpu[key] < 0
            for key in ("free_bytes", "total_bytes")
        )
        or gpu["total_bytes"] <= 0
        or gpu["free_bytes"] > gpu["total_bytes"]
        or gpu["free_bytes"] < cuda["minimum_free_bytes"]
        or not isinstance(host, Mapping)
        or set(host) != {"available_bytes", "process_rss_bytes"}
        or any(type(host.get(key)) is not int or host[key] < 0 for key in host)
        or host["available_bytes"] < cuda["minimum_host_available_bytes"]
        or host["process_rss_bytes"] > cuda["process_rss_ceiling_bytes"]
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
        or {item["pid"] for item in processes} != {cuda["protected_pid"]}
        or type(row.get("own_bytes")) is not int
        or row["own_bytes"] != 0
        or row["own_bytes"] > cuda["process_ceiling_bytes"]
        or type(row.get("free_disk_bytes")) is not int
        or row["free_disk_bytes"] < cuda["disk_reserve_bytes"]
        or not finite(row.get("unix"))
    ):
        raise ValueError("admission resource contract changed")


def validate_runtime_controls(
    row: Mapping[str, Any], config: Mapping[str, Any]
) -> None:
    false_flags(row, "runtime controls")
    if (
        set(row)
        != {
            "schema",
            "seed",
            "cuda_visible_devices",
            "cublas_workspace_config",
            "deterministic_algorithms",
            "matmul_allow_tf32",
            "cudnn_allow_tf32",
            "allocator_limit_bytes",
            *FLAGS,
        }
        or row.get("schema")
        != "olmo-granite-two-source-gate-feasibility-runtime-controls/v1"
        or row.get("seed") != 2026100222
        or row.get("cuda_visible_devices") != config["cuda"]["gpu_uuid"]
        or row.get("cublas_workspace_config") != ":4096:8"
        or row.get("deterministic_algorithms") is not True
        or row.get("matmul_allow_tf32") is not False
        or row.get("cudnn_allow_tf32") is not False
        or row.get("allocator_limit_bytes") != config["cuda"]["allocator_limit_bytes"]
    ):
        raise ValueError("runtime controls changed")


def validate_lifecycle(
    dispatch: Mapping[str, Any],
    monitor: Mapping[str, Any],
    launch: Mapping[str, Any],
    end: Mapping[str, Any],
    run: Mapping[str, Any],
    work: Mapping[str, Any],
    *,
    config_sha256: str,
    output: str,
    monitor_arguments: list[str],
    result_binding: Mapping[str, Any],
) -> None:
    for value, label in (
        (dispatch, "dispatch"),
        (monitor, "monitor"),
        (launch, "launch"),
        (end, "exit"),
        (run, "run"),
        (work, "work"),
    ):
        false_flags(value, label)
    dispatch_keys = {
        "schema",
        "monitor_pid",
        "unix",
        "config_sha256",
        "output",
        *FLAGS,
    }
    launch_keys = {
        "pid",
        "monitor_pid",
        "started_unix",
        "timeout_seconds",
        "config_sha256",
        "cublas_workspace_config",
        *FLAGS,
    }
    if (
        set(dispatch) != dispatch_keys
        or set(monitor) != dispatch_keys | {"arguments"}
        or set(launch) != launch_keys
        or set(end)
        != launch_keys
        | {
            "finished_unix",
            "returncode",
            "timed_out",
            "signals_received",
            "signals_sent",
            "child_reaped",
        }
        or set(run)
        != {"schema", "pid", "started_unix", "config_sha256", "worker_id", *FLAGS}
        or set(work)
        != {"schema", "pid", "completed_unix", "config_sha256", "result", *FLAGS}
    ):
        raise ValueError("lifecycle fields changed")
    times = (
        dispatch.get("unix"), monitor.get("unix"),
        launch.get("started_unix"),
        run.get("started_unix"),
        work.get("completed_unix"),
        end.get("finished_unix"),
    )
    if (
        dispatch.get("schema") != "olmo-granite-two-source-gate-feasibility-dispatch/v1"
        or monitor.get("schema")
        != "olmo-granite-two-source-gate-feasibility-monitor-launch/v1"
        or run.get("schema") != "olmo-granite-two-source-gate-feasibility-run/v1"
        or work.get("schema")
        != "olmo-granite-two-source-gate-feasibility-work-complete/v1"
        or dispatch.get("output") != output
        or monitor.get("output") != output
        or monitor.get("arguments") != monitor_arguments
        or not dispatch.get("config_sha256")
        == monitor.get("config_sha256")
        == launch.get("config_sha256")
        == end.get("config_sha256")
        == run.get("config_sha256")
        == work.get("config_sha256")
        == config_sha256
        or not dispatch.get("monitor_pid")
        == monitor.get("monitor_pid")
        == launch.get("monitor_pid")
        == end.get("monitor_pid")
        or not launch.get("pid") == end.get("pid") == run.get("pid") == work.get("pid")
        or type(launch.get("pid")) is not int
        or launch["pid"] <= 0
        or type(launch.get("monitor_pid")) is not int
        or launch["monitor_pid"] <= 0
        or launch.get("timeout_seconds") != 900
        or end.get("timeout_seconds") != 900
        or launch.get("cublas_workspace_config") != ":4096:8"
        or end.get("cublas_workspace_config") != ":4096:8"
        or end.get("returncode") != 0
        or end.get("timed_out") is not False
        or end.get("signals_received") != []
        or end.get("signals_sent") != []
        or end.get("child_reaped") is not True
        or run.get("worker_id") != "h100"
        or work.get("result") != result_binding
        or any(not finite(value) for value in times)
        or dispatch["unix"] != monitor["unix"]
        or dispatch["unix"] > launch["started_unix"]
        or launch["started_unix"] > run["started_unix"]
        or run["started_unix"] > work["completed_unix"]
        or work["completed_unix"] > end["finished_unix"]
    ):
        raise ValueError("lifecycle crosslink changed")


def validate_resources(
    rows: list[Mapping[str, Any]], config: Mapping[str, Any], pid: int,
    admission: Mapping[str, Any], run_started_unix: float,
    work_completed_unix: float,
) -> None:
    if [row.get("stage") for row in rows] != list(RESOURCE_STAGES):
        raise ValueError("resource stage order changed")
    cuda = config["cuda"]
    admission_gpu = admission.get("gpu")
    if (
        not isinstance(admission_gpu, Mapping)
        or type(admission_gpu.get("total_bytes")) is not int
        or not finite(run_started_unix)
        or not finite(work_completed_unix)
        or run_started_unix > work_completed_unix
    ):
        raise ValueError("resource lifecycle anchors changed")
    previous_unix = run_started_unix
    for row in rows:
        if set(row) != {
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
        }:
            raise ValueError("resource row fields changed")
        gpu = row.get("gpu")
        processes = row["processes"]
        byte_fields = (
            "own_bytes",
            "free_disk_bytes",
            "allocated_bytes",
            "reserved_bytes",
            "peak_allocated_bytes",
            "peak_reserved_bytes",
        )
        byte_values_valid = all(
            type(row.get(key)) is int and row[key] >= 0 for key in byte_fields
        )
        host = row.get("host_memory")
        host_values_valid = (
            isinstance(host, Mapping)
            and set(host) == {"available_bytes", "process_rss_bytes"}
            and all(
                type(host.get(key)) is int and host[key] >= 0
                for key in ("available_bytes", "process_rss_bytes")
            )
        )
        process_values_valid = isinstance(processes, list) and all(
            isinstance(item, Mapping)
            and set(item) == {"pid", "used_bytes"}
            and type(item.get("pid")) is int
            and type(item.get("used_bytes")) is int
            and item["used_bytes"] >= 0
            for item in processes
        )
        if (
            not byte_values_valid
            or not isinstance(gpu, Mapping)
            or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
            or any(
                type(gpu.get(key)) is not int or gpu[key] < 0
                for key in ("free_bytes", "total_bytes")
            )
            or gpu["total_bytes"] <= 0
            or gpu["free_bytes"] > gpu["total_bytes"]
            or gpu["total_bytes"] != admission_gpu["total_bytes"]
            or not host_values_valid
            or not process_values_valid
            or len({item["pid"] for item in processes}) != len(processes)
            or {item.get("pid") for item in processes} != {cuda["protected_pid"], pid}
            or row.get("own_bytes")
            != sum(
                item.get("used_bytes", 0)
                for item in processes
                if item.get("pid") == pid
            )
            or gpu.get("uuid") != cuda["gpu_uuid"]
            or row.get("host_memory", {}).get("available_bytes", 0)
            < cuda["minimum_host_available_bytes"]
            or row.get("host_memory", {}).get(
                "process_rss_bytes", cuda["process_rss_ceiling_bytes"] + 1
            )
            > cuda["process_rss_ceiling_bytes"]
            or row.get("free_disk_bytes", 0) < cuda["disk_reserve_bytes"]
            or row.get("own_bytes", cuda["process_ceiling_bytes"] + 1)
            > cuda["process_ceiling_bytes"]
            or row["allocated_bytes"] > row["reserved_bytes"]
            or row["allocated_bytes"] > row["peak_allocated_bytes"]
            or row["reserved_bytes"] > row["peak_reserved_bytes"]
            or row["peak_allocated_bytes"] > row["peak_reserved_bytes"]
            or not finite(row.get("unix"))
            or row["unix"] < previous_unix
            or row["unix"] > work_completed_unix
            or any(
                row.get(key, cuda["allocator_limit_bytes"] + 1)
                > cuda["allocator_limit_bytes"]
                for key in (
                    "allocated_bytes",
                    "reserved_bytes",
                    "peak_allocated_bytes",
                    "peak_reserved_bytes",
                )
            )
        ):
            raise ValueError("resource cap or owner isolation changed")
        previous_unix = row["unix"]


def validate_pre_cap_observations(
    observations: list[Mapping[str, Any]],
    probes: list[Mapping[str, Any]],
    resources: list[Mapping[str, Any]],
    config: Mapping[str, Any],
    pid: int,
) -> None:
    """Bind the durable pre-cap sample to the unchanged successful probe."""
    if len(observations) != 4 or len(probes) != 4 or len(resources) != 16:
        raise ValueError("pre-cap observation count changed")
    cuda = config["cuda"]
    for number, (row, probe) in enumerate(zip(observations, probes, strict=True), 1):
        false_flags(row, "pre-cap observation")
        sample = row.get("nvidia_smi")
        peak = row.get("peak_with_moments")
        if (
            set(row)
            != {
                "schema",
                "probe",
                "arm",
                "extreme",
                "case_id",
                "stage",
                "peak_with_moments",
                "optimizer_state",
                "parameter_versions_unchanged",
                "optimizer_state_unchanged",
                "gate_saved_state_contract",
                "nvidia_smi",
                "observed_unix",
                *FLAGS,
            }
            or row.get("schema")
            != "olmo-granite-two-source-gate-feasibility-pre-cap-observation/v1"
            or type(row.get("probe")) is not int
            or row["probe"] != number
            or row.get("arm") != probe["arm"]
            or row.get("extreme") != probe["extreme"]
            or row.get("case_id") != probe["case_id"]
            or row.get("stage") != RESOURCE_STAGES[number * 4 - 1]
            or not isinstance(peak, Mapping)
            or not valid_memory_snapshot(peak)
            or peak != probe["moments_resident_pass"]["peak_with_moments"]
            or any(value > cuda["allocator_limit_bytes"] for value in peak.values())
            or row.get("optimizer_state") != probe["optimizer_state"]
            or row.get("parameter_versions_unchanged") is not True
            or row.get("optimizer_state_unchanged") is not True
            or row.get("gate_saved_state_contract")
            != (
                "frozen_source_reference_and_two_int64_index_vectors"
                if number % 2 == 0
                else "not_applicable_control"
            )
            or not finite(row.get("observed_unix"))
            or not resources[number * 4 - 2]["unix"]
            <= row["observed_unix"]
            <= resources[number * 4 - 1]["unix"]
            or not isinstance(sample, Mapping)
            or set(sample) != {"gpu", "processes", "own_bytes"}
        ):
            raise ValueError("pre-cap observation contract changed")
        validate_optimizer_state(row["optimizer_state"])
        gpu, processes = sample["gpu"], sample["processes"]
        if (
            not isinstance(gpu, Mapping)
            or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
            or gpu.get("uuid") != cuda["gpu_uuid"]
            or any(
                type(gpu.get(key)) is not int or gpu[key] < 0
                for key in ("free_bytes", "total_bytes")
            )
            or not 0
            < gpu["total_bytes"]
            == resources[number * 4 - 1]["gpu"]["total_bytes"]
            or gpu["free_bytes"] > gpu["total_bytes"]
            or not isinstance(processes, list)
            or len(processes) != 2
            or any(
                not isinstance(item, Mapping)
                or set(item) != {"pid", "used_bytes"}
                or type(item.get("pid")) is not int
                or item["pid"] <= 0
                or type(item.get("used_bytes")) is not int
                or item["used_bytes"] < 0
                for item in processes
            )
            or {item["pid"] for item in processes} != {pid, cuda["protected_pid"]}
            or type(sample["own_bytes"]) is not int
            or sample["own_bytes"]
            != sum(item["used_bytes"] for item in processes if item["pid"] == pid)
            or sample["own_bytes"] > cuda["process_ceiling_bytes"]
        ):
            raise ValueError("pre-cap observation resource cap or owners changed")


def expected_metadata() -> set[str]:
    return {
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
        *(f"run-v1/probes/probe-{probe:02d}.json" for probe in range(1, 5)),
        *(f"run-v1/cleanups/probe-{probe:02d}.json" for probe in range(1, 5)),
        *(
            f"run-v1/pre-cap-observations/probe-{probe:02d}.json"
            for probe in range(1, 5)
        ),
        "run-v1/result.json",
        "run-v1/WORK-COMPLETE.json",
    }


def validate_retry_bindings(closure: Mapping[str, Any]) -> None:
    expected = {
        "retry_amendment": "71b106822fc8b3df27ba9245f18589ff7f50c26a02fba455d49dcf25f8356abf",
        "previous_failure": "2ba6f508270cad3d90978c9e16c33a8a4b54f5fc07ba9bf824117f5583199c85",
        "bit_preservation_amendment": "cc9f00ea1aab9a714ff68928d3232b3cadef5b4c4510ea2771140427b8cd7380",
        "bit_preservation_approval": "3c3f7b05d74ce86ba923c8d6b79d396c059317714da5d12515db5d64c851dd7f",
        "bit_preservation_diagnostic_result": "789970ea37eb4f8d4b9bd73636d41be6f40e01e73d829706b6cd722bf5c7e6dc",
        "bit_preservation_diagnostic_physical_closure": "9bdf2e3f30c7e78ba8fe2cbbbf1faa4a8346cbe8b25ed49eee6556829c8b2b20",
        "bit_preservation_diagnostic_acceptance": "f95476ce2fa8674753fa144385377c00e62b7699dea6aef92c2c1e6da4fc02bc",
        "exact_zero_gate": "7322d6018f5facea94661a66e1637123956d659f9114581e121548d094b7be65",
        "original_exact_zero_gate": "6854c269bffb1f08de8633734f907903520f0f8d8e7f24c7c0a8bbb39e8a417b",
        "memory_amendment": "8246ed6e775a377445657842986265862405037f45e212ed88f019c678b2eff7",
        "memory_approval": "29443712e3527650aa1810b340c7e0b0787c2aff1385541fcf4592d030a1d180",
        "memory_failure": "005c4ca9e66ec2548388da04935e78722d09a93c9f57ecc2f6d79285a292934c",
        "allocator_amendment": "e55e3d833266451d52fb68690a2b9f7b454cf6a7ef22889d7bb04198a82d1c8d",
        "allocator_approval": "7a3a8586ebac906d5bdf8f8b2d3ecd2cde04a9c421ec1e567287b3e5a6a93a2b",
        "allocator_failure": "87ff44f6afc9e1d112999ee0334195d7aa51c6725def921f2d521abc0df1e01e",
        "allocator_raw_failure": "b40c771bf0d552d6beb631091ccd1de42efffadffc12daddb1e3f78da68e5805",
    }
    for key, sha in expected.items():
        value = closure.get(key)
        if not isinstance(value, Mapping) or value.get("sha256") != sha:
            raise ValueError("bit-preserving feasibility closure lineage changed")


def read_regular(path: Path) -> bytes:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise ValueError(f"regular file required: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"regular file required: {path}")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1 << 20):
            chunks.append(chunk)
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
            raise ValueError(f"file changed during read: {path}")
        return raw
    finally:
        os.close(descriptor)


def validate_upload_manifest(remote: Path) -> dict[str, str]:
    manifest = json.loads(read_regular(ROOT / "upload-manifest-v1.json"))
    files = manifest.get("files")
    if (
        set(manifest) != {"schema", "remote_directory", "contains_tensors", "files"}
        or manifest.get("schema") != "selected-layer-upload/v1"
        or manifest.get("remote_directory") != str(remote / "code-v1")
        or manifest.get("contains_tensors") is not False
        or not isinstance(files, dict)
        or set(files) != EXPECTED_INSTALLED
    ):
        raise ValueError("upload manifest inventory changed")
    installed: dict[str, str] = {}
    stage = ROOT / "upload-v1"
    try:
        staged = list(stage.iterdir())
    except OSError as error:
        raise ValueError("upload stage changed") from error
    if (
        {path.name for path in staged} != EXPECTED_INSTALLED
        or any(path.is_symlink() or not path.is_file() for path in staged)
    ):
        raise ValueError("upload stage inventory changed")
    for name in sorted(EXPECTED_INSTALLED):
        value = files[name]
        raw = read_regular(stage / name)
        if (
            Path(name).name != name
            or not isinstance(value, Mapping)
            or set(value) != {"path", "bytes", "sha256"}
            or value.get("path") != str(remote / "code-v1" / name)
            or type(value.get("bytes")) is not int
            or value["bytes"] != len(raw)
            or not isinstance(value.get("sha256"), str)
            or value["sha256"] != hashlib.sha256(raw).hexdigest()
        ):
            raise ValueError("upload manifest member changed")
        installed[name] = value["sha256"]
    return installed


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_exclusive_file(path: Path, raw: bytes) -> None:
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


def publish_metadata_tree(destination: Path, decoded: Mapping[str, bytes]) -> tuple[int, int]:
    if destination.exists():
        raise FileExistsError(f"feasibility metadata destination exists: {destination}")
    staging = Path(tempfile.mkdtemp(dir=destination.parent, prefix=".feasibility-metadata-"))
    published = False
    identity: tuple[int, int] | None = None
    try:
        for name, raw in decoded.items():
            relative = Path(name)
            target = staging / relative
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("metadata path escaped")
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        directories = sorted(
            (path for path in staging.rglob("*") if path.is_dir()),
            key=lambda value: len(value.parts),
            reverse=True,
        )
        for directory in directories:
            fsync_directory(directory)
        fsync_directory(staging)
        observed = staging.lstat()
        identity = (observed.st_dev, observed.st_ino)
        _rename_noreplace(staging, destination)
        published = True
        fsync_directory(destination.parent)
        current = destination.lstat()
        if (current.st_dev, current.st_ino) != identity:
            raise RuntimeError("published feasibility metadata tree was replaced")
        return identity
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)


def _rename_noreplace(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    source_raw = os.fsencode(source)
    destination_raw = os.fsencode(destination)
    if sys.platform == "darwin":
        function = getattr(libc, "renamex_np", None)
        if function is None:
            raise RuntimeError("atomic no-replace directory publication unsupported")
        result = function(source_raw, destination_raw, 0x00000004)
    else:
        function = getattr(libc, "renameat2", None)
        if function is None:
            raise RuntimeError("atomic no-replace directory publication unsupported")
        result = function(-100, source_raw, -100, destination_raw, 1)
    if result != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(destination))


def remove_owned_tree(path: Path, identity: tuple[int, int]) -> None:
    if not path.exists():
        return
    marker = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    quarantine = Path(marker.name)
    marker.close()
    quarantine.unlink()
    _rename_noreplace(path, quarantine)
    observed = quarantine.lstat()
    if (observed.st_dev, observed.st_ino) != identity:
        try:
            _rename_noreplace(quarantine, path)
        finally:
            fsync_directory(path.parent)
        raise RuntimeError("refusing to remove unowned feasibility metadata tree")
    shutil.rmtree(quarantine)
    fsync_directory(path.parent)


# This script is executed on the H100 host. It performs all metadata validation
# before observing historical file identities and never opens tensor contents.
REMOTE_CHECK = r"""
import base64,fcntl,hashlib,json,math,os,pathlib,signal,stat as statmod,subprocess,sys,time,types
root=pathlib.Path(sys.argv[1]);installed=json.loads(sys.argv[2]);attempt=root/'attempt-v1';run=attempt/'run-v1';config_path=root/'code-v1/protocol-h100-v1.json'
FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False}
EXPECTED_INSTALLED={'ALLOCATOR-AMENDMENT.md','BIT-PRESERVATION-AMENDMENT.md','MEMORY-AMENDMENT.md','PLAN.md','allocator-failure-evidence-v1.json','allocator-plan-review-v1.json','allocator-raw-failure-response-v1.json','bit-preservation-diagnostic-acceptance.json','bit-preservation-diagnostic-closure.json','bit-preservation-diagnostic-result.json','bit-preservation-plan-review-v1.json','build_bundle.py','calibration-result.json','code-review-v1.json','collect_feasibility.py','exact_zero_gate.py','feasibility-resource-amendment-review-v1.json','feasibility-resource-amendment-v1.json','feasibility_phase.py','fresh-dev-cases-v1.json','fresh-dev-independent-acceptance-v1.json','launch_feasibility.py','memory-failure-evidence-v1.json','memory-plan-review-v1.json','operate.py','original_exact_zero_gate.py','predecessor-config.json','previous-failure-evidence-v1.json','prospective-inputs-v1.json','prospective-plan-review-v1.json','protocol-h100-v1.json','retry-amendment-v1.json'}
snapshots={}
def snapshot(path):
 if path in snapshots:return snapshots[path]
 if path.suffix not in ('.py','.json','.jsonl','.md','.log'):raise RuntimeError('metadata/code snapshot only')
 fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
 try:
  before=os.fstat(fd)
  if not statmod.S_ISREG(before.st_mode):raise RuntimeError('regular metadata required')
  with os.fdopen(fd,'rb',closefd=False) as stream:raw=stream.read()
  after=os.fstat(fd);current=path.lstat()
  identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
  if identity(before)!=identity(after) or identity(after)!=identity(current) or len(raw)!=after.st_size:raise RuntimeError('metadata changed during snapshot')
 finally:os.close(fd)
 snapshots[path]=raw;return raw
def bind(path):
 raw=snapshot(path);return {'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
def read(path):
 if path.is_symlink() or not path.is_file():raise RuntimeError('regular metadata required')
 value=json.loads(snapshot(path))
 if not isinstance(value,dict):raise RuntimeError('metadata object required')
 return value
def lines(path):return [json.loads(line) for line in snapshot(path).decode().splitlines()]
def flags(value):
 if any(value.get(k) is not v for k,v in FLAGS.items()):raise RuntimeError('flags changed')
def stat(path):
 if path.is_symlink():raise RuntimeError('historical tensor symlink')
 s=path.stat()
 if not path.is_file():raise RuntimeError('historical tensor not regular')
 return {'path':str(path),'bytes':s.st_size,'device':s.st_dev,'inode':s.st_ino,'mtime_ns':s.st_mtime_ns}
code_root=root/'code-v1'
actual=[]
for path in code_root.iterdir():
 if path.is_symlink() or not path.is_file() or path.name!=str(path.relative_to(code_root)):raise RuntimeError('installed inventory is not flat regular files')
 actual.append(path.name)
if set(installed)!=EXPECTED_INSTALLED or set(actual)!=EXPECTED_INSTALLED:raise RuntimeError('installed inventory changed')
for name,sha in installed.items():
 if pathlib.Path(name).name!=name or bind(root/'code-v1'/name)['sha256']!=sha:raise RuntimeError('installed source changed')
def load_bound(name,filename):
 path=root/'code-v1'/filename;module=types.ModuleType(name);module.__file__=str(path);sys.modules[name]=module
 exec(compile(snapshot(path),str(path),'exec'),module.__dict__);return module
phase=load_bound('phase','feasibility_phase.py');collector=load_bound('collector','collect_feasibility.py')
config=read(config_path);config_sha=hashlib.sha256(snapshot(config_path)).hexdigest();inputs=phase.validate_config(config,config_path,config_sha)
retry_path=root/'code-v1/retry-amendment-v1.json';failure_path=root/'code-v1/previous-failure-evidence-v1.json';review_path=root/'code-v1/code-review-v1.json'
retry=read(retry_path);failure=read(failure_path);review=read(review_path)
for value in (retry,failure,review):flags(value)
retry_binding=bind(retry_path);failure_binding=bind(failure_path)
if retry_binding['sha256']!='71b106822fc8b3df27ba9245f18589ff7f50c26a02fba455d49dcf25f8356abf' or failure_binding['sha256']!='2ba6f508270cad3d90978c9e16c33a8a4b54f5fc07ba9bf824117f5583199c85':raise RuntimeError('device retry evidence changed')
claimed_failure=retry.get('failure_evidence',{})
if retry.get('schema')!='olmo-granite-two-source-gate-feasibility-receipt-retry-amendment/v1' or claimed_failure.get('bytes')!=failure_binding['bytes'] or claimed_failure.get('sha256')!=failure_binding['sha256']:raise RuntimeError('device retry amendment changed')
if failure.get('schema')!='olmo-granite-two-source-gate-receipt-failure-evidence/v1' or failure.get('completed_probes')!=0 or failure.get('optimizer_steps_evidenced_by_stages')!=1 or failure.get('forward_backward_passes_evidenced_by_stages')!=2 or failure.get('tensor_files')!=0 or failure.get('tensor_files_hashed')!=0 or failure.get('strict_zero') is not True or failure.get('lock_released') is not True or failure.get('task_pids_absent')!=[516872,516873]:raise RuntimeError('preserved failure evidence changed')
review_retry=review.get('retry_amendment',{});review_failure=review.get('previous_failure',{})
if any(review_retry.get(k)!=retry_binding[k] for k in ('bytes','sha256')) or any(review_failure.get(k)!=failure_binding[k] for k in ('bytes','sha256')):raise RuntimeError('retry code review lineage changed')
bit_files={'bit_preservation_amendment':'BIT-PRESERVATION-AMENDMENT.md','bit_preservation_approval':'bit-preservation-plan-review-v1.json','bit_preservation_diagnostic_result':'bit-preservation-diagnostic-result.json','bit_preservation_diagnostic_physical_closure':'bit-preservation-diagnostic-closure.json','bit_preservation_diagnostic_acceptance':'bit-preservation-diagnostic-acceptance.json','exact_zero_gate':'exact_zero_gate.py','original_exact_zero_gate':'original_exact_zero_gate.py','memory_amendment':'MEMORY-AMENDMENT.md','memory_approval':'memory-plan-review-v1.json','memory_failure':'memory-failure-evidence-v1.json','allocator_amendment':'ALLOCATOR-AMENDMENT.md','allocator_approval':'allocator-plan-review-v1.json','allocator_failure':'allocator-failure-evidence-v1.json','allocator_raw_failure':'allocator-raw-failure-response-v1.json'}
bit_bindings={key:bind(root/'code-v1'/name) for key,name in bit_files.items()}
bit_shas={'bit_preservation_amendment':'cc9f00ea1aab9a714ff68928d3232b3cadef5b4c4510ea2771140427b8cd7380','bit_preservation_approval':'3c3f7b05d74ce86ba923c8d6b79d396c059317714da5d12515db5d64c851dd7f','bit_preservation_diagnostic_result':'789970ea37eb4f8d4b9bd73636d41be6f40e01e73d829706b6cd722bf5c7e6dc','bit_preservation_diagnostic_physical_closure':'9bdf2e3f30c7e78ba8fe2cbbbf1faa4a8346cbe8b25ed49eee6556829c8b2b20','bit_preservation_diagnostic_acceptance':'f95476ce2fa8674753fa144385377c00e62b7699dea6aef92c2c1e6da4fc02bc','exact_zero_gate':'7322d6018f5facea94661a66e1637123956d659f9114581e121548d094b7be65','original_exact_zero_gate':'6854c269bffb1f08de8633734f907903520f0f8d8e7f24c7c0a8bbb39e8a417b','memory_amendment':'8246ed6e775a377445657842986265862405037f45e212ed88f019c678b2eff7','memory_approval':'29443712e3527650aa1810b340c7e0b0787c2aff1385541fcf4592d030a1d180','memory_failure':'005c4ca9e66ec2548388da04935e78722d09a93c9f57ecc2f6d79285a292934c','allocator_amendment':'e55e3d833266451d52fb68690a2b9f7b454cf6a7ef22889d7bb04198a82d1c8d','allocator_approval':'7a3a8586ebac906d5bdf8f8b2d3ecd2cde04a9c421ec1e567287b3e5a6a93a2b','allocator_failure':'87ff44f6afc9e1d112999ee0334195d7aa51c6725def921f2d521abc0df1e01e','allocator_raw_failure':'b40c771bf0d552d6beb631091ccd1de42efffadffc12daddb1e3f78da68e5805'}
if any(bit_bindings[key]['sha256']!=sha or any(review.get(key,{}).get(field)!=bit_bindings[key][field] for field in ('bytes','sha256')) for key,sha in bit_shas.items()):raise RuntimeError('bit-preservation code review lineage changed')
dispatch=read(attempt/'dispatch.json');monitor=read(attempt/'monitor-launch.json');launch=read(attempt/'launch.json');exitrow=read(attempt/'exit.json');runrow=read(run/'RUN.json');admission=read(run/'admission.json');controls=read(run/'runtime-controls.json');result=read(run/'result.json');work=read(run/'WORK-COMPLETE.json')
for value in (admission,controls,result):flags(value)
monitor_arguments=['/home/ubuntu/model-mesh-20260926/runtime/bin/python',str(root/'code-v1/launch_feasibility.py'),'--config',str(config_path),'--config-sha256',config_sha,'--monitor']
collector.validate_lifecycle(dispatch,monitor,launch,exitrow,runrow,work,config_sha256=config_sha,output=str(run),monitor_arguments=monitor_arguments,result_binding=bind(run/'result.json'))
if set(runrow)!={'schema','pid','started_unix','config_sha256','worker_id',*FLAGS} or runrow.get('schema')!='olmo-granite-two-source-gate-feasibility-run/v1' or runrow.get('pid')!=launch.get('pid') or runrow.get('config_sha256')!=config_sha or runrow.get('worker_id')!='h100':raise RuntimeError('run receipt changed')
collector.validate_admission(admission,config)
collector.validate_runtime_controls(controls,config)
probes=[read(run/f'probes/probe-{i:02d}.json') for i in range(1,5)];cleanups=[read(run/f'cleanups/probe-{i:02d}.json') for i in range(1,5)];resources=lines(run/'resources.jsonl')
collector.validate_probe_sequence(probes,config['probes'])
collector.validate_secondary_mapping(probes,inputs['secondary_mapping'])
for probe,expected in zip(probes,config['probes']):
 phase.validate_probe_receipt(probe,expected);collector.validate_execution_proofs(probe,inputs['indexed'][probe['case_id']]['render_checks']['granite'],launch['pid'])
for index,cleanup in enumerate(cleanups,1):phase.validate_cleanup_receipt(cleanup,index);collector.validate_cleanup(cleanup,index)
phase.validate_resource_receipts(resources,config,launch['pid'])
collector.validate_resources(resources,config,launch['pid'],admission,runrow['started_unix'],work['completed_unix'])
observations=[read(run/f'pre-cap-observations/probe-{i:02d}.json') for i in range(1,5)]
collector.validate_pre_cap_observations(observations,probes,resources,config,launch['pid'])
if set(result)!={'schema','config_sha256','probes','cleanups','pre_cap_observations','resources','admission','runtime_controls','probe_count','forward_backward_passes','optimizer_steps','endpoints_written','training_performed','evaluation_performed','strict_zero_each_probe',*FLAGS} or result.get('schema')!='olmo-granite-two-source-gate-feasibility-allocator42-result/v1' or result.get('config_sha256')!=config_sha or result.get('probe_count')!=4 or result.get('forward_backward_passes')!=8 or result.get('optimizer_steps')!=4 or result.get('endpoints_written')!=0 or result.get('training_performed') is not False or result.get('evaluation_performed') is not False or result.get('strict_zero_each_probe') is not True:raise RuntimeError('result contract changed')
if result.get('pre_cap_observations')!=[bind(run/f'pre-cap-observations/probe-{i:02d}.json') for i in range(1,5)]:raise RuntimeError('pre-cap bindings changed')
if result.get('probes')!=[bind(run/f'probes/probe-{i:02d}.json') for i in range(1,5)] or result.get('cleanups')!=[bind(run/f'cleanups/probe-{i:02d}.json') for i in range(1,5)] or result.get('resources')!=bind(run/'resources.jsonl') or result.get('admission')!=bind(run/'admission.json') or result.get('runtime_controls')!=bind(run/'runtime-controls.json'):raise RuntimeError('result bindings changed')
if set(work)!={'schema','pid','completed_unix','config_sha256','result',*FLAGS} or work.get('schema')!='olmo-granite-two-source-gate-feasibility-work-complete/v1' or work.get('pid')!=launch['pid'] or work.get('config_sha256')!=config_sha or work.get('result')!=bind(run/'result.json'):raise RuntimeError('work receipt changed')
metadata={};tensors=[]
for path in attempt.rglob('*'):
 if path.is_symlink():raise RuntimeError('symlink in feasibility output')
 if path.is_file():
  name=str(path.relative_to(attempt))
  if path.suffix=='.pt':tensors.append(path)
  else:metadata[name]=path
expected={'dispatch.json','monitor-launch.json','monitor.log','launch.json','run.log','exit.json','run-v1/RUN.json','run-v1/admission.json','run-v1/runtime-controls.json','run-v1/resources.jsonl','run-v1/result.json','run-v1/WORK-COMPLETE.json',*[f'run-v1/probes/probe-{i:02d}.json' for i in range(1,5)],*[f'run-v1/cleanups/probe-{i:02d}.json' for i in range(1,5)],*[f'run-v1/pre-cap-observations/probe-{i:02d}.json' for i in range(1,5)]}
if tensors or set(metadata)!=expected or sum(p.stat().st_size for p in metadata.values())>256<<20:raise RuntimeError('physical metadata inventory changed')
source_paths=[]
for expected in config['probes']:
 row=inputs['source_records'][expected['case_id']]
 path=pathlib.Path(row['file']['path'])
 if str(path) not in {str(p) for p in source_paths}:source_paths.append(path)
checkpoint_paths=[pathlib.Path(config['initialized_checkpoint']['path']),pathlib.Path(config['seeded_control_checkpoint']['path'])]
source_stats=[stat(path) for path in source_paths];source_stats_by_path={row['path']:row for row in source_stats};checkpoint_stats=[stat(path) for path in checkpoint_paths]
collector.validate_source_stat_bindings(probes,config['probes'],inputs['source_records'],source_stats_by_path)
for probe in probes:
 if probe['initialized_checkpoint_stat']!=checkpoint_stats[0] or probe['seeded_control_checkpoint_stat']!=checkpoint_stats[1]:raise RuntimeError('historical stat proof changed')
pids={launch['pid'],launch['monitor_pid']}
if any(pathlib.Path('/proc',str(pid)).exists() for pid in pids):raise RuntimeError('task pid still alive')
with pathlib.Path(config['lock']['path']).open('r') as lock:
 s=os.fstat(lock.fileno())
 if (s.st_dev,s.st_ino)!=(config['lock']['device'],config['lock']['inode']):raise RuntimeError('lock identity changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=15)
owners={int(parts[1].strip()) for line in raw.splitlines() if line.strip() for parts in [line.split(',')] if parts[0].strip()==config['cuda']['gpu_uuid']}
if owners!={config['cuda']['protected_pid']}:raise RuntimeError('protected owner closure changed')
bindings={name:bind(path) for name,path in sorted(metadata.items())}
receipt={'schema':'olmo-granite-two-source-gate-feasibility-allocator42-physical-closure/v1','verdict':'PASS_ALLOCATOR42_FEASIBILITY_PHYSICAL_CLOSURE','unix':time.time(),'config':bind(config_path),'result':bind(run/'result.json'),'work':bind(run/'WORK-COMPLETE.json'),'exit':bind(attempt/'exit.json'),'retry_amendment':retry_binding,'previous_failure':failure_binding,**bit_bindings,'installed':installed,'prehash_metadata_validated':True,'probe_receipts_verified':4,'pre_cap_observations_verified':4,'forward_backward_passes_verified':8,'optimizer_steps_verified':4,'source_files_statted':2,'source_stat_identities':source_stats,'initialized_checkpoint_statted':True,'initialized_checkpoint_stat':checkpoint_stats[0],'seeded_control_checkpoint_statted':True,'seeded_control_checkpoint_stat':checkpoint_stats[1],'historical_tensor_files_rehashed':0,'tensor_files_created':0,'new_tensor_files_rehashed':0,'task_pids_absent':sorted(pids),'original_lock_released':True,'protected_pid_preserved':config['cuda']['protected_pid'],'strict_zero_each_probe':True,'contains_tensors':False,'files':bindings,**FLAGS}
print(json.dumps({'files_base64':{name:base64.b64encode(snapshot(path)).decode('ascii') for name,path in metadata.items()},'closure':receipt},sort_keys=True))
"""


def record_failure(path: Path, error: BaseException) -> None:
    if path.exists():
        return
    raw = (
        json.dumps(
            {
                "schema": "olmo-granite-two-source-gate-feasibility-allocator42-collector-error/v1",
                "error_type": type(error).__name__,
                "error_message": str(error),
                "collector_sha256": sha256(Path(__file__)),
                **FLAGS,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode()
    try:
        publish_exclusive_file(path, raw)
    except FileExistsError:
        pass


LINEAGE_KEYS = {
    "retry_amendment",
    "previous_failure",
    "bit_preservation_amendment",
    "bit_preservation_approval",
    "bit_preservation_diagnostic_result",
    "bit_preservation_diagnostic_physical_closure",
    "bit_preservation_diagnostic_acceptance",
    "exact_zero_gate",
    "original_exact_zero_gate",
    "memory_amendment",
    "memory_approval",
    "memory_failure",
    "allocator_amendment",
    "allocator_approval",
    "allocator_failure",
    "allocator_raw_failure",
}
LINEAGE_FILES = {
    "retry_amendment": "retry-amendment-v1.json",
    "previous_failure": "previous-failure-evidence-v1.json",
    "bit_preservation_amendment": "BIT-PRESERVATION-AMENDMENT.md",
    "bit_preservation_approval": "bit-preservation-plan-review-v1.json",
    "bit_preservation_diagnostic_result": "bit-preservation-diagnostic-result.json",
    "bit_preservation_diagnostic_physical_closure": "bit-preservation-diagnostic-closure.json",
    "bit_preservation_diagnostic_acceptance": "bit-preservation-diagnostic-acceptance.json",
    "exact_zero_gate": "exact_zero_gate.py",
    "original_exact_zero_gate": "original_exact_zero_gate.py",
    "memory_amendment": "MEMORY-AMENDMENT.md",
    "memory_approval": "memory-plan-review-v1.json",
    "memory_failure": "memory-failure-evidence-v1.json",
    "allocator_amendment": "ALLOCATOR-AMENDMENT.md",
    "allocator_approval": "allocator-plan-review-v1.json",
    "allocator_failure": "allocator-failure-evidence-v1.json",
    "allocator_raw_failure": "allocator-raw-failure-response-v1.json",
}
CLOSURE_KEYS = {
    "schema",
    "verdict",
    "unix",
    "config",
    "result",
    "work",
    "exit",
    *LINEAGE_KEYS,
    "installed",
    "prehash_metadata_validated",
    "probe_receipts_verified",
    "pre_cap_observations_verified",
    "forward_backward_passes_verified",
    "optimizer_steps_verified",
    "source_files_statted",
    "source_stat_identities",
    "initialized_checkpoint_statted",
    "initialized_checkpoint_stat",
    "seeded_control_checkpoint_statted",
    "seeded_control_checkpoint_stat",
    "historical_tensor_files_rehashed",
    "tensor_files_created",
    "new_tensor_files_rehashed",
    "task_pids_absent",
    "original_lock_released",
    "protected_pid_preserved",
    "strict_zero_each_probe",
    "contains_tensors",
    "files",
    *FLAGS,
}


def _valid_binding(value: Any, expected_path: Path | None = None) -> bool:
    return (
        isinstance(value, Mapping)
        and set(value) == {"path", "bytes", "sha256"}
        and isinstance(value.get("path"), str)
        and (expected_path is None or value["path"] == str(expected_path))
        and type(value.get("bytes")) is int
        and value["bytes"] >= 0
        and isinstance(value.get("sha256"), str)
        and len(value["sha256"]) == 64
    )


def _valid_stat_identity(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and set(value) == {"path", "bytes", "device", "inode", "mtime_ns"}
        and isinstance(value.get("path"), str)
        and bool(value["path"])
        and all(
            type(value.get(key)) is int and value[key] >= 0
            for key in ("bytes", "device", "inode", "mtime_ns")
        )
        and value["bytes"] > 0
        and value["device"] > 0
        and value["inode"] > 0
    )


def decode_remote_payload(
    raw_response: str, installed: Mapping[str, str], remote: Path
) -> tuple[dict[str, bytes], dict[str, Any]]:
    payload = json.loads(raw_response)
    if not isinstance(payload, Mapping) or set(payload) != {"closure", "files_base64"}:
        raise ValueError("feasibility transport envelope changed")
    closure = payload.get("closure")
    encoded = payload.get("files_base64")
    if not isinstance(closure, dict) or not isinstance(encoded, dict):
        raise ValueError("feasibility transport envelope changed")
    try:
        transported = {
            name: __import__("base64").b64decode(value, validate=True)
            for name, value in encoded.items()
            if isinstance(name, str) and isinstance(value, str)
        }
    except Exception as error:
        raise ValueError("feasibility transport encoding changed") from error
    if len(transported) != len(encoded):
        raise ValueError("feasibility transport encoding changed")
    validate_retry_bindings(closure)
    metadata = expected_metadata()
    files = closure.get("files")
    source_stats = closure.get("source_stat_identities")
    task_pids = closure.get("task_pids_absent")
    if (
        set(closure) != CLOSURE_KEYS
        or closure.get("schema")
        != "olmo-granite-two-source-gate-feasibility-allocator42-physical-closure/v1"
        or closure.get("verdict") != "PASS_ALLOCATOR42_FEASIBILITY_PHYSICAL_CLOSURE"
        or not finite(closure.get("unix"))
        or not _valid_binding(closure.get("config"), remote / "code-v1/protocol-h100-v1.json")
        or not _valid_binding(closure.get("result"), remote / "attempt-v1/run-v1/result.json")
        or not _valid_binding(closure.get("work"), remote / "attempt-v1/run-v1/WORK-COMPLETE.json")
        or not _valid_binding(closure.get("exit"), remote / "attempt-v1/exit.json")
        or any(
            not _valid_binding(
                closure.get(key), remote / "code-v1" / LINEAGE_FILES[key]
            )
            for key in LINEAGE_KEYS
        )
        or closure.get("installed") != dict(installed)
        or closure.get("prehash_metadata_validated") is not True
        or closure.get("pre_cap_observations_verified") != 4
        or closure.get("probe_receipts_verified") != 4
        or closure.get("forward_backward_passes_verified") != 8
        or closure.get("optimizer_steps_verified") != 4
        or closure.get("source_files_statted") != 2
        or not isinstance(source_stats, list)
        or len(source_stats) != 2
        or any(not _valid_stat_identity(row) for row in source_stats)
        or len({row["path"] for row in source_stats}) != 2
        or closure.get("initialized_checkpoint_statted") is not True
        or not _valid_stat_identity(closure.get("initialized_checkpoint_stat"))
        or closure.get("seeded_control_checkpoint_statted") is not True
        or not _valid_stat_identity(closure.get("seeded_control_checkpoint_stat"))
        or closure.get("historical_tensor_files_rehashed") != 0
        or closure.get("tensor_files_created") != 0
        or closure.get("new_tensor_files_rehashed") != 0
        or closure.get("strict_zero_each_probe") is not True
        or closure.get("original_lock_released") is not True
        or closure.get("protected_pid_preserved") != 68068
        or not isinstance(task_pids, list)
        or len(task_pids) != 2
        or any(type(pid) is not int or pid <= 0 for pid in task_pids)
        or len(set(task_pids)) != 2
        or closure.get("contains_tensors") is not False
        or any(closure.get(key) is not value for key, value in FLAGS.items())
        or set(transported) != metadata
        or not isinstance(files, Mapping)
        or set(files) != metadata
        or any(Path(name).suffix == ".pt" for name in transported)
        or any(
            not _valid_binding(files[name], remote / "attempt-v1" / name)
            or files[name]["bytes"] != len(raw)
            or files[name]["sha256"] != hashlib.sha256(raw).hexdigest()
            for name, raw in transported.items()
        )
        or closure["result"] != files["run-v1/result.json"]
        or closure["work"] != files["run-v1/WORK-COMPLETE.json"]
        or closure["exit"] != files["exit.json"]
    ):
        raise ValueError("feasibility physical closure changed")
    return transported, closure


def _collect() -> None:
    destination = ROOT / "retrieved-feasibility-allocator42-v1"
    receipt_path = ROOT / "feasibility-allocator42-physical-closure-v1.json"
    error_path = ROOT / "feasibility-allocator42-collector-error-v1.json"
    if destination.exists() or receipt_path.exists():
        raise FileExistsError("feasibility collection output already exists")
    try:
        import operate  # pyright: ignore[reportMissingImports]

        installed = validate_upload_manifest(Path(str(operate.REMOTE)))
        response = operate.transport()._remote_python(
            "h100",
            REMOTE_CHECK,
            [str(operate.REMOTE), json.dumps(installed)],
            timeout=600,
        )
        transported, closure = decode_remote_payload(
            response.stdout, installed, Path(str(operate.REMOTE))
        )
        receipt_raw = (
            json.dumps(closure, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode()
        published_identity: tuple[int, int] | None = None
        receipt_published = False
        try:
            published_identity = publish_metadata_tree(destination, transported)
            publish_exclusive_file(receipt_path, receipt_raw)
            receipt_published = True
        except BaseException:
            if published_identity is not None:
                remove_owned_tree(destination, published_identity)
            if receipt_published:
                receipt_path.unlink(missing_ok=True)
                fsync_directory(ROOT)
            raise
    except BaseException as error:
        record_failure(error_path, error)
        raise


def main() -> None:
    descriptor = os.open(ROOT, os.O_RDONLY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("feasibility collection is already active") from error
        _collect()
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


if __name__ == "__main__":
    main()
