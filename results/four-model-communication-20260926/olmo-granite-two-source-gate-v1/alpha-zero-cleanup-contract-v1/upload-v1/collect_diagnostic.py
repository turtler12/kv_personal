"""Collect the no-step alpha-zero diagnostic using metadata and stat identities only."""

from __future__ import annotations

import base64
import hashlib
import json
import math
from pathlib import Path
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
ARMS = ("control", "treatment")
BOUNDARIES = (
    "feature",
    "normalized_feature",
    "encoded_latent",
    "aligned_latent",
    "decoded_content",
    "mapped_cache",
    "logits",
    "kl",
    "nll",
)
PARAMETERS = (
    "encoder",
    "decoder",
    "bias",
    "residual_down",
    "residual_up",
    "film_scale_weight",
    "film_scale_bias",
    "film_shift_weight",
    "film_shift_bias",
)
RUN_FILES = {
    "run-v1/RUN.json",
    "run-v1/admission.json",
    "run-v1/runtime-controls.json",
    "run-v1/resources.jsonl",
    "run-v1/arms/control.json",
    "run-v1/arms/treatment.json",
    "run-v1/cleanups/control.json",
    "run-v1/cleanups/treatment.json",
    "run-v1/result.json",
    "run-v1/WORK-COMPLETE.json",
}
TRANSPORT_FILES = RUN_FILES | {
    "dispatch.json",
    "monitor-launch.json",
    "monitor.log",
    "launch.json",
    "run.log",
    "exit.json",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def finite(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def canonical(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError(f"{label} flags changed")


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
    dispatch_keys = {"schema", "monitor_pid", "unix", "config_sha256", "output", *FLAGS}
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
        dispatch.get("unix"),
        launch.get("started_unix"),
        run.get("started_unix"),
        work.get("completed_unix"),
        end.get("finished_unix"),
    )
    if (
        dispatch.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-diagnostic-dispatch/v1"
        or monitor.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-diagnostic-monitor-launch/v1"
        or run.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-diagnostic-run/v1"
        or work.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-diagnostic-work-complete/v1"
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
        or not dispatch["unix"]
        <= launch["started_unix"]
        <= run["started_unix"]
        <= work["completed_unix"]
        <= end["finished_unix"]
    ):
        raise ValueError("lifecycle crosslink changed")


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
            "host_rss_limit_bytes",
            *FLAGS,
        }
        or row.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-diagnostic-runtime-controls/v1"
        or row.get("seed") != 2026100222
        or row.get("cuda_visible_devices") != config["cuda"]["gpu_uuid"]
        or row.get("cublas_workspace_config") != ":4096:8"
        or row.get("deterministic_algorithms") is not True
        or row.get("matmul_allow_tf32") is not False
        or row.get("cudnn_allow_tf32") is not False
        or row.get("allocator_limit_bytes") != config["cuda"]["allocator_limit_bytes"]
        or row.get("host_rss_limit_bytes") != 64 << 30
    ):
        raise ValueError("runtime controls changed")


def validate_admission(row: Mapping[str, Any], config: Mapping[str, Any]) -> None:
    false_flags(row, "admission")
    cuda = config["cuda"]
    gpu, host, processes = row.get("gpu"), row.get("host_memory"), row.get("processes")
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
        or row.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-diagnostic-admission/v1"
        or not isinstance(gpu, Mapping)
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
        or len(processes) != 1
        or not isinstance(processes[0], Mapping)
        or set(processes[0]) != {"pid", "used_bytes"}
        or processes[0].get("pid") != cuda["protected_pid"]
        or type(processes[0].get("used_bytes")) is not int
        or processes[0]["used_bytes"] < 0
        or row.get("own_bytes") != 0
        or type(row.get("free_disk_bytes")) is not int
        or row["free_disk_bytes"] < cuda["disk_reserve_bytes"]
        or not finite(row.get("unix"))
    ):
        raise ValueError("admission changed")


def validate_resource_evidence(
    rows: list[Mapping[str, Any]], config: Mapping[str, Any], pid: int
) -> None:
    stages = [
        f"{arm}-{suffix}"
        for arm in ARMS
        for suffix in ("target-model-loaded", "initializer-loaded", "pass-complete")
    ]
    if [row.get("stage") for row in rows] != stages:
        raise ValueError("resource stages changed")
    cuda = config["cuda"]
    previous = -math.inf
    expected_keys = {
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
    for row in rows:
        gpu, host, processes = (
            row.get("gpu"),
            row.get("host_memory"),
            row.get("processes"),
        )
        counters = (
            "allocated_bytes",
            "reserved_bytes",
            "peak_allocated_bytes",
            "peak_reserved_bytes",
        )
        if (
            set(row) != expected_keys
            or not isinstance(gpu, Mapping)
            or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
            or gpu.get("uuid") != cuda["gpu_uuid"]
            or any(
                type(gpu.get(key)) is not int or gpu[key] < 0
                for key in ("free_bytes", "total_bytes")
            )
            or gpu["total_bytes"] <= 0
            or gpu["free_bytes"] > gpu["total_bytes"]
            or not isinstance(host, Mapping)
            or set(host) != {"available_bytes", "process_rss_bytes"}
            or any(type(host.get(key)) is not int or host[key] < 0 for key in host)
            or host["available_bytes"] < cuda["minimum_host_available_bytes"]
            or host["process_rss_bytes"] >= 64 << 30
            or not isinstance(processes, list)
            or len(processes) != 2
            or any(
                not isinstance(item, Mapping)
                or set(item) != {"pid", "used_bytes"}
                or type(item["pid"]) is not int
                or type(item["used_bytes"]) is not int
                or item["used_bytes"] < 0
                for item in processes
            )
            or {item["pid"] for item in processes} != {cuda["protected_pid"], pid}
            or len({item["pid"] for item in processes}) != 2
            or row.get("own_bytes")
            != next(item["used_bytes"] for item in processes if item["pid"] == pid)
            or row["own_bytes"] > cuda["process_ceiling_bytes"]
            or type(row.get("free_disk_bytes")) is not int
            or row["free_disk_bytes"] < cuda["disk_reserve_bytes"]
            or any(type(row.get(key)) is not int or row[key] < 0 for key in counters)
            or row["allocated_bytes"] > row["reserved_bytes"]
            or row["allocated_bytes"] > row["peak_allocated_bytes"]
            or row["reserved_bytes"] > row["peak_reserved_bytes"]
            or row["peak_allocated_bytes"] > row["peak_reserved_bytes"]
            or row["peak_reserved_bytes"] > cuda["allocator_limit_bytes"]
            or not finite(row.get("unix"))
            or row["unix"] < previous
        ):
            raise ValueError("resource evidence changed")
        previous = row["unix"]


def validate_snapshot(row: Mapping[str, Any], *, cache: bool = False) -> None:
    if cache:
        components = row.get("components")
        if (
            set(row) != {"components", "raw_digest", "legacy_digest", "bytes"}
            or not isinstance(components, list)
            or len(components) != 80
            or [
                (item.get("layer"), item.get("kind"))
                for item in components
                if isinstance(item, Mapping)
            ]
            != [(layer, kind) for layer in range(40) for kind in ("key", "value")]
        ):
            raise ValueError("mapped-cache snapshot changed")
        for item in components:
            if not isinstance(item, Mapping) or set(item) != {
                "layer",
                "kind",
                "dtype",
                "shape",
                "raw_digest",
                "legacy_digest",
                "bytes",
            }:
                raise ValueError("mapped-cache component changed")
            validate_snapshot(
                {
                    key: item[key]
                    for key in (
                        "dtype",
                        "shape",
                        "raw_digest",
                        "legacy_digest",
                        "bytes",
                    )
                }
            )
        if (
            row.get("raw_digest")
            != canonical([item["raw_digest"] for item in components])
            or row.get("legacy_digest")
            != canonical([item["legacy_digest"] for item in components])
            or row.get("bytes") != sum(item["bytes"] for item in components)
        ):
            raise ValueError("mapped-cache aggregate changed")
        return
    if (
        set(row) != {"dtype", "shape", "raw_digest", "legacy_digest", "bytes"}
        or not isinstance(row.get("dtype"), str)
        or not isinstance(row.get("shape"), list)
        or any(type(value) is not int or value < 0 for value in row["shape"])
        or type(row.get("bytes")) is not int
        or row["bytes"] < 0
        or any(
            not isinstance(row.get(key), str) or len(row[key]) != 64
            for key in ("raw_digest", "legacy_digest")
        )
    ):
        raise ValueError("tensor snapshot changed")


def validate_execution_proofs(
    row: Mapping[str, Any],
    target: Mapping[str, Any],
    pid: int,
    model_id: str,
    model_artifacts_sha256: str,
) -> None:
    rendered = row.get("rendered_tokens")
    prefix = rendered.get("prefix_ids") if isinstance(rendered, Mapping) else None
    continuation = (
        rendered.get("continuation_ids") if isinstance(rendered, Mapping) else None
    )
    targets = rendered.get("target_ids") if isinstance(rendered, Mapping) else None
    frozen_prefix, frozen_continuation, frozen_targets = (
        target.get("prefix_ids", {}),
        target.get("continuation_ids", {}),
        target.get("target_ids", {}),
    )
    if not all(isinstance(value, list) for value in (prefix, continuation, targets)):
        raise ValueError("rendered token proof changed")
    assert isinstance(prefix, list)
    assert isinstance(continuation, list)
    assert isinstance(targets, list)
    if (
        not isinstance(rendered, Mapping)
        or set(rendered)
        != {
            "prefix_ids",
            "prefix_ids_sha256",
            "continuation_ids",
            "continuation_ids_sha256",
            "target_ids",
            "target_ids_sha256",
        }
        or any(
            type(token) is not int or token < 0
            for values in (prefix, continuation, targets)
            for token in values
        )
        or len(prefix) != 708
        or len(continuation) != 65
        or len(targets) != 64
        or continuation[1:] != targets
        or rendered.get("prefix_ids_sha256") != canonical(prefix)
        or rendered.get("continuation_ids_sha256") != canonical(continuation)
        or rendered.get("target_ids_sha256") != canonical(targets)
        or frozen_prefix != {"count": len(prefix), "sha256": canonical(prefix)}
        or frozen_continuation
        != {"count": len(continuation), "sha256": canonical(continuation)}
        or frozen_targets != {"count": len(targets), "sha256": canonical(targets)}
    ):
        raise ValueError("rendered token proof changed")
    for trace_key, proof_key, cached, purpose in (
        ("teacher_trace", "teacher_proof", False, "alpha_zero_diagnostic_teacher"),
        ("mapped_trace", "mapped_proof", True, "alpha_zero_diagnostic_mapped"),
    ):
        trace, proof = row.get(trace_key), row.get(proof_key)
        event = trace[0] if isinstance(trace, list) and len(trace) == 1 else None
        consumed = (
            proof.get("consumed_input_ids") if isinstance(proof, Mapping) else None
        )
        proof_targets = proof.get("target_ids") if isinstance(proof, Mapping) else None
        if not isinstance(consumed, list) or not isinstance(proof_targets, list):
            raise ValueError("execution token proof changed")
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
            or any(type(token) is not int or token < 0 for token in consumed)
            or proof_targets != targets
            or proof.get("prefix_tokens") != len(prefix)
            or proof.get("input_tokens") != len(consumed)
            or proof.get("input_ids_sha256") != canonical([consumed])
            or proof.get("target_ids_sha256") != canonical([targets])
            or proof.get("scored_tokens") != 64
            or event.get("model_id") != model_id
            or event.get("model_artifacts_sha256") != model_artifacts_sha256
            or event.get("purpose") != purpose
            or event.get("process_id") != pid
            or event.get("input_tokens") != len(consumed)
            or event.get("input_ids_sha256") != canonical([consumed])
        ):
            raise ValueError("execution token proof changed")
        if cached:
            if (
                consumed != continuation[:-1]
                or proof.get("execution_kind") != "cached_suffix"
                or proof.get("cache_tokens_consumed") != len(prefix)
                or event.get("cache_present") is not True
                or event.get("cache_seq_length") != len(prefix)
                or event.get("prefix_tokens_forwarded") != 0
                or event.get("generated_native_prefix") is not False
                or event.get("used_native_prefix") is not False
            ):
                raise ValueError("mapped suffix proof changed")
        elif (
            consumed != prefix + continuation[:-1]
            or proof.get("execution_kind") != "native_full"
            or proof.get("cache_tokens_consumed") != 0
            or event.get("cache_present") is not False
            or event.get("cache_seq_length") != 0
            or event.get("prefix_tokens_forwarded") != len(prefix)
            or event.get("generated_native_prefix") is not True
            or event.get("used_native_prefix") is not True
        ):
            raise ValueError("teacher native-full proof changed")


def validate_numeric_comparison(row: Mapping[str, Any]) -> None:
    if (
        set(row)
        != {
            "dtype_equal",
            "shape_equal",
            "raw_digest_equal",
            "element_mismatch_count",
            "maximum_absolute_difference",
            "relative_error",
        }
        or row.get("dtype_equal") is not True
        or row.get("shape_equal") is not True
        or type(row.get("raw_digest_equal")) is not bool
        or type(row.get("element_mismatch_count")) is not int
        or row["element_mismatch_count"] < 0
        or not finite(row.get("maximum_absolute_difference"))
        or row["maximum_absolute_difference"] < 0
        or not finite(row.get("relative_error"))
        or row["relative_error"] < 0
    ):
        raise ValueError("fresh numeric comparison changed")


def validate_arm(row: Mapping[str, Any], arm: str) -> None:
    expected = {
        "schema",
        "arm",
        "case_id",
        "training_step",
        "source_dtype",
        "source_stat",
        "initialized_checkpoint_stat",
        "parameter_versions_before",
        "parameter_versions_after",
        "parameter_versions_unchanged",
        "source_only",
        "recipient_frozen",
        "source_frozen",
        "boundaries",
        "normal_gradients",
        "alpha_gradient",
        "rendered_tokens",
        "teacher_trace",
        "teacher_proof",
        "mapped_trace",
        "mapped_proof",
        "forward_backward_passes",
        "optimizer_steps",
        "updates",
        "endpoints_written",
        *FLAGS,
    }
    expected.add(
        "preserved_control_comparison"
        if arm == "control"
        else "fresh_control_comparison"
    )
    if arm == "control":
        expected.add("cpu_reference_bytes")
    false_flags(row, "arm")
    boundaries = row.get("boundaries")
    gradients = row.get("normal_gradients")
    alpha = row.get("alpha_gradient")
    versions_before = row.get("parameter_versions_before")
    versions_after = row.get("parameter_versions_after")
    version_keys = set(PARAMETERS) | ({"alpha"} if arm == "treatment" else set())
    if (
        set(row) != expected
        or row.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-diagnostic-arm/v1"
        or row.get("arm") != arm
        or row.get("case_id") != "wikitext-train-c0ab49320a3fd6cb02adf251"
        or row.get("training_step") != 1692
        or row.get("source_dtype") != "torch.float32"
        or not isinstance(versions_before, Mapping)
        or not isinstance(versions_after, Mapping)
        or set(versions_before) != version_keys
        or set(versions_after) != version_keys
        or any(
            type(value) is not int or value < 0 for value in versions_before.values()
        )
        or versions_before != versions_after
        or row.get("parameter_versions_unchanged") is not True
        or row.get("source_only") is not True
        or row.get("recipient_frozen") is not True
        or row.get("source_frozen") is not True
        or not isinstance(boundaries, Mapping)
        or set(boundaries) != set(BOUNDARIES)
        or not isinstance(gradients, Mapping)
        or set(gradients) != set(PARAMETERS)
        or not isinstance(alpha, Mapping)
        or set(alpha) != {"present", "finite", "norm"}
        or alpha.get("present") is not (arm == "treatment")
        or alpha.get("finite") is not True
        or not finite(alpha.get("norm"))
        or alpha["norm"] < 0
        or row.get("forward_backward_passes") != 1
        or row.get("optimizer_steps") != 0
        or row.get("updates") != 0
        or row.get("endpoints_written") != 0
    ):
        raise ValueError("diagnostic arm changed")
    for name, snapshot in boundaries.items():
        validate_snapshot(snapshot, cache=name == "mapped_cache")
    for snapshot in gradients.values():
        validate_snapshot(snapshot)
    if arm == "control":
        comparison = row["preserved_control_comparison"]
        if (
            not isinstance(comparison, Mapping)
            or set(comparison) != {"boundaries", "normal_gradients"}
            or set(comparison["boundaries"]) != set(BOUNDARIES)
            or set(comparison["normal_gradients"]) != set(PARAMETERS)
            or any(
                not isinstance(value, Mapping)
                or set(value) != {"legacy_digest_equal"}
                or type(value["legacy_digest_equal"]) is not bool
                for group in comparison.values()
                for value in group.values()
            )
            or type(row.get("cpu_reference_bytes")) is not int
            or row["cpu_reference_bytes"]
            != sum(value["bytes"] for value in boundaries.values())
            + sum(value["bytes"] for value in gradients.values())
            or not 0 < row["cpu_reference_bytes"] < 6 << 30
        ):
            raise ValueError("preserved-control comparison changed")
    else:
        comparison = row["fresh_control_comparison"]
        if not isinstance(comparison, Mapping) or set(comparison) != {
            *BOUNDARIES,
            *(f"gradient:{name}" for name in PARAMETERS),
        }:
            raise ValueError("fresh-control comparison changed")
        for name, value in comparison.items():
            if name == "mapped_cache":
                components = (
                    value.get("components") if isinstance(value, Mapping) else None
                )
                if (
                    not isinstance(value, Mapping)
                    or set(value) != {"components", "all_exact"}
                    or not isinstance(components, list)
                    or len(components) != len(boundaries["mapped_cache"]["components"])
                    or type(value.get("all_exact")) is not bool
                ):
                    raise ValueError("fresh mapped-cache comparison changed")
                for component in components:
                    validate_numeric_comparison(component)
                expected_all_exact = all(
                    component["dtype_equal"]
                    and component["shape_equal"]
                    and component["raw_digest_equal"]
                    and component["element_mismatch_count"] == 0
                    for component in components
                )
                if value["all_exact"] is not expected_all_exact:
                    raise ValueError("fresh mapped-cache exactness changed")
            else:
                validate_numeric_comparison(value)


def validate_result(
    result: Mapping[str, Any],
    *,
    config_sha256: str,
    bindings: Mapping[str, Mapping[str, Any]],
) -> None:
    expected = {
        "schema",
        "config_sha256",
        "arms",
        "cleanups",
        "resources",
        "runtime_controls",
        "forward_backward_passes",
        "optimizer_constructed",
        "optimizer_steps",
        "gradient_clipping_performed",
        "updates",
        "endpoints_written",
        "tensor_outputs_written",
        "training_performed",
        "evaluation_performed",
        "strict_zero_each_arm",
        "diagnosis_only",
        *FLAGS,
    }
    false_flags(result, "result")
    if (
        set(result) != expected
        or result.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-diagnostic-result/v1"
        or result.get("config_sha256") != config_sha256
        or result.get("arms") != [bindings["control"], bindings["treatment"]]
        or result.get("cleanups")
        != [bindings["control_cleanup"], bindings["treatment_cleanup"]]
        or result.get("resources") != bindings["resources"]
        or result.get("runtime_controls") != bindings["runtime_controls"]
        or result.get("forward_backward_passes") != 2
        or result.get("optimizer_constructed") is not False
        or result.get("optimizer_steps") != 0
        or result.get("gradient_clipping_performed") is not False
        or result.get("updates") != 0
        or result.get("endpoints_written") != 0
        or result.get("tensor_outputs_written") != 0
        or result.get("training_performed") is not False
        or result.get("evaluation_performed") is not False
        or result.get("strict_zero_each_arm") is not True
        or result.get("diagnosis_only") is not True
    ):
        raise ValueError("diagnostic result changed")


REMOTE_CHECK = r"""
import base64,fcntl,hashlib,importlib.util,json,os,pathlib,subprocess,sys
root=pathlib.Path(sys.argv[1]);attempt=root/'attempt-v1';run=attempt/'run-v1';config_path=root/'code-v1/protocol-h100-v1.json'
def bind(path):
 raw=path.read_bytes();return {'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
def read(path):
 if path.is_symlink() or not path.is_file():raise RuntimeError('regular metadata required')
 value=json.loads(path.read_bytes())
 if not isinstance(value,dict):raise RuntimeError('metadata object required')
 return value
spec=importlib.util.spec_from_file_location('phase',root/'code-v1/diagnostic_phase.py');phase=importlib.util.module_from_spec(spec);spec.loader.exec_module(phase)
cspec=importlib.util.spec_from_file_location('collector',root/'code-v1/collect_diagnostic.py');collector=importlib.util.module_from_spec(cspec);cspec.loader.exec_module(collector)
config=read(config_path);config_sha=hashlib.sha256(config_path.read_bytes()).hexdigest();validated=phase.validate_config(config,config_path,config_sha)
dispatch=read(attempt/'dispatch.json');monitor=read(attempt/'monitor-launch.json');launch=read(attempt/'launch.json');end=read(attempt/'exit.json');runrow=read(run/'RUN.json');work=read(run/'WORK-COMPLETE.json');admission=read(run/'admission.json');controls=read(run/'runtime-controls.json')
args=['/home/ubuntu/model-mesh-20260926/runtime/bin/python',str(root/'code-v1/launch_diagnostic.py'),'--config',str(config_path),'--config-sha256',config_sha,'--monitor']
collector.validate_lifecycle(dispatch,monitor,launch,end,runrow,work,config_sha256=config_sha,output=str(run),monitor_arguments=args,result_binding=bind(run/'result.json'))
collector.validate_admission(admission,validated['predecessor']);collector.validate_runtime_controls(controls,validated['predecessor'])
arms={name:read(run/'arms'/f'{name}.json') for name in ('control','treatment')}
target=validated['inputs']['indexed'][phase.CASE_ID]['render_checks']['granite']
source_record=validated['inputs']['source_records'][phase.CASE_ID];source_stat=source_record['stat_identity']
checkpoint=pathlib.Path(validated['predecessor']['initialized_checkpoint']['path']);checkpoint_stat=validated['inputs']['checkpoint_identities'][str(checkpoint)]
for name,row in arms.items():
 collector.validate_arm(row,name)
 collector.validate_execution_proofs(row,target,launch['pid'],validated['base'].TARGET_IDENTITY,validated['base'].TARGET_ARTIFACT)
 if row['source_stat']!=source_stat or row['initialized_checkpoint_stat']!=checkpoint_stat:raise RuntimeError('arm historical stat binding changed')
cleanups={name:read(run/'cleanups'/f'{name}.json') for name in ('control','treatment')}
if any(value!={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True} for value in cleanups.values()):raise RuntimeError('strict-zero cleanup changed')
resources=[json.loads(line) for line in (run/'resources.jsonl').read_text().splitlines()]
phase.validate_resource_evidence(resources,validated['predecessor'],launch['pid']);collector.validate_resource_evidence(resources,validated['predecessor'],launch['pid'])
result=read(run/'result.json');bindings={'control':bind(run/'arms/control.json'),'treatment':bind(run/'arms/treatment.json'),'control_cleanup':bind(run/'cleanups/control.json'),'treatment_cleanup':bind(run/'cleanups/treatment.json'),'resources':bind(run/'resources.jsonl'),'runtime_controls':bind(run/'runtime-controls.json')};collector.validate_result(result,config_sha256=config_sha,bindings=bindings)
metadata={};tensors=[]
for path in attempt.rglob('*'):
 if path.is_symlink():raise RuntimeError('symlink in output')
 if path.is_file():
  name=str(path.relative_to(attempt))
  if path.suffix=='.pt':tensors.append(path)
  else:metadata[name]=path
expected={'dispatch.json','monitor-launch.json','monitor.log','launch.json','run.log','exit.json','run-v1/RUN.json','run-v1/admission.json','run-v1/runtime-controls.json','run-v1/resources.jsonl','run-v1/arms/control.json','run-v1/arms/treatment.json','run-v1/cleanups/control.json','run-v1/cleanups/treatment.json','run-v1/result.json','run-v1/WORK-COMPLETE.json'}
if tensors or set(metadata)!=expected:raise RuntimeError('diagnostic physical inventory changed')
source=pathlib.Path(source_record['file']['path'])
if validated['base'].stat_identity(source)!=source_stat or validated['base'].stat_identity(checkpoint)!=checkpoint_stat:raise RuntimeError('historical stat identity changed')
pids={launch['pid'],launch['monitor_pid']}
if any(pathlib.Path('/proc',str(pid)).exists() for pid in pids):raise RuntimeError('task pid alive')
with pathlib.Path(config['lock']['path']).open() as lock:
 s=os.fstat(lock.fileno())
 if (s.st_dev,s.st_ino)!=(config['lock']['device'],config['lock']['inode']):raise RuntimeError('lock changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=15);owners=[line for line in raw.splitlines() if line.strip() and line.split(',')[0].strip()==config['cuda']['gpu_uuid']]
parsed=[{'pid':int(line.split(',')[1].strip()),'used_memory':int(line.split(',')[2].strip())} for line in owners]
if len(parsed)!=1 or parsed[0]['pid']!=config['cuda']['protected_pid'] or parsed[0]['used_memory']<0:raise RuntimeError('protected owner closure changed')
runbindings={name:bind(path) for name,path in metadata.items() if name.startswith('run-v1/')};closure={'schema':'olmo-granite-two-source-gate-alpha-zero-cleanup-contract-physical-closure/v1','verdict':'PASS_ALPHA_ZERO_CLEANUP_CONTRACT_PHYSICAL_CLOSURE','config':bind(config_path),'result':bind(run/'result.json'),'prehash_metadata_validated':True,'source_files_statted':1,'source_stat_identities':[source_stat],'checkpoint_files_statted':1,'checkpoint_stat_identities':[checkpoint_stat],'historical_tensor_files_rehashed':0,'new_tensor_files':0,'contains_tensors':False,'strict_zero_cleanups':2,'task_pids_absent':sorted(pids),'original_lock_released':True,'files':runbindings,**collector.FLAGS}
print(json.dumps({'files':{name:base64.b64encode(path.read_bytes()).decode() for name,path in metadata.items()},'bindings':{name:bind(path) for name,path in metadata.items()},'closure':closure},sort_keys=True))
"""


def main() -> None:
    destination = ROOT / "retrieved-diagnostic-v1"
    receipt_path = ROOT / "diagnostic-physical-closure-v1.json"
    if destination.exists() or receipt_path.exists():
        raise FileExistsError("diagnostic collection output already exists")
    import operate  # pyright: ignore[reportMissingImports]

    response = operate.transport()._remote_python(
        "h100",
        REMOTE_CHECK,
        [str(operate.REMOTE)],
        timeout=300,
    )
    payload = json.loads(response.stdout)
    closure = payload["closure"]
    if (
        closure.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-cleanup-contract-physical-closure/v1"
        or closure.get("verdict") != "PASS_ALPHA_ZERO_CLEANUP_CONTRACT_PHYSICAL_CLOSURE"
        or closure.get("contains_tensors") is not False
        or closure.get("historical_tensor_files_rehashed") != 0
        or closure.get("new_tensor_files") != 0
        or closure.get("strict_zero_cleanups") != 2
        or set(closure.get("files", {})) != RUN_FILES
        or set(payload.get("files", {})) != TRANSPORT_FILES
        or set(payload.get("bindings", {})) != TRANSPORT_FILES
        or any(closure.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("diagnostic physical closure changed")
    destination.mkdir()
    for name, encoded in payload["files"].items():
        raw = base64.b64decode(encoded, validate=True)
        expected = payload["bindings"][name]
        if (
            len(raw) != expected["bytes"]
            or hashlib.sha256(raw).hexdigest() != expected["sha256"]
        ):
            raise ValueError("diagnostic transport changed")
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
    closure["collector_sha256"] = sha256(Path(__file__))
    with receipt_path.open("x") as stream:
        json.dump(closure, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
