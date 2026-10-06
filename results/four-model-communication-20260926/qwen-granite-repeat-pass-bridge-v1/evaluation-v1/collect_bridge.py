"""Collect bridge metadata after stat-only validation of 130 historical tensors.

The remote checker validates all metadata before statting historical tensors. It
never hashes or transports source, native-reference, or checkpoint tensor bytes.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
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
LABELS = ("current_endpoint_00576",)
ARMS = {
    "native_cached",
    "mapped_correct_source",
    "physical_source_zero",
    "within_bucket_wrong_source",
    "seeded_untrained",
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


def false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError(f"{label} flags changed")


def finite(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def validate_admission(row: Mapping[str, Any], config: Mapping[str, Any]) -> None:
    expected = {
        "schema",
        "gpu",
        "host_memory",
        "processes",
        "own_bytes",
        "free_disk_bytes",
        "unix",
    }
    cuda = config["cuda"]
    gpu = row.get("gpu")
    host = row.get("host_memory")
    processes = row.get("processes")
    if (
        set(row) != expected
        or row.get("schema")
        != "qwen-granite-repeat-pass-bridge-evaluation-admission/v1"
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
        or any(
            not isinstance(item, Mapping)
            or set(item) != {"pid", "used_bytes"}
            or type(item["pid"]) is not int
            or type(item["used_bytes"]) is not int
            or item["used_bytes"] < 0
            for item in processes
        )
        or len({item["pid"] for item in processes}) != len(processes)
        or processes != cuda["external_owner_baseline"]
        or row.get("own_bytes") != 0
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
            "deterministic_algorithms",
            "cuda_visible_devices",
            "cublas_workspace_config",
            "matmul_allow_tf32",
            "cudnn_allow_tf32",
            *FLAGS,
        }
        or row.get("schema")
        != "qwen-granite-repeat-pass-bridge-evaluation-runtime-controls/v1"
        or row.get("seed") != config["seed"]
        or row.get("deterministic_algorithms") is not True
        or row.get("cuda_visible_devices") != config["cuda"]["gpu_uuid"]
        or row.get("cublas_workspace_config") != ":4096:8"
        or row.get("matmul_allow_tf32") is not False
        or row.get("cudnn_allow_tf32") is not False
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
    ):
        false_flags(value, label)
    if work.get("flags") != FLAGS:
        raise ValueError("work flags changed")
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
        or set(run) != {"schema", "pid", "started_unix", "config_sha256", "worker_id"}
        or set(work)
        != {
            "schema",
            "pid",
            "completed_unix",
            "config_sha256",
            "result",
            "flags",
        }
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
        != "qwen-granite-repeat-pass-bridge-evaluation-dispatch/v1"
        or monitor.get("schema")
        != "qwen-granite-repeat-pass-bridge-evaluation-monitor-launch/v1"
        or run.get("schema") != "qwen-granite-repeat-pass-bridge-evaluation-run/v1"
        or work.get("schema")
        != "qwen-granite-repeat-pass-bridge-evaluation-work-complete/v1"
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
        or run.get("worker_id") != "gh200"
        or work.get("result") != result_binding
        or any(not finite(value) for value in times)
        or dispatch["unix"] > launch["started_unix"]
        or dispatch["unix"] > run["started_unix"]
        or launch["started_unix"] > run["started_unix"]
        or run["started_unix"] > work["completed_unix"]
        or work["completed_unix"] > end["finished_unix"]
    ):
        raise ValueError("lifecycle crosslink changed")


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
    cases = data.get("cases")
    ids = data.get("case_ids")
    donors = data.get("wrong_source_ids")
    evidence = data.get("wrong_source_evidence")
    if (
        not isinstance(cases, list)
        or not isinstance(ids, list)
        or not isinstance(donors, dict)
        or not isinstance(evidence, list)
        or len(cases) != 64
        or ids != [case.get("id") for case in cases]
        or data.get("case_ids_sha256") != canonical(ids)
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
            or row.get("method") != "cyclic_next_within_bucket_in_frozen_dev_order"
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
    proof_keys = {
        "execution_kind",
        "consumed_input_ids",
        "target_ids",
        "input_ids_sha256",
        "target_ids_sha256",
        "input_tokens",
        "prefix_tokens",
        "scored_tokens",
        "cache_tokens_consumed",
    }
    event_keys = {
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
    if (
        set(proof) != proof_keys
        or not isinstance(event, Mapping)
        or set(event) != event_keys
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
        or proof.get("input_tokens") != prefix_count + 64
        or proof.get("prefix_tokens") != prefix_count
        or proof.get("scored_tokens") != 64
        or proof.get("cache_tokens_consumed") != 0
        or event.get("input_tokens") != prefix_count + 64
        or event.get("prefix_tokens_forwarded") != prefix_count
        or event.get("cache_seq_length") != 0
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
            or set(suffix) != proof_keys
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
            or set(suffix_trace[0]) != event_keys
            or suffix.get("execution_kind") != "cached_suffix"
            or suffix.get("input_tokens") != 64
            or suffix.get("prefix_tokens") != prefix_count
            or suffix.get("scored_tokens") != 64
            or suffix.get("cache_tokens_consumed") != prefix_count
            or suffix_trace[0].get("input_tokens") != 64
            or suffix_trace[0].get("cache_seq_length") != prefix_count
            or suffix_trace[0].get("generated_native_prefix") is not False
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
        or not isinstance(prefix, Mapping)
        or set(prefix)
        != {
            "consumed_input_ids",
            "input_ids_sha256",
            "input_tokens",
            "resulting_cache_tokens",
        }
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
        or set(prefix_trace[0]) != event_keys
        or prefix_trace[0].get("input_tokens") != prefix_count
        or prefix_trace[0].get("prefix_tokens_forwarded") != prefix_count
        or prefix_trace[0].get("cache_seq_length") != 0
    ):
        raise ValueError("native prefix token proof changed")


def validate_result_metadata(
    result: Mapping[str, Any],
    inputs: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    config_sha256: str,
    bindings: Mapping[str, Mapping[str, Any]],
    documents: Mapping[str, Any],
    accepted_adapter_manifest: Mapping[str, Any],
    accepted_seeded_manifest: Mapping[str, Any],
    manifest_matcher: Any,
) -> None:
    """Crosslink every result binding and immutable metadata receipt."""
    expected_result = {
        "schema",
        "config_sha256",
        "cases",
        "evaluation_rows",
        "evaluation",
        "frozen_cases",
        "historical_native_references",
        "historical_native_references_frozen",
        "tensor_inventory",
        "checkpoint_identities",
        "seeded_untrained_before",
        "seeded_untrained_after",
        "seeded_untrained_frozen",
        "resources",
        "model_before",
        "model_after",
        "cleanup",
        "strict_zero",
        "training_performed",
        "data_selection_performed",
        "source_capture_performed",
        "native_reference_creation_performed",
        "dev_evaluation_performed",
        *FLAGS,
    }
    false_flags(result, "result")
    evaluation = result.get("evaluation")
    candidate = (
        evaluation.get("current_endpoint_00576")
        if isinstance(evaluation, Mapping)
        else None
    )
    expected_candidate = {
        "scope",
        "label",
        "rows",
        "measurements",
        "adapter_before",
        "adapter_after",
        "adapter_frozen",
        "evaluation_seconds",
        "case_ids",
        *FLAGS,
    }
    if (
        set(result) != expected_result
        or result.get("schema")
        != "qwen-granite-repeat-pass-bridge-evaluation-result/v1"
        or result.get("config_sha256") != config_sha256
        or result.get("cases") != 64
        or result.get("evaluation_rows") != 64
        or result.get("frozen_cases") != {"dev": inputs["dev_cases"]}
        or result.get("historical_native_references") != config["dev_native_references"]
        or result.get("historical_native_references_frozen")
        != config["dev_native_references_frozen"]
        or not isinstance(candidate, Mapping)
        or set(candidate) != expected_candidate
        or candidate.get("scope") != "dev"
        or candidate.get("label") != "current_endpoint_00576"
        or candidate.get("rows") != 64
        or candidate.get("case_ids") != [case["id"] for case in inputs["dev_cases"]]
        or candidate.get("adapter_frozen") is not True
        or not finite(candidate.get("evaluation_seconds"))
        or candidate["evaluation_seconds"] < 0
        or result.get("seeded_untrained_frozen") is not True
        or result.get("strict_zero") is not True
        or result.get("training_performed") is not False
        or result.get("data_selection_performed") is not False
        or result.get("source_capture_performed") is not False
        or result.get("native_reference_creation_performed") is not False
        or result.get("dev_evaluation_performed") is not True
    ):
        raise ValueError("bridge result changed")
    for value in (candidate,):
        false_flags(value, "candidate result")
    result_links = {
        "tensor_inventory": "tensor_inventory",
        "checkpoint_identities": "checkpoint_identities",
        "seeded_untrained_before": "seeded_before",
        "seeded_untrained_after": "seeded_after",
        "resources": "resources",
        "model_before": "model_before",
        "model_after": "model_after",
        "cleanup": "cleanup",
    }
    candidate_links = {
        "measurements": "measurements",
        "adapter_before": "adapter_before",
        "adapter_after": "adapter_after",
    }
    if any(result[key] != bindings[name] for key, name in result_links.items()) or any(
        candidate[key] != bindings[name] for key, name in candidate_links.items()
    ):
        raise ValueError("result metadata binding changed")
    cleanup = documents["cleanup"]
    if cleanup != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
        raise ValueError("strict-zero cleanup changed")
    if (
        documents["model_before"] != inputs["accepted_model_manifest"]
        or documents["model_after"] != documents["model_before"]
        or documents["seeded_before"] != documents["seeded_after"]
        or documents["adapter_before"] != documents["adapter_after"]
        or documents["adapter_before"] != accepted_adapter_manifest
        or not manifest_matcher(accepted_seeded_manifest, documents["seeded_before"])
    ):
        raise ValueError("model, adapter, or seeded-control identity changed")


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
    stages = ["target-model-loaded", "historical-native-validated"]
    for label in LABELS:
        stages.append(f"candidate-{label}-loaded")
        stages.extend(f"case-dev-{label}-{index}" for index in range(1, 65))
        stages.append(f"candidate-{label}-complete")
    stages.append("completed")
    return stages


def validate_resource_evidence(
    rows: list[Mapping[str, Any]], config: Mapping[str, Any], pid: int
) -> None:
    if [row.get("stage") for row in rows] != expected_resource_stages():
        raise ValueError("resource stages changed")
    cuda = config["cuda"]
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
    previous_unix = -math.inf
    for row in rows:
        gpu = row.get("gpu")
        host = row.get("host_memory")
        processes = row.get("processes")
        counters = (
            "allocated_bytes",
            "reserved_bytes",
            "peak_allocated_bytes",
            "peak_reserved_bytes",
        )
        if (
            set(row) != row_keys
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
            or host["process_rss_bytes"] > cuda["process_rss_ceiling_bytes"]
            or not isinstance(processes, list)
            or len(processes) != 1
            or not isinstance(processes[0], Mapping)
            or set(processes[0]) != {"pid", "used_bytes"}
            or processes[0].get("pid") != pid
            or type(processes[0].get("used_bytes")) is not int
            or processes[0]["used_bytes"] < 0
            or row.get("own_bytes") != processes[0]["used_bytes"]
            or type(row.get("own_bytes")) is not int
            or row["own_bytes"] > cuda["process_ceiling_bytes"]
            or type(row.get("free_disk_bytes")) is not int
            or row["free_disk_bytes"] < cuda["disk_reserve_bytes"]
            or any(type(row.get(key)) is not int or row[key] < 0 for key in counters)
            or row["allocated_bytes"] > row["reserved_bytes"]
            or row["allocated_bytes"] > row["peak_allocated_bytes"]
            or row["reserved_bytes"] > row["peak_reserved_bytes"]
            or row["peak_allocated_bytes"] > row["peak_reserved_bytes"]
            or row["peak_allocated_bytes"] > cuda["allocator_limit_bytes"]
            or row["peak_reserved_bytes"] > cuda["allocator_limit_bytes"]
            or not finite(row.get("unix"))
            or row["unix"] < previous_unix
        ):
            raise ValueError("resource evidence changed")
        previous_unix = row["unix"]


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
        f"run-v1/evaluation/{scope}-{label}-{name}.{suffix}"
        for scope in ("dev", "train")
        for label in LABELS
        for name, suffix in (
            ("adapter-before", "json"),
            ("adapter-after", "json"),
            ("measurements", "jsonl"),
        )
    )
    return names


def validate_metadata_inventory(names: set[str]) -> None:
    if names != expected_metadata_inventory():
        raise ValueError("exact metadata inventory changed")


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
        != "qwen-granite-repeat-pass-bridge-evaluation-runtime-controls/v1"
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
        != "qwen-granite-repeat-pass-bridge-evaluation-admission/v1"
        or not isinstance(gpu, Mapping)
        or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
        or gpu.get("uuid") != cuda["gpu_uuid"]
        or any(type(gpu.get(key)) is not int for key in ("free_bytes", "total_bytes"))
        or gpu["free_bytes"] < cuda["minimum_free_bytes"]
        or not isinstance(host, Mapping)
        or set(host) != {"available_bytes", "process_rss_bytes"}
        or any(type(host.get(key)) is not int for key in host)
        or host["available_bytes"] < cuda["minimum_host_available_bytes"]
        or host["process_rss_bytes"] > cuda["process_rss_ceiling_bytes"]
        or not isinstance(processes, list)
        or processes != cuda["external_owner_baseline"]
        or admission.get("own_bytes") != 0
        or type(admission.get("free_disk_bytes")) is not int
        or admission["free_disk_bytes"] < sum(config["tensor_budget"].values())
        or not isinstance(admission.get("unix"), (int, float))
        or isinstance(admission.get("unix"), bool)
        or not math.isfinite(admission["unix"])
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
            or not isinstance(row_host, Mapping)
            or set(row_host) != {"available_bytes", "process_rss_bytes"}
            or any(type(row_host.get(key)) is not int for key in row_host)
            or row_host["available_bytes"] < cuda["minimum_host_available_bytes"]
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
        ):
            raise ValueError("resource evidence changed")
    records = native_manifest.get("records")
    if (
        native_manifest.get("schema")
        != "qwen-granite-repeat-pass-native-reference-manifest/v1"
        or not isinstance(records, list)
        or len(records) != 64
        or native_manifest.get("files") != 64
        or native_manifest.get("bytes")
        != sum(record.get("file", {}).get("bytes", -1) for record in records)
        or any(native_manifest.get(key) is not value for key, value in FLAGS.items())
        or native_freeze.get("schema")
        != "qwen-granite-repeat-pass-native-references-frozen/v1"
        or native_freeze.get("cases") != 64
        or native_freeze.get("bytes") != native_manifest.get("bytes")
        or native_freeze.get("candidate_evaluation_observed") is not False
        or any(native_freeze.get(key) is not value for key, value in FLAGS.items())
        or tensor_inventory.get("schema")
        != "qwen-granite-repeat-pass-bridge-evaluation-tensor-inventory/v1"
        or tensor_inventory.get("files") != 64
        or tensor_inventory.get("bytes") != native_manifest.get("bytes")
        or tensor_inventory.get("records")
        != [{"case_id": row.get("case_id"), "file": row.get("file")} for row in records]
        or any(tensor_inventory.get(key) is not value for key, value in FLAGS.items())
        or seeded_before != seeded_after
        or result.get("seeded_untrained_frozen") is not True
    ):
        raise ValueError("native freeze, inventory, or seeded control changed")


# This checker is sent to the authorized GH200. It validates metadata, lifecycle,
# and historical stat identities without hashing any historical tensor bytes.
REMOTE_CHECK = r"""
import fcntl,hashlib,importlib.util,json,math,os,pathlib,subprocess,sys,time
root=pathlib.Path(sys.argv[1]);installed=json.loads(sys.argv[2]);attempt=root/'attempt-v1';run=attempt/'run-v1';config_path=root/'code-v1/protocol-gh200-v1.json'
FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False}
def bind(path):
 raw=path.read_bytes();return {'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
def read(path):
 if path.is_symlink() or not path.is_file():raise RuntimeError('regular metadata required')
 value=json.loads(path.read_bytes())
 if not isinstance(value,dict):raise RuntimeError('metadata object required')
 return value
def statrow(path):
 if path.is_symlink() or not path.is_file():raise RuntimeError('historical tensor not regular')
 s=path.stat();return {'path':str(path),'bytes':s.st_size,'device':s.st_dev,'inode':s.st_ino,'mtime_ns':s.st_mtime_ns}
def flags(value):
 if any(value.get(k) is not v for k,v in FLAGS.items()):raise RuntimeError('flags changed')
spec=importlib.util.spec_from_file_location('phase',root/'code-v1/evaluate_bridge.py');phase=importlib.util.module_from_spec(spec);spec.loader.exec_module(phase)
cspec=importlib.util.spec_from_file_location('collector',root/'code-v1/collect_bridge.py');collector=importlib.util.module_from_spec(cspec);cspec.loader.exec_module(collector)
config=read(config_path);config_sha=hashlib.sha256(config_path.read_bytes()).hexdigest();inputs=phase.validate_config(config,config_path,config_sha)
dispatch=read(attempt/'dispatch.json');monitor=read(attempt/'monitor-launch.json');launch=read(attempt/'launch.json');exitrow=read(attempt/'exit.json');runrow=read(run/'RUN.json');admission=read(run/'admission.json');controls=read(run/'runtime-controls.json');result=read(run/'result.json');work=read(run/'WORK-COMPLETE.json')
for value in (controls,result):flags(value)
args=['/home/ubuntu/model-mesh-20260926/runtime/bin/python',str(root/'code-v1/launch_evaluation.py'),'--config',str(config_path),'--config-sha256',config_sha,'--monitor']
collector.validate_lifecycle(dispatch,monitor,launch,exitrow,runrow,work,config_sha256=config_sha,output=str(run),monitor_arguments=args,result_binding=bind(run/'result.json'))
collector.validate_admission(admission,config);collector.validate_runtime_controls(controls,config)
rows=[json.loads(line) for line in (run/'evaluation/dev-current_endpoint_00576-measurements.jsonl').read_text().splitlines()]
if len(rows)!=64:raise RuntimeError('bridge row count changed')
if [row.get('case_id') for row in rows]!=[case['id'] for case in inputs['dev_cases']]:raise RuntimeError('bridge row order changed')
for row,case,native in zip(rows,inputs['dev_cases'],inputs['native_records']):
 phase.validate_measurement_row(row,case,inputs['donor'][case['id']])
 collector.validate_token_proofs(native,row,case,launch_pid=launch['pid'],target_artifact=phase.TARGET_ARTIFACT,native_launch_pid=native['trace'][0]['process_id'])
checkpoint=read(run/'checkpoint-identities.json');inventory=read(run/'tensor-inventory.json');phase.validate_checkpoint_receipt(checkpoint,inputs['checkpoint_stats']);phase.validate_tensor_inventory(inventory,inputs)
resources=[json.loads(line) for line in (run/'resources.jsonl').read_text().splitlines()];phase.validate_resource_receipts(resources,config,launch['pid']);collector.validate_resource_evidence(resources,config,launch['pid'])
documents={'tensor_inventory':inventory,'checkpoint_identities':checkpoint,'seeded_before':read(run/'evaluation/seeded-untrained-before.json'),'seeded_after':read(run/'evaluation/seeded-untrained-after.json'),'model_before':read(run/'model-before.json'),'model_after':read(run/'model-after.json'),'cleanup':read(run/'cleanup.json'),'adapter_before':read(run/'evaluation/dev-current_endpoint_00576-adapter-before.json'),'adapter_after':read(run/'evaluation/dev-current_endpoint_00576-adapter-after.json')}
endpoint_metadata=read(pathlib.Path(config['current_endpoint_00576_metadata']['path']));seeded_metadata=read(pathlib.Path(config['seeded_untrained_metadata']['path']))
binding_paths={'tensor_inventory':run/'tensor-inventory.json','checkpoint_identities':run/'checkpoint-identities.json','seeded_before':run/'evaluation/seeded-untrained-before.json','seeded_after':run/'evaluation/seeded-untrained-after.json','resources':run/'resources.jsonl','model_before':run/'model-before.json','model_after':run/'model-after.json','cleanup':run/'cleanup.json','measurements':run/'evaluation/dev-current_endpoint_00576-measurements.jsonl','adapter_before':run/'evaluation/dev-current_endpoint_00576-adapter-before.json','adapter_after':run/'evaluation/dev-current_endpoint_00576-adapter-after.json'}
collector.validate_result_metadata(result,inputs,config=config,config_sha256=config_sha,bindings={key:bind(path) for key,path in binding_paths.items()},documents=documents,accepted_adapter_manifest=endpoint_metadata['adapter_manifest'],accepted_seeded_manifest=seeded_metadata['adapter_manifest'],manifest_matcher=phase.same_manifest_after_cpu_to_cuda)
metadata={};tensors=[]
for path in attempt.rglob('*'):
 if path.is_symlink():raise RuntimeError('symlink in output')
 if path.is_file():
  name=str(path.relative_to(attempt))
  if path.suffix=='.pt':tensors.append(path)
  else:metadata[name]=path
expected={'dispatch.json','monitor-launch.json','monitor.log','launch.json','run.log','exit.json','run-v1/RUN.json','run-v1/admission.json','run-v1/runtime-controls.json','run-v1/resources.jsonl','run-v1/model-before.json','run-v1/model-after.json','run-v1/cleanup.json','run-v1/checkpoint-identities.json','run-v1/tensor-inventory.json','run-v1/result.json','run-v1/WORK-COMPLETE.json','run-v1/evaluation/dev-current_endpoint_00576-measurements.jsonl','run-v1/evaluation/dev-current_endpoint_00576-adapter-before.json','run-v1/evaluation/dev-current_endpoint_00576-adapter-after.json','run-v1/evaluation/seeded-untrained-before.json','run-v1/evaluation/seeded-untrained-after.json'}
if tensors or set(metadata)!=expected:raise RuntimeError('bridge physical inventory changed')
source_stats=[statrow(pathlib.Path(r['file']['path'])) for r in inputs['dev_source_records']];native_stats=[statrow(pathlib.Path(r['file']['path'])) for r in inputs['native_records']];checkpoint_stats=[statrow(pathlib.Path(config[k]['path'])) for k in ('current_endpoint_00576_checkpoint','seeded_untrained_checkpoint')]
if source_stats!=[r['stat_identity'] for r in inputs['dev_source_records']] or native_stats!=inputs['native_stats'] or checkpoint_stats!=[inputs['checkpoint_stats'][k] for k in ('current_endpoint_00576_checkpoint','seeded_untrained_checkpoint')]:raise RuntimeError('historical stat identity changed')
pids={launch['pid'],launch['monitor_pid']}
if any(pathlib.Path('/proc',str(pid)).exists() for pid in pids):raise RuntimeError('task pid alive')
with pathlib.Path(config['lock']['path']).open() as lock:
 s=os.fstat(lock.fileno())
 if (s.st_dev,s.st_ino)!=(config['lock']['device'],config['lock']['inode']):raise RuntimeError('lock changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=15);owners=[line for line in raw.splitlines() if line.strip() and line.split(',')[0].strip()==config['cuda']['gpu_uuid']]
if owners:raise RuntimeError('GPU owner closure changed')
bindings={name:bind(path) for name,path in sorted(metadata.items()) if name.startswith('run-v1/')};closure={'schema':'qwen-granite-repeat-pass-bridge-evaluation-physical-closure/v1','verdict':'PASS_REPEAT_PASS_BRIDGE_EVALUATION_PHYSICAL_CLOSURE','config':bind(config_path),'result':bind(run/'result.json'),'prehash_metadata_validated':True,'source_files_statted':64,'source_stat_identities':source_stats,'source_files_metadata_only':64,'historical_source_files_rehashed':0,'historical_native_files_statted':64,'historical_native_stat_identities':native_stats,'historical_native_files_rehashed':0,'checkpoint_files_statted':2,'checkpoint_stat_identities':checkpoint_stats,'historical_checkpoint_files_rehashed':0,'new_tensor_files':0,'contains_tensors':False,'strict_zero_cleanup':True,'task_pids_absent':sorted(pids),'original_lock_released':True,'files':bindings,**FLAGS}
print(json.dumps({'files':{n:p.read_text() for n,p in metadata.items()},'transport_bindings':{n:bind(p) for n,p in metadata.items()},'closure':closure},sort_keys=True))
"""


def record_failure(error_path: Path, failure: BaseException) -> None:
    def bounded(name: str) -> str | None:
        value = getattr(failure, name, None)
        if value is None:
            return None
        if isinstance(value, bytes):
            value = value.decode("utf8", errors="replace")
        return str(value)[-65536:]

    with error_path.open("x") as stream:
        json.dump(
            {
                "schema": "qwen-granite-repeat-pass-bridge-evaluation-collector-error/v1",
                "error_type": type(failure).__name__,
                "returncode": getattr(failure, "returncode", None),
                "stdout_tail": bounded("stdout"),
                "stderr_tail": bounded("stderr"),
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
    destination = ROOT / "retrieved-evaluation-v1"
    receipt_path = ROOT / "evaluation-physical-closure-v1.json"
    error_path = ROOT / "evaluation-collector-error-v1.json"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("evaluation collection output already exists")
    try:
        import operate  # pyright: ignore[reportMissingImports]

        manifest = json.loads((ROOT / "upload-manifest-v1.json").read_bytes())
        files = manifest.get("files")
        if not isinstance(files, dict) or any(
            not isinstance(name, str)
            or not isinstance(value, Mapping)
            or set(value) != {"path", "bytes", "sha256"}
            or type(value["bytes"]) is not int
            or not isinstance(value["sha256"], str)
            or len(value["sha256"]) != 64
            for name, value in files.items()
        ):
            raise ValueError("upload manifest inventory changed")
        installed = {name: value["sha256"] for name, value in files.items()}
        response = operate.transport()._remote_python(
            "gh200",
            REMOTE_CHECK,
            [str(operate.REMOTE), json.dumps(installed)],
            timeout=600,
        )
        payload = json.loads(response.stdout)
        receipt = payload.get("closure")
        transported = payload.get("files")
        transport_bindings = payload.get("transport_bindings")
        if (
            not isinstance(receipt, dict)
            or receipt.get("schema")
            != "qwen-granite-repeat-pass-bridge-evaluation-physical-closure/v1"
            or receipt.get("verdict")
            != "PASS_REPEAT_PASS_BRIDGE_EVALUATION_PHYSICAL_CLOSURE"
            or receipt.get("contains_tensors") is not False
            or receipt.get("prehash_metadata_validated") is not True
            or receipt.get("source_files_statted") != 64
            or receipt.get("source_files_metadata_only") != 64
            or receipt.get("historical_source_files_rehashed") != 0
            or receipt.get("historical_native_files_statted") != 64
            or not isinstance(receipt.get("historical_native_stat_identities"), list)
            or len(receipt["historical_native_stat_identities"]) != 64
            or receipt.get("historical_native_files_rehashed") != 0
            or receipt.get("checkpoint_files_statted") != 2
            or receipt.get("historical_checkpoint_files_rehashed") != 0
            or receipt.get("new_tensor_files") != 0
            or receipt.get("strict_zero_cleanup") is not True
            or any(receipt.get(key) is not value for key, value in FLAGS.items())
            or not isinstance(transported, dict)
            or not isinstance(transport_bindings, dict)
            or set(transport_bindings) != set(transported)
            or len(transported) != 22
            or not isinstance(receipt.get("files"), Mapping)
            or len(receipt["files"]) != 16
            or any(not name.startswith("run-v1/") for name in receipt["files"])
            or any(Path(name).suffix == ".pt" for name in transported)
        ):
            raise ValueError("metadata transport inventory changed")
        destination.mkdir()
        for name, content in transported.items():
            if not isinstance(content, str):
                raise ValueError("metadata transport content changed")
            path = destination / name
            if not path.resolve().is_relative_to(destination.resolve()):
                raise ValueError("metadata path escaped")
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = content.encode("utf8")
            expected = transport_bindings[name]
            if (
                len(raw) != expected["bytes"]
                or hashlib.sha256(raw).hexdigest() != expected["sha256"]
            ):
                raise ValueError("metadata transport changed")
            with path.open("xb") as stream:
                stream.write(raw)
        receipt["collector_sha256"] = sha256(Path(__file__))
        with receipt_path.open("x") as stream:
            json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    except BaseException as failure:
        if not error_path.exists():
            record_failure(error_path, failure)
        raise RuntimeError(f"evaluation closure failed; see {error_path}") from None
    print(
        json.dumps(
            {"verdict": receipt["verdict"], "files": len(receipt["files"])},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
