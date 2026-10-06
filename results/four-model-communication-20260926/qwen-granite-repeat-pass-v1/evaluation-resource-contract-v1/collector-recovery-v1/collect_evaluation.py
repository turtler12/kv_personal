"""Collect evaluation metadata and physically close exactly 64 new native tensors.

The remote checker validates all metadata before it hashes any new tensor. Historical
source-cache and checkpoint tensors are stat-only and never transported.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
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
LABELS = ("accepted_endpoint_01536", "repeat_pass_endpoint_02496")
ARMS = {
    "native_cached",
    "mapped_correct_source",
    "physical_source_zero",
    "within_bucket_wrong_source",
    "seeded_untrained",
}

ORIGINAL_ERROR_SHA256 = "9b817ce9b351cfc4f94f13c82ad461aa38971ae1e1ecea59d65608f38ca25c4f"
ORIGINAL_COLLECTOR_SHA256 = "0671bb1b7bf20cd62e62cf6a93a28b3c1b34346287b9af08a6a0ff1971afb936"


def recovery_lineage() -> dict[str, Any]:
    path = ROOT / "evaluation-collector-error-v1.json"
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("original collector error is not regular")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read()
        after, current = os.fstat(fd), path.lstat()
        def identity(s: os.stat_result) -> tuple[int, int, int, int]:
            return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns
        if identity(before) != identity(after) or identity(after) != identity(current):
            raise ValueError("original collector error changed during read")
    finally:
        os.close(fd)
    if len(raw) != 756 or hashlib.sha256(raw).hexdigest() != ORIGINAL_ERROR_SHA256:
        raise ValueError("original collector error binding changed")
    error = json.loads(raw)
    if (set(error) != set(FLAGS) | {"schema", "collector_sha256", "error_type", "returncode", "stdout_tail", "stderr_tail"}
        or error["schema"] != "qwen-granite-repeat-pass-evaluation-collector-error/v1"
        or error["collector_sha256"] != ORIGINAL_COLLECTOR_SHA256
        or error["error_type"] != "CalledProcessError" or error["returncode"] != 1
        or error["stdout_tail"] != "" or not error["stderr_tail"].endswith("ValueError: native token proof changed\n")
        or any(error[k] is not False for k in FLAGS)):
        raise ValueError("original collector error semantics changed")
    collector = Path(__file__)
    return {"original_failure": {"path": str(path), "bytes": len(raw), "sha256": ORIGINAL_ERROR_SHA256},
            "original_collector_sha256": ORIGINAL_COLLECTOR_SHA256,
            "recovery_collector": {"path": str(collector), "bytes": collector.stat().st_size, "sha256": sha256(collector)},
            "repair": "scope-specific historical TRAIN native purpose; scientific controls unchanged"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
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


def validate_dev_contract(data: Mapping[str, Any]) -> tuple[list[Mapping[str, Any]], dict[str, str]]:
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

    expected = {
        "case_id", "article_sha256", "bucket", "parity", "arms", *FLAGS
    }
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
        if any(
            isinstance(arm.get(key), bool)
            or not isinstance(arm.get(key), (int, float))
            or not math.isfinite(arm[key])
            for key in ("kl", "nll_delta")
        ) or arm["kl"] < -1e-5:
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
    native: Mapping[str, Any], measurement: Mapping[str, Any], case: Mapping[str, Any],
    *, launch_pid: int, target_artifact: str, native_launch_pid: int | None = None,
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
        not isinstance(consumed, list) or not isinstance(targets, list)
        or len(consumed) != prefix_count + 64 or len(targets) != 64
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
        or event.get("process_id") != (
            launch_pid if native_launch_pid is None else native_launch_pid
        )
        or event.get("purpose") != (
            "frozen_native_full" if native_launch_pid is None else "frozen_train_native_full"
        )
        or event.get("cache_present") is not False
        or event.get("used_native_prefix") is not True
        or proof.get("execution_kind") != "native_full"
    ):
        raise ValueError("native token proof changed")
    for arm_name, arm in measurement["arms"].items():
        evidence = arm["evidence"]
        suffix = evidence.get("suffix_proof")
        suffix_trace = evidence.get("suffix_trace")
        consumed = suffix.get("consumed_input_ids") if isinstance(suffix, Mapping) else None
        targets = suffix.get("target_ids") if isinstance(suffix, Mapping) else None
        if (
            not isinstance(consumed, list) or not isinstance(targets, list)
            or len(consumed) != 64 or len(targets) != 64
            or consumed[1:] != targets[:-1]
            or canonical(consumed + [targets[-1]]) != target["continuation_ids"]["sha256"]
            or suffix.get("input_ids_sha256") != canonical([consumed])
            or suffix.get("target_ids_sha256") != canonical([targets])
            or canonical(targets) != target["target_ids"]["sha256"]
            or not isinstance(suffix_trace, list) or len(suffix_trace) != 1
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
    prefix_ids = prefix.get("consumed_input_ids") if isinstance(prefix, Mapping) else None
    if (
        native_evidence.get("frozen_native_reference") != native.get("file")
        or not isinstance(prefix_ids, list)
        or prefix.get("input_tokens") != prefix_count
        or prefix.get("resulting_cache_tokens") != prefix_count
        or canonical(prefix_ids) != target["prefix_ids"]["sha256"]
        or prefix.get("input_ids_sha256") != canonical([prefix_ids])
        or not isinstance(prefix_trace, list) or len(prefix_trace) != 1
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
        raise ValueError("physical .pt inventory differs from exactly 64 declared natives")


def expected_resource_stages() -> list[str]:
    stages = ["target-model-loaded"]
    stages.extend(f"native-reference-{index}" for index in range(1, 65))
    stages.append("native-references-frozen")
    for label in LABELS:
        stages.append(f"candidate-{label}-loaded")
        for scope in ("dev", "train"):
            stages.extend(
                f"case-{scope}-{label}-{index}" for index in range(1, 65)
            )
        stages.append(f"candidate-{label}-complete")
    stages.append("completed")
    return stages


def expected_metadata_inventory() -> set[str]:
    names = {
        "dispatch.json", "monitor-launch.json", "monitor.log", "launch.json",
        "run.log", "exit.json", "run-v1/RUN.json", "run-v1/admission.json",
        "run-v1/runtime-controls.json", "run-v1/resources.jsonl",
        "run-v1/model-before.json", "run-v1/model-after.json",
        "run-v1/cleanup.json", "run-v1/result.json",
        "run-v1/WORK-COMPLETE.json", "run-v1/checkpoint-identities.json",
        "run-v1/tensor-inventory.json", "run-v1/native/references.json",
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
            "schema", "seed", "deterministic_algorithms", "cuda_visible_devices",
            "cublas_workspace_config", "matmul_allow_tf32", "cudnn_allow_tf32",
            *FLAGS,
        }
        or controls.get("schema")
        != "qwen-granite-repeat-pass-evaluation-runtime-controls/v1"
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
        "schema", "gpu", "host_memory", "processes", "own_bytes",
        "free_disk_bytes", "unix",
    }:
        raise ValueError("admission fields changed")
    processes = admission.get("processes")
    gpu = admission.get("gpu")
    host = admission.get("host_memory")
    if (
        admission.get("schema") != "qwen-granite-repeat-pass-evaluation-admission/v1"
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
        "stage", "gpu", "host_memory", "processes", "own_bytes",
        "free_disk_bytes", "unix", "allocated_bytes", "reserved_bytes",
        "peak_allocated_bytes", "peak_reserved_bytes",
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
            or any(type(row_gpu.get(key)) is not int for key in ("free_bytes", "total_bytes"))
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
                    "allocated_bytes", "reserved_bytes",
                    "peak_allocated_bytes", "peak_reserved_bytes",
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
        != "qwen-granite-repeat-pass-evaluation-tensor-inventory/v1"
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
REMOTE_CHECK = r'''
import fcntl,hashlib,importlib.util,json,math,os,pathlib,signal,subprocess,sys,time
root=pathlib.Path(sys.argv[1]);installed=json.loads(sys.argv[2]);code=root/'code-v1';attempt=root/'attempt-v1';run=attempt/'run-v1';config_path=code/'protocol-gh200-v1.json'
FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False};LABELS=('accepted_endpoint_01536','repeat_pass_endpoint_02496');SCOPES=('dev','train')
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
def sha(path):return hashlib.sha256(raw(path)).hexdigest()
def bind(path):
 data=raw(path);return {'path':str(path),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
def statid(path):
 value=path.lstat()
 if path.is_symlink() or not path.is_file():raise RuntimeError('nonregular path: '+str(path))
 return {'path':str(path),'bytes':value.st_size,'device':value.st_dev,'inode':value.st_ino,'mtime_ns':value.st_mtime_ns}
def read(path):
 value=json.loads(raw(path))
 if not isinstance(value,dict):raise RuntimeError('metadata object changed')
 return value
def lines(path):return [json.loads(x) for x in raw(path).splitlines() if x.strip()]
def flags(value,label):
 if any(value.get(k) is not v for k,v in FLAGS.items()):raise RuntimeError(label+' flags changed')
def same(value,path):return isinstance(value,dict) and value.get('bytes')==path.stat().st_size and value.get('sha256')==sha(path)
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
config=read(config_path);config_sha=sha(config_path);producer=module('repeat_eval_producer',code/'evaluate_phase.py');recovery=root/'collector-recovery-v1/collect_evaluation.py'
if sha(recovery)!=sys.argv[3]:raise RuntimeError('reviewed recovery collector changed')
collector=module('repeat_eval_collector',recovery);inputs=producer.validate_config(config,config_path,config_sha)
if installed.get('evaluate_phase.py')!=sha(code/'evaluate_phase.py') or installed.get('collect_evaluation.py')!=sha(code/'collect_evaluation.py'):raise RuntimeError('installed evaluation code changed')
for name,digest in installed.items():
 path=code/name
 if not path.is_file() or path.is_symlink() or sha(path)!=digest:raise RuntimeError('installed file changed: '+name)
exitv=read(attempt/'exit.json');launch=read(attempt/'launch.json');work=read(run/'WORK-COMPLETE.json');result=read(run/'result.json');dispatch=read(attempt/'dispatch.json')
monitor=read(attempt/'monitor-launch.json');runrow=read(run/'RUN.json')
for label,value in [('exit',exitv),('launch',launch),('dispatch',dispatch),('monitor',monitor),('result',result)]:flags(value,label)
if set(dispatch)!={'schema','monitor_pid','unix','config_sha256','output',*FLAGS} or set(monitor)!={*dispatch,'arguments'} or set(launch)!={'pid','monitor_pid','started_unix','timeout_seconds','config_sha256','cublas_workspace_config',*FLAGS} or set(exitv)!={*launch,'finished_unix','returncode','timed_out','signals_received','signals_sent','child_reaped'} or set(runrow)!={'schema','pid','started_unix','config_sha256','worker_id'} or set(work)!={'schema','pid','completed_unix','config_sha256','result','flags'}:raise RuntimeError('lifecycle fields changed')
result_keys={'schema','config_sha256','native_references','native_references_frozen','tensor_inventory','checkpoint_identities','seeded_untrained_before','seeded_untrained_after','seeded_untrained_frozen','rows_by_scope','frozen_cases','resources','model_before','model_after','cleanup','strict_zero','evaluation_rows','training_performed','dev_evaluation_performed','train_evaluation_performed',*FLAGS}
if set(result)!=result_keys:raise RuntimeError('result fields changed')
if dispatch.get('schema')!='qwen-granite-repeat-pass-evaluation-dispatch/v1' or monitor.get('schema')!='qwen-granite-repeat-pass-evaluation-monitor-launch/v1' or runrow.get('schema')!='qwen-granite-repeat-pass-evaluation-run/v1' or runrow.get('worker_id')!='gh200' or work.get('schema')!='qwen-granite-repeat-pass-evaluation-work-complete/v1' or work.get('flags')!=FLAGS or dispatch.get('output')!=str(run) or monitor.get('output')!=str(run) or not dispatch.get('config_sha256')==monitor.get('config_sha256')==launch.get('config_sha256')==exitv.get('config_sha256')==runrow.get('config_sha256')==work.get('config_sha256')==result.get('config_sha256')==config_sha or not dispatch.get('monitor_pid')==monitor.get('monitor_pid')==launch.get('monitor_pid') or not launch.get('pid')==exitv.get('pid')==runrow.get('pid')==work.get('pid') or launch.get('timeout_seconds')!=2400 or launch.get('cublas_workspace_config')!=':4096:8' or any(exitv.get(k)!=launch.get(k) for k in launch) or exitv.get('returncode')!=0 or exitv.get('timed_out') is not False or exitv.get('child_reaped') is not True or exitv.get('signals_received')!=[] or exitv.get('signals_sent')!=[]:raise RuntimeError('launch lifecycle changed')
times=[dispatch['unix'],monitor['unix'],launch['started_unix'],runrow['started_unix'],work['completed_unix'],exitv['finished_unix']]
if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0 for v in times) or dispatch['unix']!=monitor['unix'] or launch['started_unix']>runrow['started_unix'] or runrow['started_unix']>work['completed_unix'] or work['completed_unix']>exitv['finished_unix']:raise RuntimeError('lifecycle chronology changed')
if result.get('schema')!='qwen-granite-repeat-pass-evaluation-result/v1' or result.get('config_sha256')!=config_sha or result.get('evaluation_rows')!=256 or result.get('strict_zero') is not True or result.get('training_performed') is not False or result.get('dev_evaluation_performed') is not True or result.get('train_evaluation_performed') is not True or result.get('seeded_untrained_frozen') is not True:raise RuntimeError('result contract changed')
if not same(work.get('result'),run/'result.json') or work.get('config_sha256')!=config_sha:raise RuntimeError('work receipt changed')
if not same(result.get('cleanup'),run/'cleanup.json') or not same(result.get('model_before'),run/'model-before.json') or not same(result.get('model_after'),run/'model-after.json') or not same(result.get('resources'),run/'resources.jsonl') or not same(result.get('checkpoint_identities'),run/'checkpoint-identities.json') or not same(result.get('tensor_inventory'),run/'tensor-inventory.json') or not same(result.get('native_references_frozen'),run/'native/NATIVE-REFERENCES-FROZEN.json') or not same(result.get('seeded_untrained_before'),run/'evaluation/seeded-untrained-before.json') or not same(result.get('seeded_untrained_after'),run/'evaluation/seeded-untrained-after.json'):raise RuntimeError('result metadata binding changed')
if read(run/'cleanup.json')!={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}:raise RuntimeError('strict-zero cleanup changed')
if raw(run/'model-before.json')!=raw(run/'model-after.json'):raise RuntimeError('Granite model changed')
checkpoint_identity=read(run/'checkpoint-identities.json')
if checkpoint_identity.get('unchanged') is not True or checkpoint_identity.get('before')!=checkpoint_identity.get('after') or checkpoint_identity.get('before')!=inputs['checkpoint_stats']:raise RuntimeError('checkpoint identities changed')
source_stats=[]
for scope in SCOPES:
 scope_inputs=inputs['scopes'][scope]
 for case in scope_inputs['cases']:
  record=scope_inputs['source_by_id'][case['id']];observed=statid(pathlib.Path(record['file']['path']))
  if observed!=record.get('stat_identity'):raise RuntimeError('source stat identity changed')
  source_stats.append(observed)
if len(source_stats)!=128 or len({(row['device'],row['inode']) for row in source_stats})!=128:raise RuntimeError('source inventory changed')
train_native_stats=[]
for record,accepted in zip(inputs['train_native_manifest']['records'],inputs['train_native_stats'],strict=True):
 observed=statid(pathlib.Path(record['file']['path']))
 if observed!=accepted:raise RuntimeError('historical native stat identity changed')
 train_native_stats.append(observed)
if len({(row['device'],row['inode']) for row in train_native_stats})!=64:raise RuntimeError('historical native inventory changed')
refs_path=pathlib.Path(result['native_references']['dev']['path']);refs=read(refs_path);dev_records=refs.get('records')
if not same(result['native_references']['dev'],refs_path) or result['native_references']['train']!=config['train_native_references']:raise RuntimeError('native manifest binding changed')
if refs.get('schema')!='qwen-granite-repeat-pass-native-reference-manifest/v1' or not isinstance(dev_records,list) or len(dev_records)!=64:raise RuntimeError('DEV native manifest changed')
dev_by_id={row['case_id']:row for row in dev_records};declared=[pathlib.Path(row['file']['path']) for row in dev_records];collector.validate_native_inventory(attempt,declared);dev_stats=[statid(path) for path in declared]
rows_by_scope=result.get('rows_by_scope')
if not isinstance(rows_by_scope,dict) or set(rows_by_scope)!=set(SCOPES):raise RuntimeError('scope result changed')
for scope in SCOPES:
 cases=inputs['scopes'][scope]['cases'];native_by_id=dev_by_id if scope=='dev' else {row['case_id']:row for row in inputs['train_native_manifest']['records']}
 if result.get('frozen_cases',{}).get(scope)!=cases:raise RuntimeError('frozen cases changed')
 if set(rows_by_scope[scope])!=set(LABELS):raise RuntimeError('candidate order inventory changed')
 for label in LABELS:
  meta=rows_by_scope[scope][label];flags(meta,scope+' '+label)
  if meta.get('scope')!=scope or meta.get('label')!=label or meta.get('rows')!=64 or meta.get('case_ids')!=[case['id'] for case in cases] or meta.get('adapter_frozen') is not True:raise RuntimeError('candidate metadata changed')
  before=pathlib.Path(meta['adapter_before']['path']);after=pathlib.Path(meta['adapter_after']['path']);measure_path=pathlib.Path(meta['measurements']['path'])
  if not same(meta['adapter_before'],before) or not same(meta['adapter_after'],after) or not same(meta['measurements'],measure_path):raise RuntimeError('candidate metadata binding changed')
  if raw(before)!=raw(after):raise RuntimeError('adapter changed')
  measured=lines(measure_path)
  if len(measured)!=64:raise RuntimeError('measurement count changed')
  for case,row in zip(cases,measured,strict=True):
   selection=inputs['scopes'][scope]['selection'];selection=None if selection is None else selection[case['id']]
   collector.validate_measurement_row(row,case,inputs['scopes'][scope]['donor'][case['id']],scope=scope,selection=selection,native_reference=native_by_id[case['id']]['file'])
   collector.validate_token_proofs(native_by_id[case['id']],row,case,launch_pid=launch['pid'],target_artifact=producer.TARGET_ARTIFACT,native_launch_pid=None if scope=='dev' else native_by_id[case['id']]['trace'][0]['process_id'])
admission=read(run/'admission.json');controls=read(run/'runtime-controls.json');resources=lines(run/'resources.jsonl');freeze=read(run/'native/NATIVE-REFERENCES-FROZEN.json');inventory=read(run/'tensor-inventory.json');seeded_before=read(run/'evaluation/seeded-untrained-before.json');seeded_after=read(run/'evaluation/seeded-untrained-after.json');cuda=config['cuda']
collector.validate_runtime_evidence(admission=admission,controls=controls,resources=resources,launch_pid=launch['pid'],config=config,result=result,native_manifest=refs,native_freeze=freeze,tensor_inventory=inventory,seeded_before=seeded_before,seeded_after=seeded_after)
if not same(freeze.get('manifest'),run/'native/references.json'):raise RuntimeError('native freeze manifest binding changed')
metadata={}
for path in sorted(attempt.rglob('*')):
 if path.is_symlink():raise RuntimeError('symlink in attempt')
 if path.is_file() and path.suffix!='.pt':metadata[str(path.relative_to(attempt))]=raw(path).decode('utf8')
metadata_bindings={name:bind(attempt/name) for name in metadata}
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
native_bindings=[]
for path,before,record in zip(declared,dev_stats,dev_records,strict=True):
 observed=bind(path);after=statid(path);collector.validate_native_stat_closure(before,after,record['file'],observed);native_bindings.append(observed)
with pathlib.Path(config['lock']['path']).open('a+b') as lock:
 identity=os.fstat(lock.fileno())
 if (identity.st_dev,identity.st_ino)!=(config['lock']['device'],config['lock']['inode']):raise RuntimeError('lock changed after hash')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
source_after=[]
for scope in SCOPES:
 for case in inputs['scopes'][scope]['cases']:source_after.append(statid(pathlib.Path(inputs['scopes'][scope]['source_by_id'][case['id']]['file']['path'])))
if source_after!=source_stats:raise RuntimeError('source identity changed during closure')
train_native_after=[statid(pathlib.Path(row['file']['path'])) for row in inputs['train_native_manifest']['records']]
if train_native_after!=train_native_stats:raise RuntimeError('historical native identity changed during closure')
checkpoint_after=[statid(pathlib.Path(config[key]['path'])) for key in ('accepted_endpoint_01536_checkpoint','repeat_pass_endpoint_02496_checkpoint','seeded_untrained_checkpoint')]
if checkpoint_after!=list(inputs['checkpoint_stats'].values()):raise RuntimeError('checkpoint identity changed during closure')
raw_gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=15);owners={int(parts[1].strip()) for line in raw_gpu.splitlines() if line.strip() for parts in [line.split(',')] if parts[0].strip()==cuda['gpu_uuid']}
if owners!=set(cuda['external_owner_baseline']):raise RuntimeError('GPU owner closure changed after hash')
for pid in pids:
 try:os.kill(pid,0)
 except ProcessLookupError:pass
 else:raise RuntimeError('task pid returned during closure')
receipt={'schema':'qwen-granite-repeat-pass-evaluation-physical-closure/v1','verdict':'PASS_REPEAT_PASS_EVALUATION_PHYSICAL_CLOSURE','unix':time.time(),'config':bind(config_path),'result':bind(run/'result.json'),'work':bind(run/'WORK-COMPLETE.json'),'exit':bind(attempt/'exit.json'),'installed':installed,'prehash_metadata_validated':True,'source_files_statted':128,'source_stat_identities':source_stats,'historical_source_files_rehashed':0,'historical_native_files_statted':64,'historical_native_stat_identities':train_native_stats,'historical_native_files_rehashed':0,'checkpoint_files_statted':3,'checkpoint_stat_identities':list(inputs['checkpoint_stats'].values()),'historical_checkpoint_files_rehashed':0,'new_native_reference_files_rehashed':64,'new_native_reference_bytes_rehashed':sum(row['bytes'] for row in native_bindings),'native_reference_bindings':native_bindings,'native_reference_stat_identities':dev_stats,'task_pids_absent':sorted(pids),'original_lock_released':True,'external_owner_baseline_preserved':True,'strict_zero_cleanup':True,'contains_tensors':False,'files':metadata_bindings,**FLAGS}
signal.alarm(0);print(json.dumps({'files':metadata,'closure':receipt},sort_keys=True))
'''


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
                "schema": "qwen-granite-repeat-pass-evaluation-collector-error/v1",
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
    error_path = HERE / "evaluation-collector-error-v1.json"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("evaluation collection output already exists")
    try:
        lineage = recovery_lineage()
        sys.path.insert(0, str(ROOT))
        import operate_evaluation  # pyright: ignore[reportMissingImports]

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
        response = operate_evaluation.transport()._remote_python(
            "gh200",
            REMOTE_CHECK,
            [str(operate_evaluation.REMOTE), json.dumps(installed), sha256(Path(__file__))],
            timeout=600,
        )
        payload = json.loads(response.stdout)
        receipt = payload.get("closure")
        transported = payload.get("files")
        if (
            not isinstance(receipt, dict)
            or receipt.get("schema")
            != "qwen-granite-repeat-pass-evaluation-physical-closure/v1"
            or receipt.get("verdict")
            != "PASS_REPEAT_PASS_EVALUATION_PHYSICAL_CLOSURE"
            or receipt.get("contains_tensors") is not False
            or receipt.get("prehash_metadata_validated") is not True
            or receipt.get("source_files_statted") != 128
            or receipt.get("historical_source_files_rehashed") != 0
            or receipt.get("historical_native_files_statted") != 64
            or receipt.get("historical_native_files_rehashed") != 0
            or receipt.get("checkpoint_files_statted") != 3
            or receipt.get("historical_checkpoint_files_rehashed") != 0
            or receipt.get("new_native_reference_files_rehashed") != 64
            or receipt.get("strict_zero_cleanup") is not True
            or any(receipt.get(key) is not value for key, value in FLAGS.items())
            or not isinstance(transported, dict)
            or set(transported) != set(receipt.get("files", {}))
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
            expected = receipt["files"][name]
            if (
                len(raw) != expected["bytes"]
                or hashlib.sha256(raw).hexdigest() != expected["sha256"]
            ):
                raise ValueError("metadata transport changed")
            with path.open("xb") as stream:
                stream.write(raw)
        receipt["collector_sha256"] = sha256(Path(__file__))
        receipt["recovery_lineage"] = lineage
        with receipt_path.open("x") as stream:
            json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    except BaseException as failure:
        if not error_path.exists():
            record_failure(error_path, failure)
        raise RuntimeError(f"evaluation closure failed; see {error_path}") from None
    print(json.dumps({"verdict": receipt["verdict"], "files": len(receipt["files"])}, sort_keys=True))


if __name__ == "__main__":
    main()
