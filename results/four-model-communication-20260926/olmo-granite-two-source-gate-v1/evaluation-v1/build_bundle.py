"""Build the metadata-only two-source-gate evaluation payload.

The builder snapshots every transported byte through one descriptor and deliberately
keeps historical results and tensors at their accepted remote locations.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat
import tarfile
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
CAMPAIGN = STUDY.parent
REFERENCE = CAMPAIGN / "olmo-granite-selected-layer-comparison-v1"
REMOTE_ROOT = PurePosixPath(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-two-source-gate-v1/evaluation-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
REFERENCE_REMOTE = PurePosixPath(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-selected-layer-comparison-v1"
)
STUDY_REMOTE = PurePosixPath(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-two-source-gate-v1"
)
REFERENCE_EVAL = REFERENCE / "evaluation-v1"
REFERENCE_PROTOCOL = REFERENCE_EVAL / "protocol-h100-v1.json"
TRAINING = STUDY / "paired-training-v1"
RECOVERY = TRAINING / "endpoint-recovery-v1"
CAPTURE = STUDY / "capture-recovered-endpoints-v1"
ORIGINAL_TRAINING_CONFIG_SHA256 = (
    "49fe33b8314f3b9f5eea1878af8ed9587f415f7ac3c39363e7d591c2ec25a2eb"
)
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
TRANSPORTED = {
    "evaluate_phase.py": ROOT / "evaluate_phase.py",
    "launch_evaluation.py": ROOT / "launch_evaluation.py",
    "collect_evaluation.py": ROOT / "collect_evaluation.py",
    "compare_two_source_gate.py": ROOT / "compare_two_source_gate.py",
    "PLAN.md": STUDY / "PLAN.md",
    "prospective-inputs-v1.json": STUDY / "prospective-inputs-v1.json",
    "prospective-plan-review-v1.json": STUDY / "prospective-plan-review-v1.json",
    "fresh-dev-cases-v1.json": STUDY / "data-v1/fresh-dev-cases-v1.json",
    "fresh-dev-independent-acceptance-v1.json": STUDY
    / "data-v1/fresh-dev-independent-acceptance-v1.json",
    "training-independent-acceptance-v1.json": RECOVERY
    / "recovery-independent-acceptance-v1.json",
    "training-result-v1.json": RECOVERY / "recovery-result-v1.json",
    "training-physical-closure-v1.json": RECOVERY / "recovery-physical-closure-v1.json",
    "capture-independent-acceptance-v1.json": CAPTURE
    / "capture-independent-acceptance-v1.json",
    "capture-physical-closure-v1.json": CAPTURE / "capture-physical-closure-v1.json",
    "evaluation-code-review-v1.json": ROOT / "evaluation-code-review-v1.json",
}


def binding(raw: bytes, destination: PurePosixPath | Path) -> dict[str, Any]:
    return {
        "path": str(destination),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def read_bound(path: Path) -> tuple[bytes, dict[str, Any]]:
    if path.suffix not in {".py", ".json", ".md"}:
        raise ValueError("regular metadata/code file required")
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise ValueError(f"regular metadata/code file required: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular metadata/code file required")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise ValueError("evidence changed during read")
    finally:
        os.close(descriptor)
    return raw, binding(raw, path.resolve())


def same(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and all(left.get(key) == right.get(key) for key in ("bytes", "sha256"))
    )


def flags(value: Mapping[str, Any]) -> None:
    if any(value.get(key) is not False for key in FLAGS):
        raise ValueError("nonqualifying flags changed")


def write(path: Path, raw: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(raw)


def inputs() -> dict[str, Any]:
    snapshots: dict[Path, tuple[bytes, dict[str, Any]]] = {}

    def snapshot(path: Path) -> tuple[bytes, dict[str, Any]]:
        if path not in snapshots:
            snapshots[path] = read_bound(path)
        return snapshots[path]

    def read(path: Path) -> dict[str, Any]:
        value = json.loads(snapshot(path)[0])
        if not isinstance(value, dict):
            raise ValueError("metadata object required")
        return value

    def accepted(
        prefix: str,
        acceptance: Path,
        result: Path,
        physical: Path,
        schema: str,
        verdict: str,
    ) -> None:
        approval, outcome, closure = read(acceptance), read(result), read(physical)
        for value in (approval, outcome, closure):
            flags(value)
        if (
            approval.get("schema") != schema + "-independent-acceptance/v1"
            or approval.get("verdict") != verdict
            or approval.get("approved") is not True
            or approval.get("config_sha256") != outcome.get("config_sha256")
            or not same(approval.get("result"), snapshot(result)[1])
            or not same(approval.get("physical_closure"), snapshot(physical)[1])
            or closure.get("schema") != schema + "-physical-closure/v1"
            or closure.get("config", {}).get("sha256") != outcome.get("config_sha256")
            or not same(closure.get("result"), snapshot(result)[1])
            or closure.get("strict_zero_cleanup") is not True
            or closure.get("contains_tensors") is not False
        ):
            raise ValueError(prefix + " is not independently accepted")

    training = TRAINING
    recovery = RECOVERY
    capture = CAPTURE
    initialization = REFERENCE / "initialization-trace-retry-v1"
    recovery_acceptance_path = recovery / "recovery-independent-acceptance-v1.json"
    recovery_result_path = recovery / "recovery-result-v1.json"
    recovery_physical_path = recovery / "recovery-physical-closure-v1.json"
    recovery_acceptance = read(recovery_acceptance_path)
    recovery_result = read(recovery_result_path)
    recovery_physical = read(recovery_physical_path)
    original_training_config = training / "protocol-h100-v1.json"
    for value in (recovery_acceptance, recovery_result, recovery_physical):
        flags(value)
    if (
        snapshot(original_training_config)[1]["sha256"]
        != ORIGINAL_TRAINING_CONFIG_SHA256
        or set(recovery_acceptance)
        != {
            "schema",
            "verdict",
            "approved",
            "config_sha256",
            "result",
            "physical_closure",
            "recovery_scope",
            "original_phase_accepted",
            "post_treatment_model_manifest_available",
            *FLAGS,
        }
        or recovery_acceptance.get("schema")
        != "olmo-granite-two-source-gate-saved-endpoint-recovery-acceptance/v1"
        or recovery_acceptance.get("verdict")
        != "ACCEPT_SAVED_PAIRED_ENDPOINTS_FOR_PREDECLARED_EVALUATION"
        or recovery_acceptance.get("approved") is not True
        or recovery_acceptance.get("config_sha256") != ORIGINAL_TRAINING_CONFIG_SHA256
        or recovery_acceptance.get("recovery_scope")
        != "endpoints_for_predeclared_evaluation"
        or recovery_acceptance.get("original_phase_accepted") is not False
        or recovery_acceptance.get("post_treatment_model_manifest_available")
        is not False
        or not same(
            recovery_acceptance.get("result"), snapshot(recovery_result_path)[1]
        )
        or not same(
            recovery_acceptance.get("physical_closure"),
            snapshot(recovery_physical_path)[1],
        )
        or set(recovery_result)
        != {
            "schema",
            "config_sha256",
            "original_phase_returncode",
            "original_phase_accepted",
            "endpoint_integrity_verified",
            "training_updates_verified",
            "post_treatment_model_manifest_available",
            "recovery_scope",
            "arm_order",
            "updates_per_arm",
            "total_updates",
            "endpoints",
            "original_failure",
            "metadata_validation",
            "inspection",
            "source_files_statted",
            "historical_tensor_hashes",
            "new_endpoint_collector_hashes",
            "strict_zero_cleanups",
            *FLAGS,
        }
        or recovery_result.get("schema")
        != "olmo-granite-two-source-gate-saved-endpoint-recovery-result/v1"
        or recovery_result.get("config_sha256") != ORIGINAL_TRAINING_CONFIG_SHA256
        or recovery_result.get("original_phase_returncode") != 1
        or recovery_result.get("original_phase_accepted") is not False
        or recovery_result.get("endpoint_integrity_verified") is not True
        or recovery_result.get("training_updates_verified") is not True
        or recovery_result.get("post_treatment_model_manifest_available") is not False
        or recovery_result.get("recovery_scope")
        != "endpoints_for_predeclared_evaluation"
        or recovery_result.get("arm_order")
        != ["contemporaneous_primary_pure_kl", "two_source_scalar_gate_pure_kl"]
        or recovery_result.get("updates_per_arm") != 2048
        or recovery_result.get("total_updates") != 4096
        or recovery_result.get("source_files_statted") != 2048
        or recovery_result.get("historical_tensor_hashes") != 0
        or recovery_result.get("new_endpoint_collector_hashes") != 2
        or recovery_result.get("strict_zero_cleanups") != 2
        or set(recovery_physical)
        != {
            "schema",
            "result",
            "inspection",
            "request",
            "source_stats_sha256",
            "historical_checkpoint_stats",
            "endpoints",
            "endpoint_stats",
            "source_files_statted",
            "historical_tensor_hashes",
            "new_endpoint_collector_hashes",
            "strict_zero_cleanups",
            "task_pids_absent",
            "original_lock_released",
            "protected_pid_present",
            "inspection_process_reaped",
            *FLAGS,
        }
        or recovery_physical.get("schema")
        != "olmo-granite-two-source-gate-saved-endpoint-recovery-physical/v1"
        or not same(recovery_physical.get("result"), snapshot(recovery_result_path)[1])
        or recovery_physical.get("source_files_statted") != 2048
        or recovery_physical.get("historical_tensor_hashes") != 0
        or recovery_physical.get("new_endpoint_collector_hashes") != 2
        or recovery_physical.get("strict_zero_cleanups") != 2
        or recovery_physical.get("task_pids_absent") != [529411, 529412]
        or recovery_physical.get("original_lock_released") is not True
        or recovery_physical.get("protected_pid_present") != 68068
        or recovery_physical.get("inspection_process_reaped") is not True
    ):
        raise ValueError("saved endpoint recovery is not independently accepted")
    accepted(
        "capture",
        capture / "capture-independent-acceptance-v1.json",
        capture / "retrieved-capture-recovered-endpoints-v1/run-v1/result.json",
        capture / "capture-physical-closure-v1.json",
        "olmo-granite-two-source-gate-source-capture",
        "ACCEPT_VALID_TWO_SOURCE_GATE_SOURCE_CAPTURE",
    )
    approval = read(STUDY / "prospective-plan-review-v1.json")
    flags(approval)
    if (
        approval.get("verdict") != "APPROVE_FIXED_TWO_SOURCE_GATE_PLAN"
        or approval.get("approved") is not True
        or not same(approval.get("plan"), snapshot(STUDY / "PLAN.md")[1])
        or not same(
            approval.get("prospective_inputs"),
            snapshot(STUDY / "prospective-inputs-v1.json")[1],
        )
    ):
        raise ValueError("prospective plan approval changed")
    read(STUDY / "data-v1/fresh-dev-cases-v1.json")
    dev_acceptance = read(STUDY / "data-v1/fresh-dev-independent-acceptance-v1.json")
    flags(dev_acceptance)
    if (
        dev_acceptance.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
        or dev_acceptance.get("approved") is not True
        or dev_acceptance.get("cases") != 64
        or dev_acceptance.get("final_dev_frozen") is not True
        or not same(
            dev_acceptance.get("candidate"),
            snapshot(STUDY / "data-v1/fresh-dev-cases-v1.json")[1],
        )
    ):
        raise ValueError("fresh DEV acceptance changed")
    review = read(ROOT / "evaluation-code-review-v1.json")
    flags(review)
    reviewed = {
        "evaluate_phase.py",
        "launch_evaluation.py",
        "collect_evaluation.py",
        "compare_two_source_gate.py",
        "build_bundle.py",
        "operate.py",
    }
    if (
        review.get("schema") != "olmo-granite-two-source-gate-evaluation-code-review/v1"
        or review.get("verdict") != "APPROVE_TWO_SOURCE_GATE_EVALUATION_CODE"
        or review.get("approved") is not True
        or not reviewed <= set(review.get("files", {}))
    ):
        raise ValueError("exact evaluation code review is absent")
    for name in reviewed:
        if not same(review["files"][name], snapshot(ROOT / name)[1]):
            raise ValueError("code changed after review: " + name)
    metadata_paths = (
        REFERENCE_PROTOCOL,
        training / "protocol-h100-v1.json",
        training
        / "failure-metadata-v1/run-v1/training/contemporaneous_primary_pure_kl/adapter-endpoint-contemporaneous_primary_pure_kl-02048.json",
        training
        / "failure-metadata-v1/run-v1/training/two_source_scalar_gate_pure_kl/adapter-endpoint-two_source_scalar_gate_pure_kl-02048.json",
        training / "failure-metadata-v1/run-v1/model-before.json",
        capture
        / "retrieved-capture-recovered-endpoints-v1/run-v1/source/combined-manifest.json",
        initialization
        / "retrieved-initialization-v1/run-v1/initialization/adapter-seeded-untrained.json",
        initialization
        / "retrieved-initialization-v1/run-v1/initialization/seeded-control-proof.json",
    )
    for path in metadata_paths:
        read(path)
    return {
        "payloads": {name: snapshot(path)[0] for name, path in TRANSPORTED.items()},
        "values": {path: read(path) for path in snapshots if path.suffix == ".json"},
        "raws": {path: value[0] for path, value in snapshots.items()},
    }


def protocol(resolved: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, bytes]]:
    files = dict(resolved["payloads"])
    if set(files) != set(TRANSPORTED) or any(
        not isinstance(raw, bytes) for raw in files.values()
    ):
        raise ValueError("exact frozen payload inventory required")
    values: Mapping[Path, dict[str, Any]] = resolved["values"]
    raws: Mapping[Path, bytes] = resolved["raws"]

    def staged(name: str) -> dict[str, Any]:
        return binding(files[name], REMOTE / name)

    def external(path: Path, remote: PurePosixPath | str) -> dict[str, Any]:
        return binding(raws[path], PurePosixPath(str(remote)))

    def run_binding(
        local_root: Path, remote_root: PurePosixPath, relative: str
    ) -> dict[str, Any]:
        return external(
            local_root / relative, remote_root / "attempt-v1/run-v1" / relative
        )

    reference_config = values[REFERENCE_PROTOCOL]
    paired_config = values[TRAINING / "protocol-h100-v1.json"]
    helpers = dict(reference_config["helpers"])
    helpers["exact_zero_gate"] = paired_config["helpers"]["exact_zero_gate"]
    if set(helpers) != {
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
        "exact_zero_gate",
    }:
        raise ValueError("evaluation helper inventory changed")

    recovery_result = values[RECOVERY / "recovery-result-v1.json"]
    recovery_physical = values[RECOVERY / "recovery-physical-closure-v1.json"]
    recovered = recovery_result["endpoints"]
    endpoint_stats = recovery_physical["endpoint_stats"]
    arms = ("contemporaneous_primary_pure_kl", "two_source_scalar_gate_pure_kl")
    metadata_paths = {
        arms[0]: TRAINING
        / "failure-metadata-v1/run-v1/training/contemporaneous_primary_pure_kl/adapter-endpoint-contemporaneous_primary_pure_kl-02048.json",
        arms[1]: TRAINING
        / "failure-metadata-v1/run-v1/training/two_source_scalar_gate_pure_kl/adapter-endpoint-two_source_scalar_gate_pure_kl-02048.json",
    }
    metadata_bindings: dict[str, dict[str, Any]] = {}
    checkpoint_records: list[dict[str, Any]] = []
    for arm in arms:
        endpoint = recovered.get(arm)
        if (
            not isinstance(endpoint, Mapping)
            or set(endpoint) != {"checkpoint", "metadata", "stat_identity"}
            or endpoint.get("stat_identity") != endpoint_stats.get(arm)
        ):
            raise ValueError("recovered endpoint crosslink changed")
        local_metadata = metadata_paths[arm]
        metadata_bindings[arm] = external(local_metadata, endpoint["metadata"]["path"])
        if metadata_bindings[arm] != endpoint["metadata"]:
            raise ValueError("recovered endpoint metadata bytes changed")
        checkpoint = endpoint["checkpoint"]
        stat_row = endpoint_stats[arm]
        if (
            not isinstance(checkpoint, Mapping)
            or not isinstance(stat_row, Mapping)
            or stat_row.get("path") != checkpoint.get("path")
            or stat_row.get("bytes") != checkpoint.get("bytes")
        ):
            raise ValueError("recovered endpoint stat identity changed")
        checkpoint_records.append(dict(stat_row))

    init_root = (
        REFERENCE / "initialization-trace-retry-v1/retrieved-initialization-v1/run-v1"
    )
    init_remote = REFERENCE_REMOTE / "initialization-trace-retry-v1"
    seeded_path = init_root / "initialization/adapter-seeded-untrained.json"
    seeded_value = values[seeded_path]
    seeded_checkpoint = seeded_value["checkpoint"]
    historical = recovery_physical.get("historical_checkpoint_stats")
    seeded_stat = (
        historical.get(seeded_checkpoint["path"])
        if isinstance(historical, Mapping)
        else None
    )
    if (
        not isinstance(seeded_stat, Mapping)
        or seeded_stat.get("path") != seeded_checkpoint.get("path")
        or seeded_stat.get("bytes") != seeded_checkpoint.get("bytes")
    ):
        raise ValueError("recovered seeded checkpoint stat identity absent")
    checkpoint_records.append(dict(seeded_stat))

    anchor = {
        "schema": "olmo-granite-two-source-gate-evaluation-checkpoint-stat-anchors/v1",
        "training_physical_closure_sha256": staged("training-physical-closure-v1.json")[
            "sha256"
        ],
        "historical_files_hashed": 0,
        "files": checkpoint_records,
        **FLAGS,
    }
    anchor_raw = (
        json.dumps(anchor, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    files["checkpoint-stat-identities-v1.json"] = anchor_raw

    capture_root = CAPTURE / "retrieved-capture-recovered-endpoints-v1/run-v1"
    capture_remote = STUDY_REMOTE / "capture-recovered-endpoints-v1"
    model_before = TRAINING / "failure-metadata-v1/run-v1/model-before.json"
    config = {
        "schema": "olmo-granite-two-source-gate-evaluation-config/v1",
        "worker_id": "h100",
        "seed": 2026100222,
        "helpers": helpers,
        "fresh_dev_cases": staged("fresh-dev-cases-v1.json"),
        "fresh_dev_acceptance": staged("fresh-dev-independent-acceptance-v1.json"),
        "capture_acceptance": staged("capture-independent-acceptance-v1.json"),
        "capture_result": run_binding(capture_root, capture_remote, "result.json"),
        "capture_physical_closure": staged("capture-physical-closure-v1.json"),
        "source_manifest": run_binding(
            capture_root, capture_remote, "source/combined-manifest.json"
        ),
        "training_acceptance": staged("training-independent-acceptance-v1.json"),
        "training_result": staged("training-result-v1.json"),
        "training_physical_closure": staged("training-physical-closure-v1.json"),
        "contemporaneous_primary_pure_kl_checkpoint": recovered[arms[0]]["checkpoint"],
        "contemporaneous_primary_pure_kl_metadata": metadata_bindings[arms[0]],
        "two_source_scalar_gate_pure_kl_checkpoint": recovered[arms[1]]["checkpoint"],
        "two_source_scalar_gate_pure_kl_metadata": metadata_bindings[arms[1]],
        "seeded_untrained_checkpoint": seeded_checkpoint,
        "seeded_untrained_metadata": run_binding(
            init_root, init_remote, "initialization/adapter-seeded-untrained.json"
        ),
        "seeded_untrained_control_proof": run_binding(
            init_root, init_remote, "initialization/seeded-control-proof.json"
        ),
        "accepted_target_model_manifest": external(
            model_before,
            STUDY_REMOTE / "paired-training-v1/attempt-v1/run-v1/model-before.json",
        ),
        "checkpoint_stat_identities": binding(
            anchor_raw, REMOTE / "checkpoint-stat-identities-v1.json"
        ),
        "secondary_mapping": paired_config["secondary_mapping"],
        "comparator": staged("compare_two_source_gate.py"),
        "manifest": reference_config["manifest"],
        "plan": staged("PLAN.md"),
        "prospective_inputs": staged("prospective-inputs-v1.json"),
        "plan_approval": staged("prospective-plan-review-v1.json"),
        "code": {
            "driver": staged("evaluate_phase.py"),
            "launcher": staged("launch_evaluation.py"),
            "collector": staged("collect_evaluation.py"),
        },
        "cuda": reference_config["cuda"],
        "lock": reference_config["lock"],
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 1800,
        "inner_timeout_seconds": 1680,
        "models": reference_config["models"],
        "dimensions": {
            "source_layers": 32,
            "source_width": 8192,
            "target_layers": 40,
            "target_width": 2048,
            "rank": 256,
            "residual_rank": 64,
        },
        "parity": {
            "kl_maximum": 1e-5,
            "nll_delta_maximum": 1e-4,
            "argmax_matches": 64,
        },
        "tensor_budget": {
            "native_reference_bytes_maximum": 1 << 30,
            "metadata_bytes_maximum": 256 << 20,
            "disk_reserve_bytes": 30 << 30,
        },
        "flags": dict(FLAGS),
    }
    return config, files


def build() -> dict[str, Any]:
    for name in (
        "protocol-h100-v1.json",
        "upload-v1",
        "upload-manifest-v1.json",
        "code-config-data-v1.tar.gz",
    ):
        if (ROOT / name).exists():
            raise FileExistsError(name)
    config, files = protocol(inputs())
    config_raw = (
        json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    write(ROOT / "protocol-h100-v1.json", config_raw)
    files["protocol-h100-v1.json"] = config_raw
    if len(files) > 40:
        raise ValueError("upload inventory exceeds transport cap")
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for name, raw in files.items():
        write(stage / name, raw)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": {
            name: binding(raw, REMOTE / name) for name, raw in sorted(files.items())
        },
        **FLAGS,
    }
    manifest_raw = (
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    write(ROOT / "upload-manifest-v1.json", manifest_raw)
    archive_path = ROOT / "code-config-data-v1.tar.gz"
    with archive_path.open("xb") as raw_stream:
        with gzip.GzipFile(fileobj=raw_stream, mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for name, raw in sorted(files.items()):
                    info = tarfile.TarInfo(name)
                    info.size = len(raw)
                    info.mode = 0o644
                    archive.addfile(info, io.BytesIO(raw))
    archive_raw = archive_path.read_bytes()
    return {
        "config": binding(config_raw, REMOTE / "protocol-h100-v1.json"),
        "manifest": binding(manifest_raw, REMOTE_ROOT / "upload-manifest-v1.json"),
        "archive": binding(archive_raw, REMOTE_ROOT / archive_path.name),
        "files": len(files),
        **FLAGS,
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
