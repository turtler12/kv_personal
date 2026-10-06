"""Validate the preserved paired-training failure without reading tensor contents."""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
from types import ModuleType
from typing import Any, Mapping

HERE = Path(__file__).resolve().parent
PHASE = HERE.parent
CAMPAIGN = PHASE.parent.parent
CONFIG_SHA256 = "49fe33b8314f3b9f5eea1878af8ed9587f415f7ac3c39363e7d591c2ec25a2eb"
COLLECTOR_SHA256 = "94d337d854c29c2fb561c7b9f7917028055bcb9cb9c8ff9ca287944320d3f66e"
FAILURE_SHA256 = "6f407222e3b775d5a82afbb00791341f2a920de8d5c828c01cf28897afe79b5a"
RAW_FAILURE_SHA256 = "e42073ca58a39fcd3261e75e9cad709887c5f4019bffa3249812436feac30d55"
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
ARMS = ("contemporaneous_primary_pure_kl", "two_source_scalar_gate_pure_kl")
BASE_PARAMETERS = (
    ("encoder", [40, 16384, 256]),
    ("decoder", [40, 256, 2048]),
    ("bias", [40, 1, 2048]),
    ("residual_down", [40, 256, 64]),
    ("residual_up", [40, 64, 2048]),
    ("film_scale_weight", [40, 8, 256]),
    ("film_scale_bias", [40, 1, 256]),
    ("film_shift_weight", [40, 8, 256]),
    ("film_shift_bias", [40, 1, 256]),
)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _snapshot(path: Path) -> bytes:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise ValueError(f"regular evidence file required: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"regular evidence file required: {path}")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

        if identity(before) != identity(after) or identity(after) != identity(current):
            raise ValueError(f"evidence changed during read: {path}")
        if len(raw) != after.st_size:
            raise ValueError(f"evidence length changed: {path}")
        return raw
    finally:
        os.close(descriptor)


def _json(raw: bytes, name: str) -> dict[str, Any]:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": len(raw), "sha256": _sha(raw)}


def _load_collector(path: Path, raw: bytes) -> ModuleType:
    if _sha(raw) != COLLECTOR_SHA256:
        raise ValueError("immutable collector changed")
    spec = importlib.util.spec_from_loader(
        "paired_endpoint_recovery_collector", loader=None
    )
    if spec is None:
        raise ValueError("collector module spec unavailable")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def _false_flags(value: Mapping[str, Any], name: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError(f"{name} qualification flags changed")


def _verify_file_inventory(
    metadata_root: Path, files: Mapping[str, Mapping[str, Any]]
) -> dict[str, bytes]:
    raws: dict[str, bytes] = {}
    for name, expected in files.items():
        raw = _snapshot(metadata_root / name)
        if expected.get("bytes") != len(raw) or expected.get("sha256") != _sha(raw):
            raise ValueError(f"failure file binding changed: {name}")
        raws[name] = raw
    return raws


def _validate_actual_admission(value: Mapping[str, Any], child_pid: int) -> None:
    """Validate the producer's actual admission shape, which predates flag fields."""
    if (
        set(value)
        != {
            "schema",
            "gpu",
            "host_memory",
            "processes",
            "own_bytes",
            "free_disk_bytes",
            "unix",
        }
        or value.get("schema")
        != "olmo-granite-two-source-gate-paired-training-admission/v1"
    ):
        raise ValueError("actual admission fields changed")
    gpu, host, processes = (
        value.get("gpu"),
        value.get("host_memory"),
        value.get("processes"),
    )
    if (
        not isinstance(gpu, Mapping)
        or set(gpu) != {"uuid", "total_bytes", "free_bytes"}
        or not isinstance(host, Mapping)
        or set(host) != {"available_bytes", "process_rss_bytes"}
        or not isinstance(processes, list)
        or any(
            not isinstance(row, Mapping)
            or set(row) != {"pid", "used_bytes"}
            or type(row["pid"]) is not int
            or row["pid"] <= 0
            or type(row["used_bytes"]) is not int
            or row["used_bytes"] < 0
            for row in processes
        )
        or len({row["pid"] for row in processes}) != len(processes)
    ):
        raise ValueError("actual admission structure changed")
    values = (
        gpu["total_bytes"],
        gpu["free_bytes"],
        host["available_bytes"],
        host["process_rss_bytes"],
        value.get("own_bytes"),
        value.get("free_disk_bytes"),
    )
    if any(type(item) is not int or item < 0 for item in values):
        raise ValueError("actual admission numeric values changed")
    if (
        gpu["uuid"] != "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e"
        or gpu["total_bytes"] <= 0
        or gpu["free_bytes"] > gpu["total_bytes"]
        or value["own_bytes"]
        != sum(row["used_bytes"] for row in processes if row["pid"] == child_pid)
        or value["own_bytes"] > 43 << 30
        or gpu["free_bytes"] < 50 << 30
        or host["available_bytes"] < 64 << 30
        or host["process_rss_bytes"] > 64 << 30
        or value["free_disk_bytes"] < 30 << 30
    ):
        raise ValueError("actual admission bounds changed")


def _optimizer(value: Mapping[str, Any], arm: str, step: int) -> None:
    expected = [*BASE_PARAMETERS, *(([("alpha", [40])]) if arm == ARMS[1] else [])]
    if (
        value.get("schema") != "olmo-granite-route-optimizer-state/v1"
        or value.get("expected_step") != step
        or value.get("parameters") != len(expected)
        or [(row.get("name"), row.get("shape")) for row in value.get("rows", [])]
        != expected
        or any(row.get("step") != float(step) for row in value.get("rows", []))
    ):
        raise ValueError(f"{arm} optimizer state changed at step {step}")
    _false_flags(value, "optimizer")


def _floating_manifest_proof(
    endpoint: Mapping[str, Any], initialized: Mapping[str, Any]
) -> dict[str, Any]:
    endpoint_manifest = endpoint.get("adapter_manifest")
    initialized_manifest = initialized.get("adapter_manifest", initialized)
    if not isinstance(endpoint_manifest, Mapping) or not isinstance(
        initialized_manifest, Mapping
    ):
        raise ValueError("adapter manifest absent")
    base = {
        row["name"]: (row["shape"], row["dtype"], row["count"])
        for row in initialized_manifest.get("tensors", [])
    }
    observed = {
        row["name"]: (row["shape"], row["dtype"], row["count"])
        for row in endpoint_manifest.get("tensors", [])
    }
    if len(base) != 13 or len(observed) != 14 or set(observed) - set(base) != {"alpha"}:
        raise ValueError("treatment floating manifest inventory changed")
    if any(observed[name] != contract for name, contract in base.items()):
        raise ValueError("treatment base floating structure changed")
    if observed["alpha"] != ([40], "torch.float32", 40):
        raise ValueError("treatment alpha floating structure changed")
    body = {
        key: endpoint_manifest[key] for key in ("tensor_count", "finite", "tensors")
    }
    if (
        endpoint_manifest.get("finite") is not True
        or endpoint_manifest.get("tensor_count")
        != len(endpoint_manifest.get("tensors", []))
        or endpoint_manifest.get("manifest_sha256") != _canonical(body)
    ):
        raise ValueError("treatment floating manifest digest changed")
    initialized_rows = {row["name"]: row for row in initialized_manifest["tensors"]}
    endpoint_rows = {row["name"]: row for row in endpoint_manifest["tensors"]}
    changed_base = sum(
        initialized_rows[name]["native_sha256"] != endpoint_rows[name]["native_sha256"]
        for name in base
    )
    if changed_base != 9:
        raise ValueError("treatment changed-base inventory changed")
    return {
        "base_floating_tensors": len(base),
        "endpoint_floating_tensors": len(observed),
        "added_floating_tensors": [
            {"name": "alpha", "shape": [40], "dtype": "torch.float32", "count": 40}
        ],
        "changed_base_tensors": changed_base,
        "endpoint_manifest_sha256": endpoint_manifest["manifest_sha256"],
        "post_treatment_model_manifest": "unavailable_due_to_finalization_failure",
        "buffer_structure_proof": "requires_remote_metadata_inspection",
    }


def validate(root: Path = PHASE) -> dict[str, Any]:
    config_path = root / "protocol-h100-v1.json"
    collector_path = root / "collect_training.py"
    failure_path = root / "failure-evidence-v1.json"
    raw_failure_path = root / "failure-metadata-response-v1.json"
    metadata_root = root / "failure-metadata-v1"
    config_raw, collector_raw, failure_raw, raw_failure_raw = map(
        _snapshot, (config_path, collector_path, failure_path, raw_failure_path)
    )
    if _sha(config_raw) != CONFIG_SHA256:
        raise ValueError("paired config changed")
    if (
        _sha(failure_raw) != FAILURE_SHA256
        or _sha(raw_failure_raw) != RAW_FAILURE_SHA256
    ):
        raise ValueError("preserved failure evidence changed")
    config = _json(config_raw, "config")
    failure = _json(failure_raw, "failure evidence")
    collector = _load_collector(collector_path, collector_raw)
    if (
        failure.get("schema")
        != "olmo-granite-two-source-gate-paired-failure-metadata/v1"
    ):
        raise ValueError("failure evidence schema changed")
    files = failure.get("files")
    if not isinstance(files, dict) or len(files) != 26:
        raise ValueError("exact 26-file failure inventory required")
    raws = _verify_file_inventory(metadata_root, files)
    raw_failure = _json(raw_failure_raw, "raw failure response")
    if set(raw_failure.get("files", {})) != set(files):
        raise ValueError("raw failure inventory changed")
    for name, record in raw_failure["files"].items():
        decoded = base64.b64decode(record.get("base64", ""), validate=True)
        if (
            decoded != raws[name]
            or record.get("bytes") != len(decoded)
            or record.get("sha256") != _sha(decoded)
        ):
            raise ValueError(f"raw failure transport changed: {name}")

    data_path = CAMPAIGN / "olmo-granite-route-v1/data-v1/cases-v1.json"
    source_path = (
        CAMPAIGN
        / "olmo-granite-route-v1/retrieved-capture-v1/run-v1/source/combined-manifest.json"
    )
    initialized_path = (
        CAMPAIGN
        / "olmo-granite-selected-layer-comparison-v1/initialization-trace-retry-v1/retrieved-initialization-v1/run-v1/initialization/adapter-initialized-primary-monotone.json"
    )
    seeded_path = (
        CAMPAIGN
        / "olmo-granite-selected-layer-comparison-v1/initialization-trace-retry-v1/retrieved-initialization-v1/run-v1/initialization/adapter-seeded-untrained.json"
    )
    physical_path = root / "upload-v1/feasibility-physical-closure.json"
    data_raw, source_raw, initialized_raw, seeded_raw, physical_raw = map(
        _snapshot,
        (data_path, source_path, initialized_path, seeded_path, physical_path),
    )
    for key, raw in (
        ("data", data_raw),
        ("source_manifest", source_raw),
        ("initialized_checkpoint_metadata", initialized_raw),
        ("seeded_control_metadata", seeded_raw),
        ("feasibility_physical_closure", physical_raw),
    ):
        if config[key].get("bytes") != len(raw) or config[key].get("sha256") != _sha(
            raw
        ):
            raise ValueError(f"accepted {key} binding changed")
    data = _json(data_raw, "frozen training cases")
    source = _json(source_raw, "source manifest")
    initialized = _json(initialized_raw, "initialized metadata")
    physical = _json(physical_raw, "feasibility closure")
    schedule = data.get("training_order")
    cases = data.get("training_cases")
    if (
        not isinstance(schedule, list)
        or len(schedule) != 2048
        or not isinstance(cases, list)
        or len(cases) != 2048
    ):
        raise ValueError("frozen TRAIN2048 schedule changed")
    case_by_id = {case["id"]: case for case in cases}
    if len(case_by_id) != 2048:
        raise ValueError("TRAIN case identities changed")

    last_alpha: dict[str, Any] | None = None
    endpoints: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        updates_name = f"run-v1/training/{arm}/updates.jsonl"
        updates = [json.loads(line) for line in raws[updates_name].splitlines()]
        if len(updates) != 2048:
            raise ValueError(f"{arm} update count changed")
        for expected, row in zip(schedule, updates, strict=True):
            frozen = case_by_id.get(expected.get("case_id"))
            if frozen is None:
                raise ValueError("schedule case missing")
            collector.validate_training_update(
                row, {**expected, "arm": arm, "render_checks": frozen["render_checks"]}
            )
        _optimizer(
            _json(
                raws[f"run-v1/training/{arm}/optimizer-state-after-first-update.json"],
                "optimizer first",
            ),
            arm,
            1,
        )
        _optimizer(
            _json(
                raws[f"run-v1/training/{arm}/optimizer-state-final.json"],
                "optimizer final",
            ),
            arm,
            2048,
        )
        endpoint_name = f"run-v1/training/{arm}/adapter-endpoint-{arm}-02048.json"
        endpoints[arm] = _json(raws[endpoint_name], "endpoint metadata")
        if arm == ARMS[1]:
            last_alpha = {
                "norm": updates[-1]["alpha_parameter_norm"],
                "sha256": updates[-1]["alpha_parameter_sha256"],
            }

    run = _json(raws["run-v1/RUN.json"], "RUN")
    child_pid = run.get("pid")
    if type(child_pid) is not int or child_pid <= 0:
        raise ValueError("child PID changed")
    dispatch = _json(raws["dispatch.json"], "dispatch")
    monitor = _json(raws["monitor-launch.json"], "monitor launch")
    launch = _json(raws["launch.json"], "launch")
    exit_receipt = _json(raws["exit.json"], "exit")
    error = _json(raws["error.json"], "error")
    if (
        dispatch.get("monitor_pid") != 529411
        or monitor.get("monitor_pid") != 529411
        or launch.get("monitor_pid") != 529411
        or launch.get("pid") != 529412
        or child_pid != 529412
        or exit_receipt.get("pid") != 529412
        or exit_receipt.get("monitor_pid") != 529411
        or error.get("pid") != 529412
        or error.get("monitor_pid") != 529411
        or any(
            value.get("config_sha256") != CONFIG_SHA256
            for value in (dispatch, monitor, launch, exit_receipt, run)
        )
        or exit_receipt.get("returncode") != 1
        or exit_receipt.get("child_reaped") is not True
        or exit_receipt.get("timed_out") is not False
        or exit_receipt.get("signals_received") != []
        or exit_receipt.get("signals_sent") != []
        or error.get("returncode") != 1
        or error.get("child_reaped") is not True
        or error.get("signals_received") != []
        or error.get("signals_sent") != []
        or not (
            dispatch["unix"]
            == monitor["unix"]
            <= launch["started_unix"]
            <= run["started_unix"]
            <= exit_receipt["finished_unix"]
            <= error["finished_unix"]
        )
    ):
        raise ValueError("paired failure lifecycle changed")
    admission = _json(raws["run-v1/admission.json"], "admission")
    _validate_actual_admission(admission, child_pid)
    resources = [
        json.loads(line) for line in raws["run-v1/resources.jsonl"].splitlines()
    ]
    if len(resources) != 4098:
        raise ValueError("resource receipt count changed")
    expected_stages = [
        "arm-1-target-model-loaded",
        *[f"arm-1-update-{step}-before-barrier" for step in range(1, 2049)],
        "arm-2-target-model-loaded",
        *[f"arm-2-update-{step}-before-barrier" for step in range(1, 2049)],
    ]
    if [row.get("stage") for row in resources] != expected_stages:
        raise ValueError("resource stage order changed")
    previous_unix = run["started_unix"]
    for row in resources:
        collector.validate_resource_row(row, child_pid)
        if (
            row.get("unix", 0) < previous_unix
            or row["unix"] > exit_receipt["finished_unix"]
        ):
            raise ValueError("resource chronology changed")
        if {item["pid"] for item in row["processes"]} != {68068, 529412}:
            raise ValueError("resource owner inventory changed")
        previous_unix = row["unix"]
    cleanups = {
        arm: _json(raws[f"run-v1/cleanup-{arm}.json"], "cleanup") for arm in ARMS
    }
    if any(
        value != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
        for value in cleanups.values()
    ):
        raise ValueError("strict-zero cleanup changed")
    failed = _json(raws["run-v1/FAILED.json"], "FAILED")
    if (
        failed.get("error_type") != "PairedTrainingError"
        or failed.get("error_message") != "endpoint adapter structure changed"
    ):
        raise ValueError("terminal failure changed")
    _false_flags(failed, "FAILED")

    source_records = {
        row["case_id"]: row
        for row in source.get("records", [])
        if row.get("study_split") == "training"
    }
    if set(source_records) != set(case_by_id):
        raise ValueError("TRAIN2048 source inventory changed")
    source_stats = [source_records[row["case_id"]]["stat_identity"] for row in schedule]
    init_stat = physical.get("initialized_checkpoint_stat")
    seeded_stat = physical.get("seeded_control_checkpoint_stat")
    if not isinstance(init_stat, Mapping) or not isinstance(seeded_stat, Mapping):
        raise ValueError("checkpoint stat anchors absent")
    if (
        init_stat.get("path") != config["initialized_checkpoint"]["path"]
        or seeded_stat.get("path") != config["seeded_control_checkpoint"]["path"]
    ):
        raise ValueError("checkpoint stat anchors changed")
    proof = _floating_manifest_proof(endpoints[ARMS[1]], initialized)
    return {
        "schema": "olmo-granite-two-source-gate-paired-endpoint-recovery-validation/v1",
        "config_sha256": CONFIG_SHA256,
        "failure_evidence": _binding(failure_raw, failure_path),
        "raw_failure_response": _binding(raw_failure_raw, raw_failure_path),
        "failure_files_verified": 26,
        "arms": list(ARMS),
        "updates_verified_per_arm": 2048,
        "training_schedule_sha256": data["training_order_sha256"],
        "source_records_verified": 2048,
        "source_stat_identities": source_stats,
        "initialized_checkpoint_stat": init_stat,
        "seeded_control_checkpoint_stat": seeded_stat,
        "optimizer_steps_verified": {arm: [1, 2048] for arm in ARMS},
        "last_alpha": last_alpha,
        "floating_manifest_recovery_proof": proof,
        "strict_zero_cleanups_verified": 2,
        "lifecycle": {
            "monitor_pid": 529411,
            "child_pid": 529412,
            "returncode": 1,
            "child_reaped": True,
            "timed_out": False,
            "signals_received": [],
            "signals_sent": [],
        },
        "resource_rows_verified": 4098,
        "failure": {
            "error_type": failed["error_type"],
            "error_message": failed["error_message"],
        },
        **FLAGS,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=PHASE)
    args = parser.parse_args()
    print(json.dumps(validate(args.root), sort_keys=True))


if __name__ == "__main__":
    main()
