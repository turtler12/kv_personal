"""Read-only physical closure for the initialization-retry receiver study.

This is an additive repair of the frozen v1/v2 verifiers.  The historical
``PositionAwareAdapter`` default-control receipt predates the five publication
flags; its exact schema is validated separately from the flagged multisource
control receipt.  The installed bundle uses its own frozen receiver manifest
schema rather than the selected-layer producer schema assumed by v1/v2.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping


HOST = "192.222.58.253"
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/"
    "qwen-phi-multisource-receiver-v1-initialization-retry-v1"
)
PROTOCOL_SHA256 = "98df90e88c43feb41322560bba31739d753fbf202ea21e28da9fbb1eace83d98"
ARCHIVE_SHA256 = "15b6e8c85f210795522a46658ac8021cbfef9edd829d20069ac4cd55843eaea2"
MANIFEST_SHA256 = "2c64f4829558bdebdc618e202b8c772b147e651b3d8dd8c545049f5fc8a22892"
ORIGINAL_VERIFIER_SHA256 = (
    "875f97865ca1df202049cdf89689e838d415094c46e4da404e791ce629d1b918"
)
V2_VERIFIER_SHA256 = "e84d89bcd25bb865a3d31b011ee706c455859e96652769518c9be6f8abbd86e9"
MANIFEST_SCHEMA = "multisource-receiver-upload/v1"
GPU_UUID = "GPU-6921986c-762e-7cca-b03f-abc354e13109"
PROTECTED_PID = 25085
LOCK_DEVICE = 64769
LOCK_INODE = 19190451
LABELS = ("primary_monotone", "multisource")
ARMS = {
    "native_cached",
    "mapped_correct_source",
    "physical_source_zero",
    "shuffled_source",
    "frozen_untrained_mapper",
}
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
BASE_CONTROL_KEYS = {
    "adapter_class",
    "all_parameters_frozen",
    "buffer_storage_aliased",
    "buffer_values_equal",
    "control",
    "copied_buffers",
    "dimensions",
    "dtype",
    "endpoint_parameters_copied",
    "normalization_buffers",
    "normalization_sha256",
    "parameter_initialization",
    "parameter_names",
    "parameter_storage_aliased",
    "position_feature_schema",
    "position_feature_width",
    "seed",
    "training",
}
BASE_PARAMETER_NAMES = [
    "bias",
    "decoder",
    "encoder",
    "film_scale_bias",
    "film_scale_weight",
    "film_shift_bias",
    "film_shift_weight",
    "residual_down",
    "residual_up",
]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> Any:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing regular evidence: {path}")
    return json.loads(path.read_text())


def jsonl(path: Path) -> list[dict[str, Any]]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing regular evidence: {path}")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"invalid JSONL evidence: {path}")
    return rows


def publish(path: Path, value: Mapping[str, Any]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def exact_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError(f"{label} publication flags changed")


def physical(binding: Mapping[str, Any], *, rehash: bool) -> dict[str, Any]:
    if set(binding) != {"path", "bytes", "sha256"}:
        raise ValueError("physical binding fields changed")
    path = Path(str(binding["path"]))
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"symlink evidence: {path}")
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_size != binding["bytes"]:
            raise ValueError(f"nonregular or resized evidence: {path}")
        if rehash:
            digest = hashlib.sha256()
            while block := os.read(descriptor, 8 << 20):
                digest.update(block)
            if digest.hexdigest() != binding["sha256"]:
                raise ValueError(f"content changed: {path}")
        after = os.fstat(descriptor)
        identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        if identity != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError(f"evidence changed during verification: {path}")
        return {
            **binding,
            "rehashed": rehash,
            "device": before.st_dev,
            "inode": before.st_ino,
            "mtime_ns": before.st_mtime_ns,
        }
    finally:
        os.close(descriptor)


def strict_zero(path: Path) -> None:
    if load(path) != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
        raise ValueError(f"strict-zero cleanup changed: {path}")


def default_gpu_query() -> list[dict[str, Any]]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    rows = []
    for line in result.stdout.splitlines():
        if line.strip():
            gpu, pid, name, memory = [part.strip() for part in line.split(",", 3)]
            rows.append(
                {
                    "gpu_uuid": gpu,
                    "pid": int(pid),
                    "process_name": name,
                    "used_gpu_memory_mib": int(memory),
                }
            )
    return rows


def _validate_manifest(
    manifest: Mapping[str, Any], code: Path
) -> Mapping[str, Any]:
    files = manifest.get("files")
    if (
        manifest.get("schema") != MANIFEST_SCHEMA
        or manifest.get("remote_directory") != str(code)
        or manifest.get("contains_tensors") is not False
        or not isinstance(files, dict)
        or len(files) != 46
    ):
        raise ValueError("installed manifest changed")
    exact_flags(manifest, "manifest")
    return files


def _installed(root: Path) -> dict[str, str]:
    code = root / "code-v1"
    protocol_path = code / "protocol-gh200-v1.json"
    manifest_path = root / "upload-manifest-v1.json"
    archive_path = root / "code-config-data-v1.tar.gz"
    if (
        sha(protocol_path) != PROTOCOL_SHA256
        or sha(manifest_path) != MANIFEST_SHA256
        or sha(archive_path) != ARCHIVE_SHA256
    ):
        raise ValueError("installed bundle hash changed")
    manifest = load(manifest_path)
    files = _validate_manifest(manifest, code)
    installed = {}
    for name, binding in files.items():
        path = code / name
        if (
            not isinstance(binding, dict)
            or binding.get("path") != str(path)
            or physical(binding, rehash=True)["sha256"] != binding["sha256"]
        ):
            raise ValueError(f"installed binding changed: {name}")
        installed[name] = binding["sha256"]
    return installed


def _terminal(parent: Path) -> dict[str, Any]:
    run = parent / "run-v1"
    for marker in (
        run / "FAILED.json",
        run / "source/stage-error.json",
        run / "recipient/stage-error.json",
        run / "recipient/primary-error.json",
        run / "recipient/cleanup-error.json",
        parent / "dispatch-failed.json",
    ):
        if marker.exists():
            raise ValueError(f"failure marker present: {marker.name}")
    result_path = run / "result.json"
    result = load(result_path)
    recipient = load(run / "recipient/result.json")
    started = load(run / "RUN.json")
    work = load(run / "WORK-COMPLETE.json")
    launch = load(parent / "launch.json")
    monitor = load(parent / "monitor-launch.json")
    exited = load(parent / "exit.json")
    for label, value in (
        ("result", result),
        ("recipient", recipient),
        ("RUN", started),
        ("WORK", work),
        ("launch", launch),
        ("monitor", monitor),
        ("exit", exited),
    ):
        exact_flags(value, label)
    pid, monitor_pid = started.get("pid"), launch.get("monitor_pid")
    if (
        not isinstance(pid, int)
        or isinstance(pid, bool)
        or pid <= 0
        or not isinstance(monitor_pid, int)
        or isinstance(monitor_pid, bool)
        or monitor_pid <= 0
        or launch.get("pid") != pid
        or work.get("pid") != pid
        or exited.get("pid") != pid
        or monitor.get("monitor_pid") != monitor_pid
        or started.get("protocol_sha256") != PROTOCOL_SHA256
        or work.get("protocol_sha256") != PROTOCOL_SHA256
        or result.get("protocol_sha256") != PROTOCOL_SHA256
        or work.get("result_sha256") != sha(result_path)
        or result != {**recipient, "protocol_sha256": PROTOCOL_SHA256}
        or exited.get("returncode") != 0
        or exited.get("timed_out") is not False
        or exited.get("signals_received") != []
        or exited.get("error") is not None
        or not float(started.get("unix", 0))
        <= float(work.get("unix", 0))
        <= float(exited.get("unix", 0))
        or float(launch.get("started_unix", 0)) <= 0
        or float(monitor.get("unix", 0)) <= 0
    ):
        raise ValueError("terminal lifecycle changed")
    expected = {
        "schema": "qwen-phi-multisource-receiver-result/v1",
        "models_frozen": True,
        "source_files_unchanged": True,
        "updates_per_arm": 2048,
        "training_arms": 1,
        "training_cases": 2048,
        "baseline_training_reused": True,
        "evaluation_candidates": 2,
        "evaluation_rows": 128,
        "initialization_cases_per_arm": 16,
        "fresh_optimizer_per_arm": True,
        "optimizer_state_resumed": False,
        "representation_probe_is_separate": True,
    }
    if any(recipient.get(key) != value for key, value in expected.items()):
        raise ValueError("receiver result contract changed")
    if set(recipient.get("training_endpoints", {})) != set(LABELS) or set(
        recipient.get("results", {})
    ) != set(LABELS):
        raise ValueError("receiver result inventory changed")
    return {"pid": pid, "monitor_pid": monitor_pid, "recipient": recipient}


def _sources(
    parent: Path,
    protocol: Mapping[str, Any],
    recipient: Mapping[str, Any],
    *,
    expected_training: int = 2048,
    expected_validation: int = 64,
) -> dict[str, Any]:
    run = parent / "run-v1"
    before = load(run / "recipient/source-files-before.json")
    after = load(run / "recipient/source-files-after.json")
    if before != after or recipient.get("source_files_after") != after:
        raise ValueError("source inventories differ")
    exact_flags(before, "source inventory")
    payload = load(Path(str(protocol["data"]["path"])))
    cases = payload.get("cases")
    records = before.get("files")
    if not isinstance(cases, list) or not isinstance(records, list):
        raise ValueError("source inventory shape changed")
    ordered = [case["id"] for case in cases]
    if before.get("case_ids") != ordered or [row.get("case_id") for row in records] != ordered:
        raise ValueError("source order changed")
    training_ids = [case["id"] for case in cases if case.get("study_split") == "training"]
    validation_ids = [case["id"] for case in cases if case.get("study_split") == "validation"]
    if len(training_ids) != expected_training or len(validation_ids) != expected_validation:
        raise ValueError("source partition changed")
    training_index = load(Path(str(protocol["training_capture_index"]["path"])))
    closure = load(Path(str(protocol["baseline_reference"]["physical_closure"]["path"])))
    prior_rows = closure.get("source_records")
    if not isinstance(training_index, dict) or not isinstance(prior_rows, list):
        raise ValueError("prior source closure changed")
    prior = {(row["path"], row["bytes"], row["sha256"]): row for row in prior_rows}
    indexed = {row["case_id"]: row for row in records}
    training_observations = []
    for case_id in training_ids:
        binding = indexed[case_id].get("file")
        expected = training_index.get(case_id, {}).get("file")
        if binding != expected or not isinstance(binding, dict):
            raise ValueError("reused TRAIN binding changed")
        key = (binding["path"], binding["bytes"], binding["sha256"])
        if key not in prior:
            raise ValueError("reused TRAIN binding lacks prior physical closure")
        observed = physical(binding, rehash=False)
        if any(observed[field] != prior[key][field] for field in ("device", "inode", "mtime_ns")):
            raise ValueError("reused TRAIN file identity changed")
        training_observations.append(observed)
    validation_observations = []
    for case_id in validation_ids:
        binding = indexed[case_id].get("file")
        if not isinstance(binding, dict):
            raise ValueError("fresh DEV binding changed")
        validation_observations.append(physical(binding, rehash=True))
    return {
        "entries": len(records),
        "training_statted": len(training_observations),
        "training_rehashed": 0,
        "validation_rehashed": len(validation_observations),
        "validation": validation_observations,
    }


def _validate_default_control(label: str, control: Mapping[str, Any]) -> None:
    if label == "multisource":
        exact_flags(control, "multisource default control")
        if (
            control.get("schema") != "qwen-phi-multisource-untrained-control/v1"
            or control.get("adapter_class") != "MultisourcePositionAwareAdapter"
            or control.get("endpoint_parameters_copied") is not False
            or control.get("parameter_storage_aliased") is not False
            or control.get("all_parameters_frozen") is not True
            or control.get("finite") is not True
        ):
            raise ValueError("multisource control changed")
        return
    if label != "primary_monotone" or set(control) != BASE_CONTROL_KEYS:
        raise ValueError("baseline control schema changed")
    if (
        control.get("adapter_class") != "PositionAwareAdapter"
        or control.get("control") != "frozen_untrained_mapper"
        or control.get("seed") != 2026093004
        or control.get("dtype") != "float32"
        or control.get("training") is not False
        or control.get("all_parameters_frozen") is not True
        or control.get("buffer_storage_aliased") is not False
        or control.get("buffer_values_equal") is not True
        or control.get("endpoint_parameters_copied") is not False
        or control.get("parameter_storage_aliased") is not False
        or control.get("copied_buffers")
        != ["selected", "x_mean", "x_scale", "y_mean", "y_scale"]
        or control.get("normalization_buffers")
        != ["x_mean", "x_scale", "y_mean", "y_scale"]
        or control.get("parameter_initialization")
        != "adapter_class_default_initialization"
        or control.get("parameter_names") != BASE_PARAMETER_NAMES
        or control.get("position_feature_schema") != "mesh-alignment-geometry/v1"
        or control.get("position_feature_width") != 8
    ):
        raise ValueError("baseline control changed")


def _endpoints_controls_and_model(
    parent: Path, protocol: Mapping[str, Any], recipient: Mapping[str, Any]
) -> dict[str, Any]:
    run = parent / "run-v1"
    frozen = load(run / "recipient/ENDPOINTS-FROZEN.json")
    exact_flags(frozen, "endpoint freeze")
    endpoints = recipient["training_endpoints"]
    if (
        frozen.get("endpoints") != endpoints
        or frozen.get("candidates") != endpoints
        or frozen.get("dev_evaluation_observed") is not False
    ):
        raise ValueError("endpoint freeze changed")
    baseline = load(Path(str(protocol["baseline_reference"]["endpoint"]["path"])))
    if (
        endpoints["primary_monotone"] != baseline
        or (run / "recipient/training/primary_monotone").exists()
        or recipient.get("baseline_checkpoint_sha256")
        != baseline.get("checkpoint", {}).get("sha256")
    ):
        raise ValueError("frozen baseline endpoint changed")
    treatment_endpoint = endpoints["multisource"]
    if (
        treatment_endpoint.get("schema") != "qwen-phi-multisource-adapter/v1"
        or treatment_endpoint.get("arm") != "multisource"
        or treatment_endpoint.get("step") != 2048
        or treatment_endpoint.get("optimizer_updates") != 2048
        or treatment_endpoint.get("baseline_checkpoint_sha256")
        != baseline.get("checkpoint", {}).get("sha256")
    ):
        raise ValueError("treatment endpoint lineage changed")
    endpoint_files = {
        label: physical(endpoints[label]["checkpoint"], rehash=True) for label in LABELS
    }
    native = load(Path(str(protocol["native_domain_reference"]["path"]))).get(
        "model_manifest"
    )
    treatment = run / "recipient/training/multisource"
    for path in (treatment / "model-before.json", treatment / "model-after.json"):
        if load(path) != native:
            raise ValueError("training native model changed")
    for path in (
        run / "recipient/parameter-before.json",
        run / "recipient/parameter-after.json",
    ):
        if load(path) != native:
            raise ValueError("evaluation native model changed")
    strict_zero(run / "source/cleanup.json")
    strict_zero(treatment / "cleanup.json")
    strict_zero(run / "recipient/cleanup.json")
    baseline_manifest = load(Path(str(protocol["baseline_reference"]["adapter_after"]["path"])))
    treatment_manifest = load(treatment / "adapter-after.json")
    evidence = {}
    validation_ids = load(Path(str(protocol["data"]["path"]))).get("validation_ids")
    for label in LABELS:
        root = run / "recipient/evaluation" / label
        result = recipient["results"][label]
        measurements = root / "measurements.jsonl"
        if result != {
            "rows": 64,
            "checkpoint": endpoints[label],
            "measurements": {
                "path": str(measurements),
                "bytes": measurements.stat().st_size,
                "sha256": sha(measurements),
            },
            **FLAGS,
        }:
            raise ValueError("evaluation result binding changed")
        rows = jsonl(measurements)
        if len(rows) != 64 or [row.get("case_id") for row in rows] != validation_ids:
            raise ValueError("DEV row inventory changed")
        for row in rows:
            exact_flags(row, "DEV row")
            if (
                row.get("candidate") != label
                or row.get("checkpoint_sha256") != endpoints[label]["checkpoint"]["sha256"]
                or type(row.get("optimizer_updates")) is not int
                or row.get("optimizer_updates") != 0
                or set(row.get("arms", {})) != ARMS
            ):
                raise ValueError("DEV source-control evidence changed")
        before = load(root / "adapter-before.json")
        after = load(root / "adapter-after.json")
        expected_manifest = baseline_manifest if label == "primary_monotone" else treatment_manifest
        if (
            before != after
            or not isinstance(before, list)
            or len(before) != 2
            or before[0] != expected_manifest
        ):
            raise ValueError("evaluation adapter changed")
        control = load(root / "default-weight-control.json")
        _validate_default_control(label, control)
        evidence[label] = {
            "measurements": {"path": str(measurements), "sha256": sha(measurements)},
            "adapter_before": {
                "path": str(root / "adapter-before.json"),
                "sha256": sha(root / "adapter-before.json"),
            },
            "adapter_after": {
                "path": str(root / "adapter-after.json"),
                "sha256": sha(root / "adapter-after.json"),
            },
            "control": {
                "path": str(root / "default-weight-control.json"),
                "sha256": sha(root / "default-weight-control.json"),
            },
        }
    return {"endpoints": endpoint_files, "evaluation": evidence}


def _phase(name: str, callback: Callable[[], Any]) -> Any:
    print(
        json.dumps({"physical_verifier_phase": name, "status": "started"}),
        file=sys.stderr,
        flush=True,
    )
    result = callback()
    print(
        json.dumps({"physical_verifier_phase": name, "status": "complete"}),
        file=sys.stderr,
        flush=True,
    )
    return result


def _require_owned_pids_absent(
    terminal: Mapping[str, Any], proc_root: Path
) -> None:
    if (proc_root / str(terminal["pid"])).exists() or (
        proc_root / str(terminal["monitor_pid"])
    ).exists():
        raise ValueError("task process is still alive")


def _bound_evidence(root: Path, parent: Path, proc_root: Path) -> dict[str, Any]:
    installed = _phase("installed_bundle", lambda: _installed(root))
    protocol = load(root / "code-v1/protocol-gh200-v1.json")
    exact_flags(protocol, "protocol")
    terminal = _phase("terminal_lifecycle", lambda: _terminal(parent))
    _phase(
        "owned_pids_absent",
        lambda: _require_owned_pids_absent(terminal, proc_root),
    )
    # Validate the cheap, schema-sensitive endpoint/control/model evidence before
    # the intentionally expensive 64-file DEV content rehash.
    frozen = _phase(
        "endpoints_controls_and_model",
        lambda: _endpoints_controls_and_model(parent, protocol, terminal["recipient"]),
    )
    sources = _phase(
        "source_inventory_and_dev_rehash",
        lambda: _sources(parent, protocol, terminal["recipient"]),
    )
    return {
        "installed": installed,
        "protocol": protocol,
        "terminal": terminal,
        "frozen": frozen,
        "sources": sources,
    }


def verify_remote(
    *,
    gpu_query: Callable[[], list[dict[str, Any]]] = default_gpu_query,
    proc_root: Path = Path("/proc"),
) -> dict[str, Any]:
    root = REMOTE_ROOT
    parent = root / "attempt-v1/gh200"
    evidence = _bound_evidence(root, parent, proc_root)
    installed = evidence["installed"]
    protocol = evidence["protocol"]
    frozen = evidence["frozen"]
    sources = evidence["sources"]
    owners = _phase("gpu_ownership", gpu_query)
    selected = [row for row in owners if row.get("gpu_uuid") == GPU_UUID]
    if PROTECTED_PID not in [row.get("pid") for row in selected] or not (
        proc_root / str(PROTECTED_PID)
    ).exists():
        raise ValueError("protected service changed")
    def verify_lock() -> None:
        lock_path = Path(str(protocol["lock"]["path"]))
        with lock_path.open("r+") as lock:
            identity = os.fstat(lock.fileno())
            if (identity.st_dev, identity.st_ino) != (LOCK_DEVICE, LOCK_INODE):
                raise ValueError("original lock identity changed")
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    _phase("persistent_lock", verify_lock)
    return {
        "schema": "qwen-phi-multisource-receiver-initialization-retry-physical-completion/v3",
        "verdict": "PASS_PHYSICAL_AND_LIFECYCLE_CLOSURE",
        "protocol_sha256": PROTOCOL_SHA256,
        "original_verifier_sha256": ORIGINAL_VERIFIER_SHA256,
        "v2_verifier_sha256": V2_VERIFIER_SHA256,
        "installed_files_verified": len(installed),
        "source_closure": sources,
        "frozen_evidence": frozen,
        "task_pids_absent": True,
        "lock_released": True,
        "protected_pid": PROTECTED_PID,
        "protected_pid_present": True,
        "gpu_owners_observed": selected,
        "source_cleanup_strict_zero": True,
        "training_cleanup_strict_zero": True,
        "recipient_cleanup_strict_zero": True,
        "unix": time.time(),
        **FLAGS,
    }


def command() -> list[str]:
    source = Path(__file__).read_text()
    script = (
        "ns={'__name__':'receiver_physical_closure'};"
        f"exec({source!r},ns);"
        "print(ns['json'].dumps(ns['verify_remote']()))"
    )
    remote = ["/home/ubuntu/model-mesh-20260926/runtime/bin/python", "-c", script]
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=8",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=2",
        f"ubuntu@{HOST}",
        shlex.join(remote),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("receipt already exists; do not duplicate verification")
    root = Path(__file__).resolve().parent.parent
    for name, expected in (
        ("protocol-gh200-v1.json", PROTOCOL_SHA256),
        ("code-config-data-v1.tar.gz", ARCHIVE_SHA256),
        ("upload-manifest-v1.json", MANIFEST_SHA256),
    ):
        if sha(root / name) != expected:
            raise ValueError(f"local frozen input changed: {name}")
    reply = subprocess.run(command(), capture_output=True, text=True, timeout=1800)
    if reply.returncode != 0:
        raise RuntimeError(
            "remote physical verifier failed: "
            f"returncode={reply.returncode}; stdout={reply.stdout!r}; stderr={reply.stderr!r}"
        )
    value = json.loads(reply.stdout)
    value["verifier_sha256"] = sha(Path(__file__))
    publish(args.output, value)
    print(
        json.dumps(
            {"output": str(args.output), "sha256": sha(args.output)}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
