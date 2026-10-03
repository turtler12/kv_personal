"""Read-only physical and lifecycle closure for the H100 evaluation recovery."""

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
import tempfile
import time
from typing import Any, Callable, Mapping


HOST = "192.222.52.111"
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/phi-granite-selected-layer-eval-recovery-v1-receiver-spec-retry-v1"
)
ORIGINAL_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/"
    "phi-granite-selected-layer-comparison-v1-admission-retry-v1"
)
PROTOCOL_SHA256 = "f356db173f72c1d033aee0c4de48d7c7857ffbe303af62276acd03ce0f377f0c"
MANIFEST_SHA256 = "79a62d8ee7eb5329e9055c6527b1dd7441ef6d5f56223926fc6c9416fb2109b6"
ARCHIVE_SHA256 = "10dde95419eb24a051bc4e2577676606656a5cdfe9c456ebad0e3fdaa35906c6"
ORIGINAL_PROTOCOL_SHA256 = (
    "897c966857d85f10e0a8ac278258f700593d177dc953f3e81134fb577ee4b432"
)
ORIGINAL_PHYSICAL_SHA256 = (
    "4be79a02884363c0fc5491b661415e67bed37073a639ee2c98362ae5490dbe6d"
)
GPU_UUID = "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e"
PROTECTED_PID = 68068
LOCK_DEVICE = 64769
LOCK_INODE = 30718008
LABELS = ("normalized_depth", "primary_monotone")
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
RECOVERY_FLAGS = {
    "original_execution_failed": True,
    "original_success_synthesized": False,
    "source_training_reused": True,
    "training_performed": False,
    "capture_performed": False,
    "initialization_performed": False,
    "cohort_exposed": True,
    "decision_certified": False,
    **FLAGS,
}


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


def publish(path: Path, value: Mapping[str, Any]) -> None:
    """Durably publish a new receipt without exposing partial JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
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


def exact_flags(value: Mapping[str, Any], expected: Mapping[str, bool], label: str) -> None:
    if any(value.get(key) is not wanted for key, wanted in expected.items()):
        raise ValueError(f"{label} publication flags changed")


def strict_zero(path: Path) -> None:
    if load(path) != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
        raise ValueError(f"strict-zero cleanup changed: {path}")


def physical(binding: Mapping[str, Any], *, rehash: bool) -> dict[str, Any]:
    if set(binding) != {"path", "bytes", "sha256"}:
        raise ValueError("physical binding fields changed")
    path = Path(str(binding["path"]))
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"symlink evidence: {path}")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size != binding["bytes"]:
            raise ValueError(f"nonregular or resized evidence: {path}")
        if rehash:
            digest = hashlib.sha256()
            while block := os.read(fd, 8 << 20):
                digest.update(block)
            if digest.hexdigest() != binding["sha256"]:
                raise ValueError(f"content changed: {path}")
        after = os.fstat(fd)
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ValueError(f"evidence changed during verification: {path}")
        return {
            **binding,
            "rehashed": rehash,
            "device": before.st_dev,
            "inode": before.st_ino,
            "mtime_ns": before.st_mtime_ns,
        }
    finally:
        os.close(fd)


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
        if not line.strip():
            continue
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


def _installed(root: Path, expected_files: int) -> dict[str, str]:
    code = root / "code-v1"
    protocol_path = code / "protocol-h100-v1.json"
    manifest_path = root / "upload-manifest-v1.json"
    archive_path = root / "code-config-data-v1.tar.gz"
    if (
        sha(protocol_path) != PROTOCOL_SHA256
        or sha(manifest_path) != MANIFEST_SHA256
        or sha(archive_path) != ARCHIVE_SHA256
    ):
        raise ValueError("installed recovery bundle hash changed")
    manifest = load(manifest_path)
    files = manifest.get("files")
    if (
        manifest.get("schema") != "selected-layer-upload/v1"
        or manifest.get("remote_directory") != str(code)
        or manifest.get("contains_tensors") is not False
        or not isinstance(files, dict)
        or len(files) != expected_files
    ):
        raise ValueError("installed recovery manifest changed")
    exact_flags(manifest, FLAGS, "manifest")
    installed = {}
    for name, binding in files.items():
        path = code / name
        if (
            not isinstance(binding, dict)
            or set(binding) != {"path", "bytes", "sha256"}
            or binding["path"] != str(path)
        ):
            raise ValueError(f"installed recovery binding changed: {name}")
        physical(binding, rehash=True)
        installed[name] = binding["sha256"]
    return installed


def _terminal(parent: Path, protocol: Mapping[str, Any]) -> dict[str, Any]:
    run = parent / "run-v1"
    for marker in (
        run / "FAILED.json",
        run / "primary-error.json",
        run / "recipient/stage-error.json",
        run / "recipient/primary-error.json",
        run / "recipient/cleanup-error.json",
        parent / "dispatch-failed.json",
    ):
        if marker.exists():
            raise ValueError(f"recovery failure marker present: {marker.name}")
    result_path = run / "result.json"
    result = load(result_path)
    recipient = load(run / "recipient/result.json")
    work = load(run / "WORK-COMPLETE.json")
    started = load(run / "RUN.json")
    launch = load(parent / "launch.json")
    monitor = load(parent / "monitor-launch.json")
    exited = load(parent / "exit.json")
    exact_flags(result, RECOVERY_FLAGS, "result")
    exact_flags(recipient, RECOVERY_FLAGS, "recipient")
    for label, value in (("WORK", work), ("RUN", started)):
        exact_flags(value, FLAGS, label)
    pid = started.get("pid")
    monitor_pid = launch.get("monitor_pid")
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
        or not (
            float(started.get("unix", 0))
            <= float(work.get("unix", 0))
            <= float(exited.get("unix", 0))
        )
        or float(launch.get("started_unix", 0)) <= 0
        or float(monitor.get("unix", 0)) <= 0
    ):
        raise ValueError("recovery terminal lifecycle changed")
    if (
        recipient.get("schema") != "phi-granite-selected-layer-eval-recovery-result/v1"
        or recipient.get("models_frozen") is not True
        or recipient.get("source_files_unchanged") is not True
        or recipient.get("evaluation_candidates") != 2
        or recipient.get("evaluation_rows") != 128
        or set(recipient.get("training_endpoints", {})) != set(LABELS)
        or set(recipient.get("results", {})) != set(LABELS)
    ):
        raise ValueError("recovery result contract changed")
    return {
        "pid": pid,
        "monitor_pid": monitor_pid,
        "result": result,
        "recipient": recipient,
        "bindings": {
            "run": {"path": str(run / "RUN.json"), "sha256": sha(run / "RUN.json")},
            "work": {
                "path": str(run / "WORK-COMPLETE.json"),
                "sha256": sha(run / "WORK-COMPLETE.json"),
            },
            "result": {"path": str(result_path), "sha256": sha(result_path)},
            "exit": {"path": str(parent / "exit.json"), "sha256": sha(parent / "exit.json")},
        },
    }


def _original_failure(
    original: Path,
    protocol: Mapping[str, Any],
    physical_receipt: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    parent = original / "attempt-v1/h100"
    run = parent / "run-v1"
    original_execution = protocol.get("original_execution")
    if (
        not isinstance(original_execution, dict)
        or original_execution.get("status") != "FAILED_AFTER_TRAINING_BEFORE_DEV"
        or original_execution.get("protocol_sha256") != ORIGINAL_PROTOCOL_SHA256
    ):
        raise ValueError("original execution binding changed")
    evidence = {}
    for name in (
        "protocol",
        "driver",
        "run",
        "failed",
        "exit",
        "endpoints_frozen",
        "captures",
        "source_cleanup",
        "recipient_cleanup",
        "archive",
        "manifest",
        "physical_closure",
    ):
        binding = original_execution.get(name)
        if not isinstance(binding, dict):
            raise ValueError(f"original {name} binding changed")
        evidence[name] = physical(binding, rehash=True)
    failed = load(run / "FAILED.json")
    exited = load(parent / "exit.json")
    frozen = load(run / "recipient/ENDPOINTS-FROZEN.json")
    if (
        failed.get("error") != "parent must be an instance of adapter_class"
        or exited.get("returncode") != 1
        or frozen.get("dev_evaluation_observed") is not False
        or (run / "WORK-COMPLETE.json").exists()
        or (run / "result.json").exists()
        or (run / "recipient/result.json").exists()
        or (run / "recipient/evaluation").exists()
        or physical_receipt.get("original_protocol_sha256")
        != ORIGINAL_PROTOCOL_SHA256
        or physical_receipt.get("verdict")
        != "PASS_FAILED_RUN_ENDPOINT_AND_SOURCE_PHYSICAL_CLOSURE"
        or physical_receipt.get("schema")
        != "phi-granite-selected-layer-failed-run-physical-closure/v1"
        or physical_receipt.get("source_entries_verified") != 2112
        or physical_receipt.get("source_files_rehashed") != 64
        or physical_receipt.get("reused_train_files_statted") != 2048
        or physical_receipt.get("reused_train_content_rehashed") is not False
        or physical_receipt.get("endpoint_files_rehashed") != 2
        or physical_receipt.get("hashes_match") is not True
        or physical_receipt.get("pids_absent") is not True
        or physical_receipt.get("lock_released") is not True
        or physical_receipt.get("protected_pid") != PROTECTED_PID
        or physical_receipt.get("source_cleanup_strict_zero") is not True
        or physical_receipt.get("recipient_cleanup_strict_zero") is not True
    ):
        raise ValueError("original failed execution changed")
    exact_flags(physical_receipt, FLAGS, "original physical closure")
    return evidence


def _source_and_endpoints(
    parent: Path,
    protocol: Mapping[str, Any],
    physical_receipt: Mapping[str, Any],
    recipient: Mapping[str, Any],
    expected_dev: int,
    expected_entries: int = 2112,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    run = parent / "run-v1"
    before = load(run / "recipient/source-files-before.json")
    after = load(run / "recipient/source-files-after.json")
    if before != after or recipient.get("source_files_after") != after:
        raise ValueError("recovery source inventories differ")
    exact_flags(before, FLAGS, "source before")
    exact_flags(after, FLAGS, "source after")
    records = before.get("files")
    physical_records = physical_receipt.get("source_records")
    if (
        not isinstance(records, list)
        or len(records) != expected_entries
        or not isinstance(physical_records, list)
        or len(physical_records) != expected_entries
    ):
        raise ValueError("recovery source inventory changed")
    accepted = {
        (row["path"], row["bytes"], row["sha256"]): row for row in physical_records
    }
    fresh = load(Path(protocol["original_execution"]["captures"]["path"]))
    if not isinstance(fresh, dict) or len(fresh) != expected_dev:
        raise ValueError("original DEV capture inventory changed")
    observations = []
    seen = set()
    for row in records:
        binding = row.get("file") if isinstance(row, dict) else None
        if not isinstance(binding, dict) or set(binding) != {"path", "bytes", "sha256"}:
            raise ValueError("recovery source binding changed")
        key = (binding["path"], binding["bytes"], binding["sha256"])
        if key in seen or key not in accepted:
            raise ValueError("recovery source binding is foreign or duplicated")
        seen.add(key)
        if row.get("case_id") in fresh:
            current = physical(binding, rehash=False)
            prior = accepted[key]
            if any(current[field] != prior[field] for field in ("device", "inode", "mtime_ns")):
                raise ValueError("DEV capture changed after original physical closure")
            observations.append(current)
    if len(seen) != expected_entries or len(observations) != expected_dev:
        raise ValueError("recovery source partition changed")
    endpoint_observations = {}
    physical_endpoints = physical_receipt.get("endpoints")
    recipient_endpoints = recipient.get("training_endpoints")
    if (
        not isinstance(physical_endpoints, dict)
        or set(physical_endpoints) != set(LABELS)
        or not isinstance(recipient_endpoints, dict)
        or set(recipient_endpoints) != set(LABELS)
    ):
        raise ValueError("recovery endpoint inventory changed")
    for label in LABELS:
        endpoint = recipient_endpoints[label]
        checkpoint = endpoint["checkpoint"]
        original = physical_endpoints[label]
        if any(checkpoint.get(key) != original.get(key) for key in ("path", "bytes", "sha256")):
            raise ValueError("recovery endpoint binding changed")
        endpoint_observations[label] = physical(checkpoint, rehash=True)
    return observations, endpoint_observations


def verify_remote(
    spec: Mapping[str, Any],
    *,
    gpu_query: Callable[[], list[dict[str, Any]]] = default_gpu_query,
    proc_root: Path = Path("/proc"),
) -> dict[str, Any]:
    root = Path(str(spec["remote_root"]))
    original = Path(str(spec["original_root"]))
    parent = root / "attempt-v1/h100"
    installed = _installed(root, int(spec.get("installed_files", 20)))
    protocol = load(root / "code-v1/protocol-h100-v1.json")
    exact_flags(protocol, FLAGS, "protocol")
    terminal = _terminal(parent, protocol)
    if (proc_root / str(terminal["pid"])).exists() or (
        proc_root / str(terminal["monitor_pid"])
    ).exists():
        raise ValueError("recovery process is still alive")
    physical_path = root / "code-v1/original-physical-closure-v1.json"
    if sha(physical_path) != ORIGINAL_PHYSICAL_SHA256:
        raise ValueError("original physical closure changed")
    physical_receipt = load(physical_path)
    original_evidence = _original_failure(original, protocol, physical_receipt)
    dev, endpoints = _source_and_endpoints(
        parent, protocol, physical_receipt, terminal["recipient"], 64
    )
    before_model = load(parent / "run-v1/recipient/parameter-before.json")
    after_model = load(parent / "run-v1/recipient/parameter-after.json")
    native_binding = protocol.get("native_domain_reference")
    if not isinstance(native_binding, dict):
        raise ValueError("native-domain reference binding changed")
    physical(native_binding, rehash=True)
    native = load(Path(native_binding["path"]))["model_manifest"]
    if before_model != native or after_model != native:
        raise ValueError("recovery native model changed")
    strict_zero(parent / "run-v1/recipient/cleanup.json")
    gpu_rows = gpu_query()
    selected = [row for row in gpu_rows if row.get("gpu_uuid") == GPU_UUID]
    if PROTECTED_PID not in [row.get("pid") for row in selected] or not (
        proc_root / str(PROTECTED_PID)
    ).exists():
        raise ValueError("protected service changed")
    lock_path = Path(protocol["lock"]["path"])
    with lock_path.open("r+") as lock:
        identity = os.fstat(lock.fileno())
        if (identity.st_dev, identity.st_ino) != (LOCK_DEVICE, LOCK_INODE):
            raise ValueError("original lock identity changed")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return {
        "schema": "phi-granite-selected-layer-eval-recovery-physical-completion/v1",
        "verdict": "PASS_EVALUATION_RECOVERY_PHYSICAL_AND_LIFECYCLE_CLOSURE",
        "protocol_sha256": PROTOCOL_SHA256,
        "original_protocol_sha256": ORIGINAL_PROTOCOL_SHA256,
        "original_physical_closure_sha256": ORIGINAL_PHYSICAL_SHA256,
        "installed_files_verified": len(installed),
        "terminal": terminal["bindings"],
        "original_failure_preserved": True,
        "original_failure_bindings": original_evidence,
        "source_entries_bound": 2112,
        "dev_files_statted": len(dev),
        "dev_files_rehashed": 0,
        "reused_train_files_scanned": 0,
        "source_content_rehash_performed": False,
        "endpoint_files_rehashed": 2,
        "endpoints": endpoints,
        "task_pids_absent": True,
        "lock_released": True,
        "protected_pid": PROTECTED_PID,
        "protected_pid_present": True,
        "gpu_owners_observed": selected,
        "recipient_cleanup_strict_zero": True,
        "unix": time.time(),
        **RECOVERY_FLAGS,
    }


def command(spec: Mapping[str, Any]) -> list[str]:
    source = Path(__file__).read_text()
    script = (
        "ns={'__name__':'recovery_physical_closure'};"
        f"exec({source!r},ns);"
        "print(ns['json'].dumps(ns['verify_remote'](ns['json'].loads(__import__('sys').argv[1]))))"
    )
    remote = [
        "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
        "-c",
        script,
        json.dumps(dict(spec), sort_keys=True),
    ]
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
    local_root = Path(__file__).resolve().parent
    for name, expected in (
        ("protocol-h100-v1.json", PROTOCOL_SHA256),
        ("upload-manifest-v1.json", MANIFEST_SHA256),
        ("code-config-data-v1.tar.gz", ARCHIVE_SHA256),
        ("original-physical-closure-v1.json", ORIGINAL_PHYSICAL_SHA256),
    ):
        if sha(local_root / name) != expected:
            raise ValueError(f"local frozen recovery input changed: {name}")
    spec = {
        "remote_root": str(REMOTE_ROOT),
        "original_root": str(ORIGINAL_ROOT),
        "installed_files": 20,
    }
    reply = subprocess.run(
        command(spec), capture_output=True, text=True, timeout=1300, check=True
    )
    result = json.loads(reply.stdout)
    result["verifier_sha256"] = sha(Path(__file__))
    publish(args.output, result)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": sha(args.output),
                "verdict": result["verdict"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
