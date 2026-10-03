"""Read-only physical and lifecycle closure for a latent-bottleneck probe run."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Callable, Mapping


FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
ROOT_PREFIX = "/home/ubuntu/model-mesh-20260926/qwen-phi-latent-bottleneck-probe-v1"
SCHEMA = "qwen-phi-latent-bottleneck-probe-physical-completion/v1"


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def load(path: Path) -> Any:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing regular evidence: {path}")
    return json.loads(path.read_text())


def bind(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError(f"{label} publication flags changed")


def atomic_publish(path: Path, value: Mapping[str, Any]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def default_gpu_query() -> list[dict[str, Any]]:
    command = [
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,used_memory",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(
        command, check=True, capture_output=True, text=True, timeout=10
    )
    rows = []
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        gpu_uuid, pid, memory = (part.strip() for part in line.split(","))
        rows.append({"gpu_uuid": gpu_uuid, "pid": int(pid), "memory_mib": int(memory)})
    return rows


def validate_root(root: Path) -> None:
    text = str(root.resolve())
    if not (text == ROOT_PREFIX or text.startswith(f"{ROOT_PREFIX}-")):
        raise ValueError("remote root is outside the frozen study namespace")


def installed(
    root: Path,
    protocol_sha: str,
    archive_sha: str,
    manifest_sha: str,
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    code = root / "code-v1"
    protocol_path = code / "protocol-gh200-v1.json"
    archive_path = root / "code-config-data-v1.tar.gz"
    manifest_path = root / "upload-manifest-v1.json"
    if (
        sha256(protocol_path) != protocol_sha
        or sha256(archive_path) != archive_sha
        or sha256(manifest_path) != manifest_sha
    ):
        raise ValueError("installed protocol/archive/manifest digest changed")
    protocol, manifest = load(protocol_path), load(manifest_path)
    if protocol.get("schema") != "qwen-phi-latent-bottleneck-probe-protocol/v1":
        raise ValueError("installed protocol schema changed")
    if (
        manifest.get("schema")
        != "qwen-phi-latent-bottleneck-probe-cublas-retry-upload/v1"
    ):
        raise ValueError("installed manifest schema changed")
    files = manifest.get("files")
    if not isinstance(files, dict) or len(files) != 15:
        raise ValueError("installed file inventory changed")
    if (
        manifest.get("protocol", {}).get("sha256") != protocol_sha
        or manifest.get("archive", {}).get("sha256") != archive_sha
    ):
        raise ValueError("installed manifest bindings changed")
    for name, record in files.items():
        path = code / name
        if (
            set(record) != {"path", "bytes", "sha256"}
            or Path(record["path"]).name != name
        ):
            raise ValueError("installed file binding changed")
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != record["bytes"]
            or sha256(path) != record["sha256"]
        ):
            raise ValueError(f"installed file changed: {name}")
    return protocol, manifest


def lifecycle(
    root: Path, protocol: Mapping[str, Any], protocol_sha: str, proc_root: Path
) -> tuple[Path, int, int]:
    run = Path(str(protocol["output_root"])) / "run-v1"
    parent = run.parent
    for marker in (run / "FAILED.json", parent / "dispatch-failed.json"):
        if marker.exists():
            raise ValueError(f"failure marker present: {marker}")
    result_path, cleanup_path = run / "result.json", run / "cleanup.json"
    result, started, work, cleanup = (
        load(path)
        for path in (
            result_path,
            run / "RUN.json",
            run / "WORK-COMPLETE.json",
            cleanup_path,
        )
    )
    dispatch, monitor, launch, exited = (
        load(parent / name)
        for name in ("dispatch.json", "monitor-launch.json", "launch.json", "exit.json")
    )
    for label, value in (
        ("result", result),
        ("RUN", started),
        ("WORK", work),
        ("dispatch", dispatch),
        ("monitor", monitor),
        ("launch", launch),
        ("exit", exited),
    ):
        false_flags(value, label)
    if any(
        value.get("protocol_sha256") != protocol_sha
        for value in (result, started, work, dispatch)
    ):
        raise ValueError("terminal protocol link changed")
    pid, monitor_pid = started.get("pid"), launch.get("monitor_pid")
    if (
        type(pid) is not int
        or type(monitor_pid) is not int
        or pid <= 0
        or monitor_pid <= 0
    ):
        raise ValueError("terminal PID schema changed")
    if (
        launch.get("pid") != pid
        or exited.get("pid") != pid
        or monitor.get("monitor_pid") != monitor_pid
    ):
        raise ValueError("terminal PID link changed")
    if (proc_root / str(pid)).exists() or (proc_root / str(monitor_pid)).exists():
        raise ValueError("owned task PID remains alive")
    if (
        exited.get("returncode") != 0
        or exited.get("timed_out") is not False
        or exited.get("signals_received") != []
        or exited.get("error") is not None
    ):
        raise ValueError("outer completion changed")
    if (
        work.get("result") != bind(result_path)
        or work.get("cleanup") != bind(cleanup_path)
        or work.get("exit_status") != 0
    ):
        raise ValueError("WORK binding changed")
    if cleanup != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
        raise ValueError("strict-zero cleanup changed")
    return run, pid, monitor_pid


def historical_inputs(
    protocol: Mapping[str, Any],
    resolver: Callable[[str], Path],
) -> dict[str, Any]:
    records = protocol["inputs"]
    manifest = load(resolver(records["sample_manifest"]["path"]))
    closure = load(resolver(records["sample_physical_completion_v1"]["path"]))
    acceptance = load(resolver(records["sample_independent_acceptance_v1"]["path"]))
    for key in (
        "sample_manifest",
        "sample_physical_completion_v1",
        "sample_independent_acceptance_v1",
    ):
        path = resolver(records[key]["path"])
        if (
            path.stat().st_size != records[key]["bytes"]
            or sha256(path) != records[key]["sha256"]
        ):
            raise ValueError(f"bound prior input changed: {key}")
    if (
        closure.get("schema") != "multisource-physical-completion/v1"
        or closure.get("verdict") != "PASS_PHYSICAL_AND_LIFECYCLE_CLOSURE"
    ):
        raise ValueError("accepted sample physical closure changed")
    if manifest.get("schema") != "qwen-phi-multisource-samples/v1":
        raise ValueError("accepted sample manifest changed")
    false_flags(manifest, "sample manifest")
    if (
        acceptance.get("schema")
        != "qwen-phi-multisource-probe-independent-acceptance/v1"
        or acceptance.get("protocol_sha256") != closure.get("protocol_sha256")
        or acceptance.get("result_sha256") != closure.get("result_sha256")
        or acceptance.get("physical_completion_sha256")
        != records["sample_physical_completion_v1"]["sha256"]
        or acceptance.get("verdict") != "ACCEPT_COMPLETE_SUPPORTED_DIAGNOSTIC"
    ):
        raise ValueError("sample acceptance link changed")
    false_flags(acceptance, "sample independent acceptance")
    rows, physical = manifest.get("rows"), closure.get("samples")
    if (
        not isinstance(rows, list)
        or not isinstance(physical, list)
        or len(rows) != len(physical)
        or len(rows) != 128
    ):
        raise ValueError("historical sample inventory changed")
    by_case = {row["case_id"]: row for row in physical}
    if len(by_case) != 128:
        raise ValueError("historical physical sample IDs changed")
    total = 0
    for row in rows:
        expected = by_case.get(row.get("case_id"))
        sample = row.get("sample")
        if (
            expected is None
            or not isinstance(sample, dict)
            or not isinstance(row.get("positions"), list)
            or len(row["positions"]) != 128
            or not isinstance(row.get("probe_positions"), list)
            or len(row["probe_positions"]) != 8
            or sample.get("sha256") != expected.get("sha256")
            or sample.get("bytes") != expected.get("bytes")
        ):
            raise ValueError("historical sample binding changed")
        path = resolver(sample["path"])
        stat = path.stat(follow_symlinks=False)
        if (
            path.is_symlink()
            or not path.is_file()
            or (stat.st_size, stat.st_dev, stat.st_ino, stat.st_mtime_ns)
            != (
                expected["bytes"],
                expected["device"],
                expected["inode"],
                expected["mtime_ns"],
            )
        ):
            raise ValueError("historical sample physical identity changed")
        total += stat.st_size
    return {
        "files_statted": 128,
        "files_rehashed": 0,
        "bytes_statted": total,
        "accepted_closure": records["sample_physical_completion_v1"],
    }


def endpoint(
    protocol: Mapping[str, Any], resolver: Callable[[str], Path]
) -> dict[str, Any]:
    endpoint_binding = protocol["inputs"]["endpoint_record"]
    endpoint_path = resolver(endpoint_binding["path"])
    if (
        endpoint_path.stat().st_size != endpoint_binding["bytes"]
        or sha256(endpoint_path) != endpoint_binding["sha256"]
    ):
        raise ValueError("endpoint metadata changed")
    record = load(endpoint_path)
    checkpoint = record.get("checkpoint")
    if not isinstance(checkpoint, dict) or set(checkpoint) != {
        "path",
        "bytes",
        "sha256",
    }:
        raise ValueError("endpoint checkpoint binding changed")
    checkpoint_path = resolver(checkpoint["path"])
    if (
        checkpoint_path.is_symlink()
        or checkpoint_path.stat().st_size != checkpoint["bytes"]
        or sha256(checkpoint_path) != checkpoint["sha256"]
    ):
        raise ValueError("endpoint checkpoint changed")
    receiver_record = protocol["inputs"]["receiver_physical_completion_v3"]
    receiver_path = resolver(receiver_record["path"])
    if (
        receiver_path.stat().st_size != receiver_record["bytes"]
        or sha256(receiver_path) != receiver_record["sha256"]
    ):
        raise ValueError("receiver physical closure changed")
    receiver = load(receiver_path)
    physical = (
        receiver.get("frozen_evidence", {}).get("endpoints", {}).get("multisource")
    )
    if (
        not isinstance(physical, dict)
        or any(physical.get(key) != checkpoint[key] for key in ("bytes", "sha256"))
        or physical.get("rehashed") is not True
    ):
        raise ValueError("endpoint prior physical closure changed")
    stat = checkpoint_path.stat()
    for key, actual in (
        ("device", stat.st_dev),
        ("inode", stat.st_ino),
        ("mtime_ns", stat.st_mtime_ns),
    ):
        if physical.get(key) != actual:
            raise ValueError("endpoint physical identity changed")
    return {
        **checkpoint,
        "rehashed": True,
        "device": stat.st_dev,
        "inode": stat.st_ino,
        "mtime_ns": stat.st_mtime_ns,
    }


def verify(
    root: Path,
    protocol_sha: str,
    archive_sha: str,
    manifest_sha: str,
    *,
    proc_root: Path = Path("/proc"),
    resolver: Callable[[str], Path] = lambda value: Path(value),
    gpu_query: Callable[[], list[dict[str, Any]]] = default_gpu_query,
) -> dict[str, Any]:
    validate_root(root)
    protocol, manifest = installed(root, protocol_sha, archive_sha, manifest_sha)
    run, pid, monitor_pid = lifecycle(root, protocol, protocol_sha, proc_root)
    endpoint_evidence = endpoint(protocol, resolver)
    sample_evidence = historical_inputs(protocol, resolver)
    lock = Path(str(protocol["lock"]["path"]))
    stat = lock.stat()
    if (stat.st_dev, stat.st_ino) != (
        protocol["lock"]["device"],
        protocol["lock"]["inode"],
    ):
        raise ValueError("persistent lock identity changed")
    with lock.open("rb") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    owners = gpu_query()
    protected = protocol["cuda"]["protected_pid"]
    if not any(
        row.get("pid") == protected
        and row.get("gpu_uuid") == protocol["cuda"]["gpu_uuid"]
        for row in owners
    ):
        raise ValueError("protected service is absent")
    result = load(run / "result.json")
    return {
        "schema": SCHEMA,
        "verdict": "PASS_PHYSICAL_AND_LIFECYCLE_CLOSURE",
        "protocol_sha256": protocol_sha,
        "archive_sha256": archive_sha,
        "manifest_sha256": manifest_sha,
        "installed_files_verified": len(manifest["files"]),
        "result": bind(run / "result.json"),
        "owned_pids_absent": [pid, monitor_pid],
        "persistent_lock_available": True,
        "protected_pid": protected,
        "protected_pid_present": True,
        "gpu_owners_observed": owners,
        "strict_zero_cleanup": True,
        "training_performed": result.get("training_performed"),
        "model_loaded": result.get("model_loaded"),
        "endpoint": endpoint_evidence,
        "historical_samples": sample_evidence,
        "new_metadata_rehashed": [
            bind(run / name)
            for name in ("result.json", "cleanup.json", "WORK-COMPLETE.json")
        ],
        **FLAGS,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--remote-root", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    value = verify(
        arguments.remote_root,
        arguments.protocol_sha256,
        arguments.archive_sha256,
        arguments.manifest_sha256,
    )
    if value["training_performed"] is not False or value["model_loaded"] is not False:
        raise ValueError("probe unexpectedly trained or loaded a model")
    atomic_publish(arguments.output, value)
    print(
        json.dumps(
            {"output": str(arguments.output), "verdict": value["verdict"]},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
