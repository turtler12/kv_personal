"""Read-only physical completion verifier for the two frozen selected-layer studies."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Callable, Mapping

SPECS = {
    "gh200": {
        "host": "192.222.52.59",
        "protocol_sha256": "703f4a14e62a31b0e869287e8b904e07577230bf06ce1f36af11a356c2598262",
        "manifest_sha256": "1eeb1101118116147a72e5a813a0a32425fdd6aea570056ac8ed8c37861d42d0",
        "archive_sha256": "3dbd0dc771d4516091aa5c38b61ca60fd89bf78b39f5877d71f9857162bf8e34",
        "local_bundle": "qwen-phi-selected-layer-comparison-v1/candidate-v5",
        "remote_root": "/home/ubuntu/model-mesh-20260926/qwen-phi-selected-layer-comparison-v1-preflight-retry-v1",
        "output_parent": "/home/ubuntu/model-mesh-20260926/qwen-phi-selected-layer-comparison-v1-preflight-retry-v1/attempt-v1/gh200",
        "protocol_name": "protocol-gh200-v1.json",
        "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
        "protected_pid": 25085,
        "lock_device": 64769,
        "lock_inode": 19190451,
        "result_schema": "qwen-phi-selected-layer-comparison-result/v1",
        "endpoint_schema": "qwen-phi-selected-layer-adapter/v1",
    },
    "h100": {
        "host": "192.222.52.111",
        "protocol_sha256": "897c966857d85f10e0a8ac278258f700593d177dc953f3e81134fb577ee4b432",
        "manifest_sha256": "6ed187ddb104bd95e64e9647a325efe7322b9e7bac3cafd197bee1bbe714a9d0",
        "archive_sha256": "64254a8f9a629ff50d70a6963097516e41cd89dee5bbde6f856f7126cf838280",
        "local_bundle": "phi-granite-selected-layer-comparison-v1/admission-retry-v1",
        "remote_root": "/home/ubuntu/model-mesh-20260926/phi-granite-selected-layer-comparison-v1-admission-retry-v1",
        "output_parent": "/home/ubuntu/model-mesh-20260926/phi-granite-selected-layer-comparison-v1-admission-retry-v1/attempt-v1/h100",
        "protocol_name": "protocol-h100-v1.json",
        "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
        "protected_pid": 68068,
        "lock_device": 64769,
        "lock_inode": 30718008,
        "result_schema": "phi-granite-selected-layer-comparison-result/v1",
        "endpoint_schema": "phi-granite-selected-layer-adapter/v1",
    },
}
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> Any:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"missing regular evidence: {path}")
    return json.loads(path.read_text())


def exact_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError(f"{label} publication flags changed")


def cleanup(path: Path) -> None:
    if load(path) != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
        raise ValueError(f"strict-zero cleanup changed: {path}")


def validate_local_bundle(spec: Mapping[str, Any], results: Path) -> dict[str, Any]:
    root = results / str(spec["local_bundle"])
    paths = {
        "protocol": root / str(spec["protocol_name"]),
        "manifest": root / "upload-manifest-v1.json",
        "archive": root / "code-config-data-v1.tar.gz",
    }
    for key, path in paths.items():
        if sha(path) != spec[f"{key}_sha256"]:
            raise ValueError(f"frozen local {key} hash changed")
    return {
        key: {
            "path": str(path.resolve()),
            "bytes": path.stat().st_size,
            "sha256": sha(path),
        }
        for key, path in paths.items()
    }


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


def verify_remote(
    spec: Mapping[str, Any],
    *,
    gpu_query: Callable[[], list[dict[str, Any]]] = default_gpu_query,
    proc_root: Path = Path("/proc"),
) -> dict[str, Any]:
    remote = Path(str(spec["remote_root"]))
    parent = Path(str(spec["output_parent"]))
    run = parent / "run-v1"
    code = remote / "code-v1"
    protocol_path = code / str(spec["protocol_name"])
    manifest_path, archive_path = (
        remote / "upload-manifest-v1.json",
        remote / "code-config-data-v1.tar.gz",
    )
    if (
        sha(protocol_path) != spec["protocol_sha256"]
        or sha(manifest_path) != spec["manifest_sha256"]
        or sha(archive_path) != spec["archive_sha256"]
    ):
        raise ValueError("installed bundle hash changed")
    protocol, manifest = load(protocol_path), load(manifest_path)
    if (
        protocol.get("output_root") != str(parent)
        or manifest.get("remote_directory") != str(code)
        or manifest.get("contains_tensors") is not False
    ):
        raise ValueError("installed bundle scope changed")
    exact_flags(protocol, "protocol")
    exact_flags(manifest, "manifest")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("installed file inventory changed")
    installed = {}
    for name, record in files.items():
        path = code / name
        if (
            not isinstance(record, dict)
            or set(record) != {"path", "bytes", "sha256"}
            or record["path"] != str(path)
            or path.stat().st_size != record["bytes"]
            or sha(path) != record["sha256"]
        ):
            raise ValueError(f"installed code binding changed: {name}")
        installed[name] = record["sha256"]

    for marker in (
        "FAILED.json",
        "stage-error.json",
        "source/stage-error.json",
        "recipient/stage-error.json",
        "recipient/primary-error.json",
        "recipient/cleanup-error.json",
    ):
        if (run / marker).exists():
            raise ValueError(f"failure marker present: {marker}")
    result_path = run / "result.json"
    result, work, started = (
        load(result_path),
        load(run / "WORK-COMPLETE.json"),
        load(run / "RUN.json"),
    )
    recipient_result = load(run / "recipient/result.json")
    launch, monitor, exited = (
        load(parent / "launch.json"),
        load(parent / "monitor-launch.json"),
        load(parent / "exit.json"),
    )
    for label, value in (
        ("result", result),
        ("work", work),
        ("RUN", started),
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
        or launch.get("pid") != pid
        or work.get("pid") != pid
        or exited.get("pid") != pid
        or monitor.get("monitor_pid") != monitor_pid
        or not isinstance(monitor_pid, int)
        or isinstance(monitor_pid, bool)
        or started.get("protocol_sha256") != spec["protocol_sha256"]
        or work.get("protocol_sha256") != spec["protocol_sha256"]
        or result.get("protocol_sha256") != spec["protocol_sha256"]
        or work.get("result_sha256") != sha(result_path)
        or result != {**recipient_result, "protocol_sha256": spec["protocol_sha256"]}
        or exited.get("returncode") != 0
        or exited.get("timed_out") is not False
        or exited.get("signals_received") != []
        or exited.get("error") is not None
    ):
        raise ValueError("terminal lifecycle changed")
    if (proc_root / str(pid)).exists() or (proc_root / str(monitor_pid)).exists():
        raise ValueError("task process is still alive")

    gpu_rows = gpu_query()
    selected = [row for row in gpu_rows if row.get("gpu_uuid") == spec["gpu_uuid"]]
    if (
        spec["protected_pid"] not in [row.get("pid") for row in selected]
        or not (proc_root / str(spec["protected_pid"])).exists()
    ):
        raise ValueError("protected service changed")
    lock_path = Path(protocol["lock"]["path"])
    lock = lock_path.open("r+")
    try:
        stat = os.fstat(lock.fileno())
        if (stat.st_dev, stat.st_ino) != (spec["lock_device"], spec["lock_inode"]):
            raise ValueError("original lock identity changed")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    finally:
        lock.close()

    before, after = (
        load(run / "recipient/source-files-before.json"),
        load(run / "recipient/source-files-after.json"),
    )
    if (
        before != after
        or result.get("source_files_after") != after
        or before.get("source_files_unchanged") is not True
    ):
        raise ValueError("source inventories differ")
    exact_flags(before, "source before")
    exact_flags(after, "source after")
    records = before.get("files")
    if (
        not isinstance(records, list)
        or len(records) != 2112
        or len(before.get("case_ids", [])) != 2112
    ):
        raise ValueError("source inventory count changed")
    capture_index = load(Path(protocol["training_capture_index"]["path"]))
    capture_index = capture_index.get("captures", capture_index)
    if not isinstance(capture_index, dict) or len(capture_index) != 2048:
        raise ValueError("reused TRAIN capture index changed")
    reused_ids = set(capture_index)
    seen, fresh_hashes, reused_records = set(), [], 0
    for record in records:
        binding = record.get("file") if isinstance(record, dict) else None
        if not isinstance(binding, dict) or set(binding) != {"path", "bytes", "sha256"}:
            raise ValueError("source binding changed")
        path = Path(binding["path"])
        if (
            str(path) in seen
            or path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != binding["bytes"]
        ):
            raise ValueError("physical source capture changed")
        seen.add(str(path))
        if record.get("case_id") in reused_ids:
            if capture_index[record["case_id"]].get("file") != binding:
                raise ValueError("reused TRAIN capture binding changed")
            reused_records += 1
        else:
            if sha(path) != binding["sha256"]:
                raise ValueError("new DEV capture changed")
            fresh_hashes.append(binding["sha256"])
    if reused_records != 2048 or len(fresh_hashes) != 64:
        raise ValueError("reused/fresh physical source partition changed")

    source_before, source_after = (
        load(run / "source/parameter-before.json"),
        load(run / "source/parameter-after.json"),
    )
    if source_before != source_after:
        raise ValueError("source model changed")
    target_before, target_after = (
        load(run / "recipient/parameter-before.json"),
        load(run / "recipient/parameter-after.json"),
    )
    if target_before != target_after:
        raise ValueError("recipient model changed")
    endpoints = result.get("training_endpoints")
    candidates = protocol.get("evaluation_candidates")
    if (
        result.get("schema") != spec["result_schema"]
        or not isinstance(candidates, list)
        or len(candidates) != 2
        or not isinstance(endpoints, dict)
        or list(endpoints) != candidates
    ):
        raise ValueError("endpoint inventory changed")
    checkpoint_hashes = {}
    for label, endpoint in endpoints.items():
        checkpoint = endpoint.get("checkpoint") if isinstance(endpoint, dict) else None
        if (
            not isinstance(endpoint, dict)
            or endpoint.get("schema") != spec["endpoint_schema"]
            or endpoint.get("arm") != label
            or endpoint.get("step") != 2048
            or not isinstance(checkpoint, dict)
            or set(checkpoint) != {"path", "bytes", "sha256"}
        ):
            raise ValueError("endpoint binding changed")
        path = Path(checkpoint["path"])
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != checkpoint["bytes"]
            or sha(path) != checkpoint["sha256"]
        ):
            raise ValueError("physical endpoint changed")
        checkpoint_hashes[label] = checkpoint["sha256"]
        arm = run / "recipient/training" / label
        if (
            load(arm / "model-before.json") != target_before
            or load(arm / "model-after.json") != target_before
        ):
            raise ValueError("training recipient model changed")
        cleanup(arm / "cleanup.json")
    cleanup(run / "source/cleanup.json")
    cleanup(run / "recipient/cleanup.json")
    return {
        "schema": "selected-layer-physical-completion/v1",
        "worker": spec.get("worker"),
        "protocol_sha256": spec["protocol_sha256"],
        "manifest_sha256": spec["manifest_sha256"],
        "archive_sha256": spec["archive_sha256"],
        "installed_files": len(installed),
        "new_dev_files_rehashed": len(fresh_hashes),
        "reused_train_records_stat_checked": reused_records,
        "reused_train_content_bound_by_before_after_inventory": True,
        "new_dev_inventory_sha256": hashlib.sha256(
            json.dumps(fresh_hashes, separators=(",", ":")).encode()
        ).hexdigest(),
        "endpoint_sha256": checkpoint_hashes,
        "task_pids_absent": True,
        "original_lock_free": True,
        "protected_pid": spec["protected_pid"],
        "selected_gpu_processes": selected,
        "contains_tensors": False,
        **FLAGS,
    }


def remote_command(spec: Mapping[str, Any]) -> list[str]:
    source = Path(__file__).read_text()
    payload = json.dumps({**spec, "worker": spec.get("worker")})
    code = (
        f"namespace={{'__name__':'selected_layer_completion_remote'}};exec({source!r},namespace);"
        "print(namespace['json'].dumps(namespace['verify_remote'](namespace['json'].loads("
        "__import__('sys').argv[1])),sort_keys=True))"
    )
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=8",
        "-o",
        "ServerAliveInterval=20",
        "-o",
        "ServerAliveCountMax=6",
        f"ubuntu@{spec['host']}",
        "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
        "-c",
        code,
        payload,
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=sorted(SPECS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = {**SPECS[args.worker], "worker": args.worker}
    results = Path(__file__).resolve().parents[1]
    local = validate_local_bundle(spec, results)
    completed = subprocess.run(
        remote_command(spec), capture_output=True, text=True, timeout=1300, check=True
    )
    remote = json.loads(completed.stdout)
    receipt = {
        "schema": "selected-layer-completion-receipt/v1",
        "worker": args.worker,
        "local_bundle": local,
        "remote": remote,
        **FLAGS,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(
        json.dumps(
            {"output": str(args.output), "sha256": sha(args.output)}, sort_keys=True
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
