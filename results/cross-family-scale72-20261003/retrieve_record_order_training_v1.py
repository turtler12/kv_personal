"""Retrieve completed record-order training metadata; never transfer tensors or data."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import subprocess
import time
from typing import Any


HERE = Path(__file__).resolve().parent
REMOTE_ROOT = "/home/ubuntu/cross-family-scale72-20261003"
HOST = "ubuntu@209.20.157.40"
CANDIDATE = "record-order-v1"
TRAIN_SOURCE_SHA256 = "fc3d560b98b8cb164fdb7e1865c4cf3fe5f14d6267126e51b5d76a7f8bf5ef66"
TRAIN_CONFIG_SHA256 = "c1a468265c3c8241c66c8b15676d3512546bb05ba31b5f5ccf584ea9abc260c5"
TRAIN_ARTIFACTS = {
    "events_sha256": f"{CANDIDATE}/train/events.jsonl",
    "coverage_sha256": f"{CANDIDATE}/train/coverage.json",
    "models_sha256": f"{CANDIDATE}/train/models.json",
    "training_policy_sha256": f"{CANDIDATE}/train/training-policy.json",
    "state_proof_sha256": f"{CANDIDATE}/train/state-proof.json",
}
TRAIN_RECEIPTS = {
    f"{CANDIDATE}-supervisor.json", f"{CANDIDATE}-train-exit.json",
    f"{CANDIDATE}-smoke-exit.json", f"{CANDIDATE}-prepare-exit.json",
    f"prepare-{CANDIDATE}-supervisor.json", f"audit-{CANDIDATE}-supervisor.json",
}
TRAIN_FILES = set(TRAIN_ARTIFACTS.values()) | TRAIN_RECEIPTS | {f"{CANDIDATE}/train/DONE.json"}


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def safe_path(root: Path, relative: str) -> Path:
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError("unsafe transfer path")
    path = root.resolve() / relative_path
    if path.resolve() != path or not path.is_relative_to(root.resolve()):
        raise ValueError("symlink or escaping transfer path")
    return path


def read_json(root: Path, relative: str) -> Any:
    return json.loads(safe_path(root, relative).read_bytes())


def file_hash(root: Path, relative: str) -> str:
    return digest(safe_path(root, relative).read_bytes())


def bundle_files(root: Path, relatives: set[str]) -> dict[str, dict[str, Any]]:
    files = {}
    for relative in sorted(relatives):
        raw = safe_path(root, relative).read_bytes()
        files[relative] = {"sha256": digest(raw), "bytes": len(raw),
                           "base64": base64.b64encode(raw).decode("ascii")}
    return files


def collect_training(root: Path) -> dict[str, Any]:
    supervisor_name, done_name = f"{CANDIDATE}-supervisor.json", f"{CANDIDATE}/train/DONE.json"
    supervisor = (read_json(root, supervisor_name)
                  if safe_path(root, supervisor_name).is_file() else {})
    result: dict[str, Any] = {"kind": "training", "complete": False, "time": time.time(),
                              "remote_root": str(root), "supervisor": supervisor, "files": {}}
    if (supervisor.get("status") != "training_complete_evaluation_pending"
            or not safe_path(root, done_name).is_file()):
        return result
    anchors = {name: file_hash(root, name) for name in (supervisor_name, done_name)}
    if file_hash(root, f"{CANDIDATE}/config.json") != TRAIN_CONFIG_SHA256:
        raise ValueError("frozen training config differs")
    done = read_json(root, done_name)
    completed = supervisor.get("completed", [])
    if (supervisor.get("candidate") != CANDIDATE or supervisor.get("phase") != "gpu"
            or supervisor.get("source_version") != "record-order-src-v1"
            or supervisor.get("source_manifest_sha256") != TRAIN_SOURCE_SHA256
            or done.get("schema_version") != "scale72-record-order/v1"
            or done.get("updates") != 128 or done.get("captures_persisted") is not False
            or done.get("development_or_final_evaluated") is not False
            or [row.get("stage") for row in completed] != ["smoke", "train"]):
        raise ValueError("training completion identity differs")
    for stage, record in zip(("smoke", "train"), completed, strict=True):
        if (type(record.get("exit_code")) is not int or record["exit_code"] != 0
                or record != read_json(root, f"{CANDIDATE}-{stage}-exit.json")
                or record.get("done_sha256") != file_hash(root, f"{CANDIDATE}/{stage}/DONE.json")):
            raise ValueError("training terminal stage/exit binding differs")
    for prefix, stage, hash_field, artifact in (
        ("prepare-", "prepare", "done_sha256", f"{CANDIDATE}/prepare/DONE.json"),
        ("audit-", "independent_preparation", "audit_sha256", f"{CANDIDATE}/prepare/independent-audit.json"),
    ):
        receipt = read_json(root, f"{prefix}{CANDIDATE}-supervisor.json")
        records = receipt.get("completed", [])
        if (receipt.get("status") != "complete" or len(records) != 1
                or receipt.get("candidate") != CANDIDATE
                or receipt.get("source_manifest_sha256") != TRAIN_SOURCE_SHA256
                or records[0].get("stage") != stage or type(records[0].get("exit_code")) is not int
                or records[0]["exit_code"] != 0 or records[0].get(hash_field) != file_hash(root, artifact)
                or (stage == "prepare" and records[0] != read_json(root, f"{CANDIDATE}-prepare-exit.json"))):
            raise ValueError("preparation terminal receipt differs")
    if any(done.get(field) != file_hash(root, relative) for field, relative in TRAIN_ARTIFACTS.items()):
        raise ValueError("completed training aggregate hash differs")
    events = [json.loads(line) for line in safe_path(root, TRAIN_ARTIFACTS["events_sha256"]).read_text().splitlines()]
    coverage = read_json(root, TRAIN_ARTIFACTS["coverage_sha256"])
    if ([row.get("step") for row in events] != list(range(1, 129))
            or [row.get("step") for row in coverage] != list(range(1, 129))):
        raise ValueError("training aggregate is incomplete")
    result["files"] = bundle_files(root, TRAIN_FILES)
    if (file_hash(root, f"{CANDIDATE}/config.json") != TRAIN_CONFIG_SHA256
            or any(result["files"][name]["sha256"] != done[field]
            for field, name in TRAIN_ARTIFACTS.items())
            or any(file_hash(root, name) != expected
                   or result["files"][name]["sha256"] != expected
                   for name, expected in anchors.items())):
        raise ValueError("training completion changed while collecting")
    result["complete"] = True
    return result


def hardware_status() -> dict[str, str]:
    result = {}
    for name, query in (("gpus", "--query-gpu=index,memory.used,utilization.gpu"),
                        ("compute", "--query-compute-apps=pid,gpu_uuid,process_name")):
        try:
            call = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=15, check=False)
            result[name] = call.stdout if call.returncode == 0 else call.stderr
        except (OSError, subprocess.TimeoutExpired) as error:
            result[name] = repr(error)
    return result


def remote_script(collector: str = "collect_training", extra_source: str = "") -> str:
    source = Path(__file__).read_text().split('\nif __name__ == "__main__":\n')[0]
    return (source + "\n" + extra_source + "\n"
            + f"result = {collector}(Path({REMOTE_ROOT!r}))\n"
            + "result['hardware'] = hardware_status()\nprint(json.dumps(result, allow_nan=False))\n")


def run_remote(script: str) -> dict[str, Any]:
    call = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=20",
         "-o", "ServerAliveCountMax=3", HOST, "python3", "-"],
        input=script, text=True, capture_output=True, timeout=90, check=False)
    if call.returncode:
        raise RuntimeError(call.stderr)
    return json.loads(call.stdout)


def install_bundle(result: dict[str, Any], evidence: Path, expected: set[str],
                   manifest_name: str, collector_path: Path) -> Path:
    files = result.get("files", {})
    if (result.get("complete") is not True or result.get("remote_root") != REMOTE_ROOT
            or result.get("kind") not in {"training", "development", "completed_cpu_audits"}
            or not isinstance(files, dict) or set(files) != expected):
        raise ValueError("transfer is incomplete or contains non-allowlisted files")
    decoded = {}
    for relative, item in files.items():
        raw = base64.b64decode(item["base64"], validate=True)
        if digest(raw) != item["sha256"] or len(raw) != item["bytes"]:
            raise ValueError("transfer hash/size differs")
        path = safe_path(evidence, relative)
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("preserve different existing evidence: " + relative)
        decoded[relative] = raw
    manifest = {
        "schema_version": "scale72-record-order-transfer-receipt/v1",
        "kind": result["kind"], "host": HOST, "remote_root": REMOTE_ROOT,
        "collector_sha256": digest(collector_path.read_bytes()),
        "transfer_utility_sha256": digest(Path(__file__).read_bytes()),
        "checkpoint_or_tensor_payloads_transferred": False,
        "private_training_arrays_transferred": False,
        "frozen_dataset_contents_transferred": False, "final_artifacts_transferred": False,
        "artifact_sha256": {name: digest(raw) for name, raw in sorted(decoded.items())},
        "artifact_bytes": {name: len(raw) for name, raw in sorted(decoded.items())},
    }
    manifest_raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    manifest_path = safe_path(evidence, manifest_name)
    if manifest_path.exists() and manifest_path.read_bytes() != manifest_raw:
        raise ValueError("preserve different existing transfer manifest")
    for relative, raw in decoded.items():
        path = safe_path(evidence, relative)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)
    if not manifest_path.exists():
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("xb") as stream:
            stream.write(manifest_raw)
    return manifest_path


def main() -> int:
    result = run_remote(remote_script())
    if not result["complete"]:
        print(json.dumps({key: val for key, val in result.items() if key != "files"}, indent=2))
        return 2
    path = install_bundle(result, HERE / "remote-evidence", TRAIN_FILES,
                          f"{CANDIDATE}-completed-transfer.json", Path(__file__))
    print(json.dumps({"transfer_manifest": str(path), "files": sorted(result["files"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
