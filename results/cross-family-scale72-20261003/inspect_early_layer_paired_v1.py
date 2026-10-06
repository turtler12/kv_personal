"""Inspect safe progress and retrieve only a completed early-layer diagnostic allowlist."""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import time
from typing import Any

import retrieve_record_order_training_v1 as transfer


HERE = Path(__file__).resolve().parent
SOURCE = "early-layer-paired-src-v1"
OUTPUT = "early-layer-paired-v1"
SOURCE_MANIFEST_SHA256: str | None = "4544867dbd4a48e381c89ceb6c9ed2521f90e373daa6b7a81ea61b828e957b42"
EXPECTED_REQUESTS = 2816
SAFE_STRING_FIELDS = ("status", "campaign", "phase")
SAFE_INT_FIELDS = ("pid", "worker_pid")


def completed_files() -> set[str]:
    return {
        f"{SOURCE}/deployment-manifest.json", f"{SOURCE}-deployment.json",
        f"{OUTPUT}-launch-RESERVED.json", f"{OUTPUT}-launch.json",
        f"{OUTPUT}-supervisor.json", f"{OUTPUT}-exit.json",
        f"{OUTPUT}/provenance.json", f"{OUTPUT}/rows.jsonl", f"{OUTPUT}/DONE.json",
    }


def safe_receipt(raw: bytes, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("diagnostic supervisor receipt must be an object")
    result = {key: value[key] for key in SAFE_STRING_FIELDS if type(value.get(key)) is str}
    result.update({key: value[key] for key in SAFE_INT_FIELDS if type(value.get(key)) is int})
    result["sha256"] = hashlib.sha256(raw).hexdigest()
    result["has_error"] = "error" in value or "traceback" in value or value.get("has_failure") is True
    return result


def row_progress(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    rows = 0
    size = 0
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            size += len(line)
            rows += 1
    return {"completed_requests": rows, "total_requests": EXPECTED_REQUESTS,
            "bytes": size, "sha256": digest.hexdigest()}


def collect(root: Path) -> dict[str, Any]:
    supervisor_name = f"{OUTPUT}-supervisor.json"
    supervisor_path = transfer.safe_path(root, supervisor_name)
    supervisor_raw = supervisor_path.read_bytes() if supervisor_path.is_file() else b"{}"
    supervisor = json.loads(supervisor_raw)
    result: dict[str, Any] = {"kind": "development", "complete": False, "time": time.time(),
                              "remote_root": str(root),
                              "supervisor": safe_receipt(supervisor_raw, supervisor),
                              "progress": None, "logs": {}, "files": {}}
    for relative in (f"{OUTPUT}-launcher.log", f"{OUTPUT}-worker.log"):
        path = transfer.safe_path(root, relative)
        if path.is_file():
            result["logs"][relative] = {"bytes": path.stat().st_size,
                                         "sha256": transfer.file_hash(root, relative)}
    rows_name = f"{OUTPUT}/rows.jsonl"
    rows = transfer.safe_path(root, rows_name)
    if rows.is_file():
        result["progress"] = row_progress(rows)
    done_name = f"{OUTPUT}/DONE.json"
    if supervisor.get("status") != "complete" or not transfer.safe_path(root, done_name).is_file():
        return result
    if result["supervisor"]["has_error"]:
        raise ValueError("completed supervisor contains failure evidence")
    forbidden = [f"{OUTPUT}/ERROR.json", f"{OUTPUT}-FAILED.json"]
    evaluation = "hardest-record-color-evaluation-v1"
    forbidden += [f"{evaluation}/final"]
    forbidden += [f"{evaluation}-final{suffix}" for suffix in (
        "-supervisor.json", "-exit.json", "-FAILED.json", ".log", "-supervisor.log",
        "-launch.json", "-launch-reserved.json", "-launch-FAILED.json",
    )]
    if any(transfer.safe_path(root, relative).exists() for relative in forbidden):
        raise ValueError("completed diagnostic conflicts with failure or final artifacts")
    if SOURCE_MANIFEST_SHA256 is None:
        raise RuntimeError("reviewed early-layer source manifest pin is unresolved")
    source_manifest = f"{SOURCE}/deployment-manifest.json"
    done = transfer.read_json(root, done_name)
    exit_name = f"{OUTPUT}-exit.json"
    exit_record = transfer.read_json(root, exit_name)
    provenance_name = f"{OUTPUT}/provenance.json"
    completed = supervisor.get("completed")
    if (supervisor.get("campaign") != OUTPUT
            or supervisor.get("source_manifest_sha256") != SOURCE_MANIFEST_SHA256
            or transfer.file_hash(root, source_manifest) != SOURCE_MANIFEST_SHA256
            or completed != exit_record or exit_record.get("exit_code") != 0
            or exit_record.get("done_sha256") != transfer.file_hash(root, done_name)
            or done.get("schema_version") != "scale72-early-layer-paired-diagnostic/v1"
            or done.get("status") != "complete" or done.get("requests") != EXPECTED_REQUESTS
            or done.get("rows_sha256") != transfer.file_hash(root, rows_name)
            or done.get("provenance_sha256") != transfer.file_hash(root, provenance_name)
            or done.get("diagnostic_only") is not True
            or done.get("general_language_claim") is not False
            or done.get("serving_speed_claim") is not False
            or done.get("partial_native_prefill") is not False
            or done.get("final_data_used") is not False
            or result["progress"] is None
            or result["progress"]["completed_requests"] != EXPECTED_REQUESTS):
        raise ValueError("completed early-layer diagnostic receipt differs")
    files = completed_files()
    result["files"] = transfer.bundle_files(root, files)
    anchors = {name: transfer.file_hash(root, name) for name in files}
    if (anchors[source_manifest] != SOURCE_MANIFEST_SHA256
            or anchors[done_name] != exit_record["done_sha256"]
            or anchors[rows_name] != done["rows_sha256"]
            or anchors[provenance_name] != done["provenance_sha256"]
            or any(result["files"][name]["sha256"] != digest for name, digest in anchors.items())):
        raise ValueError("completed diagnostic changed while collecting")
    result["complete"] = True
    return result


def remote_script() -> str:
    extra = ("import hashlib,sys\ntransfer=sys.modules[__name__]\n"
             + f"SOURCE={SOURCE!r}\nOUTPUT={OUTPUT!r}\n"
             + f"SOURCE_MANIFEST_SHA256={SOURCE_MANIFEST_SHA256!r}\n"
             + f"EXPECTED_REQUESTS={EXPECTED_REQUESTS!r}\n"
             + f"SAFE_STRING_FIELDS={SAFE_STRING_FIELDS!r}\nSAFE_INT_FIELDS={SAFE_INT_FIELDS!r}\n"
             + inspect.getsource(completed_files) + "\n" + inspect.getsource(safe_receipt) + "\n"
             + inspect.getsource(row_progress) + "\n" + inspect.getsource(collect))
    return transfer.remote_script("collect", extra)


def main() -> None:
    result = transfer.run_remote(remote_script())
    evidence = HERE / "remote-evidence"
    if result["complete"]:
        manifest = transfer.install_bundle(result, evidence, completed_files(),
                                           f"{OUTPUT}-completed-transfer.json", Path(__file__))
        result["transfer_manifest"] = str(manifest)
    result["retrieved_sha256"] = {name: item["sha256"] for name, item in result.pop("files").items()}
    snapshot = evidence / "snapshots" / f"{OUTPUT}-status-{time.time_ns()}.json"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    with snapshot.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"snapshot": str(snapshot), "complete": result["complete"],
                      "status": result["supervisor"].get("status"), "progress": result["progress"],
                      "retrieved_files": sorted(result["retrieved_sha256"])}, indent=2))


if __name__ == "__main__":
    main()
