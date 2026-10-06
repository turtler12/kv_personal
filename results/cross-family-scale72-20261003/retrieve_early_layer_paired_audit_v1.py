"""Read safe CPU-audit status and retrieve only completed aggregate proof metadata."""
from __future__ import annotations

import base64
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import time
from typing import Any

import retrieve_record_order_training_v1 as transfer


HERE = Path(__file__).resolve().parent
SOURCE = "early-layer-paired-audit-src-v1"
RUN = "early-layer-paired-cpu-audit-run-v1"
DIAGNOSTIC = "early-layer-paired-v1"
PROOF = f"{DIAGNOSTIC}/audits-v1"
MANIFEST_SHA256: str | None = "8477324edae891ebafeb2ec51f61b0b12a3e190a2d9892483f59dd5c88e6db42"
FILES: dict[str, str | None] = {
    "audit_early_layer_paired_decode_v1.py": "94919dabae8ec3690dc03948d8259d97016e6bfffce4912498e747d28c630e6e",
}
DIAGNOSTIC_SOURCE_MANIFEST_SHA256 = "4544867dbd4a48e381c89ceb6c9ed2521f90e373daa6b7a81ea61b828e957b42"
DIAGNOSTIC_SUPERVISOR_SHA256: str | None = "a486b4b1de3618bdc0fcf09e1c0056f37b4872dbacb68f86ddfce6da5c5ca88b"
DIAGNOSTIC_EXIT_SHA256: str | None = "dfa08888aaf7ea5837de59f794e46f6e6bdbd0c4b30ba963931aeebe030cf346"
DIAGNOSTIC_DONE_SHA256: str | None = "4c4c1050e07f2e74bcb55984597b179298a0335ebbf0654091b0a4a75e223829"
DIAGNOSTIC_ROWS_SHA256: str | None = "c68bd005502a8426f98d844399fa4a144c093b5c979964476fe5bbc0a757ca33"
DIAGNOSTIC_PROVENANCE_SHA256: str | None = "3d612f7beff544acf3b566b12e055edcb995feeb6bcff93397584e51762e4e08"
ALLOWED = {
    f"{SOURCE}/deployment-manifest.json", f"{SOURCE}-deployment.json",
    f"{RUN}-launch-RESERVED.json", f"{RUN}-launch.json",
    f"{RUN}/auditor-launch.json", f"{RUN}/auditor-exit.json", f"{RUN}/DONE.json",
    f"{PROOF}/RESERVED.json", f"{PROOF}/cpu-decode-audit.json", f"{PROOF}/DONE.json",
}
SAFE_STRING_FIELDS = ("status", "phase", "task")
SAFE_INT_FIELDS = ("pid", "exit_code", "rows_checked", "completed_requests")


def require_pins() -> None:
    values = (MANIFEST_SHA256, *FILES.values(), DIAGNOSTIC_SUPERVISOR_SHA256,
              DIAGNOSTIC_EXIT_SHA256, DIAGNOSTIC_DONE_SHA256,
              DIAGNOSTIC_ROWS_SHA256, DIAGNOSTIC_PROVENANCE_SHA256)
    if any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
           for value in values):
        raise RuntimeError("completed early-layer CPU audit pins are unresolved")


def metadata_only(value: Any) -> None:
    if isinstance(value, dict):
        private = {"prefix", "wrong_prefix", "suffix", "answer", "wrong_answer", "gold",
                   "case", "case_id", "base_id", "input_ids", "source_ids", "target_ids",
                   "token_ids", "generated_ids", "input_text", "labels", "tensors",
                   "state_dict", "error", "traceback"}
        if set(value) & private:
            raise ValueError("private or failure payload fields cannot be transferred")
        for child in value.values():
            metadata_only(child)
    elif isinstance(value, list):
        for child in value:
            metadata_only(child)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite CPU audit metadata")


def safe_summary(raw: bytes, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("CPU audit status receipt must be an object")
    result = {key: value[key] for key in SAFE_STRING_FIELDS if type(value.get(key)) is str}
    result.update({key: value[key] for key in SAFE_INT_FIELDS if type(value.get(key)) is int})
    result["sha256"] = hashlib.sha256(raw).hexdigest()
    result["has_failure"] = "error" in value or "traceback" in value
    return result


def verify_terminal(root: Path) -> dict[str, str]:
    supervisor_name, exit_name = f"{DIAGNOSTIC}-supervisor.json", f"{DIAGNOSTIC}-exit.json"
    done_name, rows_name = f"{DIAGNOSTIC}/DONE.json", f"{DIAGNOSTIC}/rows.jsonl"
    provenance_name = f"{DIAGNOSTIC}/provenance.json"
    source_manifest = "early-layer-paired-src-v1/deployment-manifest.json"
    expected = {supervisor_name: DIAGNOSTIC_SUPERVISOR_SHA256, exit_name: DIAGNOSTIC_EXIT_SHA256,
                done_name: DIAGNOSTIC_DONE_SHA256, rows_name: DIAGNOSTIC_ROWS_SHA256,
                provenance_name: DIAGNOSTIC_PROVENANCE_SHA256,
                source_manifest: DIAGNOSTIC_SOURCE_MANIFEST_SHA256}
    if any(transfer.file_hash(root, name) != digest for name, digest in expected.items()):
        raise ValueError("completed diagnostic hash binding differs")
    supervisor = transfer.read_json(root, supervisor_name)
    exit_record = transfer.read_json(root, exit_name)
    done = transfer.read_json(root, done_name)
    if (supervisor.get("status") != "complete" or supervisor.get("completed") != exit_record
            or exit_record.get("exit_code") != 0 or exit_record.get("done_sha256") != DIAGNOSTIC_DONE_SHA256
            or done.get("status") != "complete" or done.get("requests") != 2816
            or done.get("rows_sha256") != DIAGNOSTIC_ROWS_SHA256
            or done.get("provenance_sha256") != DIAGNOSTIC_PROVENANCE_SHA256
            or done.get("final_data_used") is not False):
        raise ValueError("completed diagnostic terminal receipt differs")
    evaluation = "hardest-record-color-evaluation-v1"
    forbidden = [f"{DIAGNOSTIC}/ERROR.json", f"{DIAGNOSTIC}-FAILED.json", f"{RUN}/FAILED.json",
                 f"{PROOF}/FAILED.json", f"{evaluation}/final"]
    forbidden += [f"{evaluation}-final{suffix}" for suffix in (
        "-supervisor.json", "-exit.json", "-FAILED.json", ".log", "-supervisor.log",
        "-launch.json", "-launch-reserved.json", "-launch-FAILED.json")]
    if any(transfer.safe_path(root, name).exists() for name in forbidden):
        raise ValueError("CPU audit retrieval refuses failure or final artifacts")
    return {name: str(digest) for name, digest in expected.items()}


def verify_completion(root: Path) -> dict[str, str]:
    require_pins()
    terminal = verify_terminal(root)
    manifest_name = f"{SOURCE}/deployment-manifest.json"
    manifest = transfer.read_json(root, manifest_name)
    if (transfer.file_hash(root, manifest_name) != MANIFEST_SHA256
            or manifest != {"version": SOURCE, "files": FILES}
            or any(transfer.file_hash(root, f"{SOURCE}/{name}") != digest
                   for name, digest in FILES.items())):
        raise ValueError("completed CPU audit source differs")
    deployment = transfer.read_json(root, f"{SOURCE}-deployment.json")
    if (deployment.get("source_manifest_sha256") != MANIFEST_SHA256
            or deployment.get("source_files_sha256") != FILES
            or deployment.get("terminal_sha256") != terminal):
        raise ValueError("CPU audit deployment receipt differs")
    launch_reserved = transfer.read_json(root, f"{RUN}-launch-RESERVED.json")
    launch = transfer.read_json(root, f"{RUN}-launch.json")
    if (launch.get("status") != "launched" or launch.get("source_manifest_sha256") != MANIFEST_SHA256
            or launch.get("source_files_sha256") != FILES or launch.get("terminal_sha256") != terminal
            or launch.get("cpu_only") is not True or launch.get("cuda_visible_devices") != ""
            or launch.get("reservation_sha256") != transfer.file_hash(root, f"{RUN}-launch-RESERVED.json")
            or any(launch_reserved.get(key) != launch.get(key) for key in (
                "runner_sha256", "source_manifest_sha256", "terminal_sha256", "lock_inode"))):
        raise ValueError("CPU audit launch binding differs")
    auditor_launch = transfer.read_json(root, f"{RUN}/auditor-launch.json")
    auditor_exit = transfer.read_json(root, f"{RUN}/auditor-exit.json")
    wrapper_done = transfer.read_json(root, f"{RUN}/DONE.json")
    command = [str(root / "runtime-v2/bin/python"), "-u",
               str(root / SOURCE / "audit_early_layer_paired_decode_v1.py"), "--root", str(root)]
    if (auditor_launch.get("command") != command or auditor_launch.get("cpu_only") is not True
            or auditor_launch.get("source_manifest_sha256") != MANIFEST_SHA256
            or auditor_exit.get("command") != command or auditor_exit.get("exit_code") != 0
            or auditor_exit.get("pid") != auditor_launch.get("pid")
            or wrapper_done.get("exit_code") != 0 or wrapper_done.get("task") != "decode"
            or wrapper_done.get("proof_sha256") != transfer.file_hash(root, f"{PROOF}/cpu-decode-audit.json")
            or wrapper_done.get("audit_done_sha256") != transfer.file_hash(root, f"{PROOF}/DONE.json")):
        raise ValueError("CPU audit wrapper completion differs")
    proof = transfer.read_json(root, f"{PROOF}/cpu-decode-audit.json")
    audit_done = transfer.read_json(root, f"{PROOF}/DONE.json")
    common = {"schema_version": "scale72-early-layer-paired-decode-audit/v1",
              "rows_checked": 2816, "cpu_only": True, "cuda_initialized": False,
              "auditor_sha256": FILES["audit_early_layer_paired_decode_v1.py"],
              "audit_source_manifest_sha256": MANIFEST_SHA256}
    if (any(proof.get(key) != value for key, value in common.items())
            or proof.get("validation_passed") is not True
            or any(audit_done.get(key) != value for key, value in common.items())
            or audit_done.get("status") != "complete"
            or audit_done.get("audit_sha256") != transfer.file_hash(root, f"{PROOF}/cpu-decode-audit.json")
            or audit_done.get("reservation_sha256") != transfer.file_hash(root, f"{PROOF}/RESERVED.json")):
        raise ValueError("CPU decode audit proof differs")
    anchors = {name: transfer.file_hash(root, name) for name in ALLOWED}
    anchors.update(terminal)
    return anchors


def collect(root: Path) -> dict[str, Any]:
    require_pins()
    result: dict[str, Any] = {"kind": "completed_cpu_audits", "complete": False,
                              "remote_root": str(root), "time": time.time(), "files": {},
                              "status": {}, "logs": {}, "logs_transferred": False,
                              "private_payloads_transferred": False}
    for name in (f"{RUN}-launch.json", f"{RUN}/auditor-exit.json", f"{RUN}/DONE.json",
                 f"{PROOF}/DONE.json"):
        path = transfer.safe_path(root, name)
        if path.is_file():
            raw = path.read_bytes()
            result["status"][name] = safe_summary(raw, json.loads(raw))
    for name in (f"{RUN}-launcher.log", f"{RUN}/auditor.log"):
        path = transfer.safe_path(root, name)
        if path.is_file():
            result["logs"][name] = {"bytes": path.stat().st_size,
                                     "sha256": transfer.file_hash(root, name)}
    if not transfer.safe_path(root, f"{PROOF}/DONE.json").is_file():
        return result
    if any(summary["has_failure"] for summary in result["status"].values()):
        raise ValueError("completed CPU audit status contains failure evidence")
    anchors = verify_completion(root)
    for name in ALLOWED:
        metadata_only(transfer.read_json(root, name))
    result["files"] = transfer.bundle_files(root, ALLOWED)
    if (any(transfer.file_hash(root, name) != digest for name, digest in anchors.items())
            or any(result["files"][name]["sha256"] != anchors[name] for name in ALLOWED)):
        raise ValueError("completed CPU audit changed during retrieval")
    result["complete"] = True
    result["logs"] = {}
    return result


def verify_received(result: dict[str, Any]) -> None:
    files = result.get("files")
    if (result.get("complete") is not True or result.get("kind") != "completed_cpu_audits"
            or not isinstance(files, dict) or set(files) != ALLOWED or result.get("logs") != {}
            or result.get("logs_transferred") is not False
            or result.get("private_payloads_transferred") is not False):
        raise ValueError("CPU audit transfer contains unapproved payloads")
    for item in files.values():
        metadata_only(json.loads(base64.b64decode(item["base64"], validate=True)))


def remote_script() -> str:
    constants = {name: globals()[name] for name in (
        "SOURCE", "RUN", "DIAGNOSTIC", "PROOF", "MANIFEST_SHA256", "FILES",
        "DIAGNOSTIC_SOURCE_MANIFEST_SHA256", "DIAGNOSTIC_SUPERVISOR_SHA256",
        "DIAGNOSTIC_EXIT_SHA256", "DIAGNOSTIC_DONE_SHA256", "DIAGNOSTIC_ROWS_SHA256",
        "DIAGNOSTIC_PROVENANCE_SHA256", "ALLOWED", "SAFE_STRING_FIELDS", "SAFE_INT_FIELDS")}
    functions = (require_pins, metadata_only, safe_summary, verify_terminal, verify_completion, collect)
    extra = ("import hashlib,sys,math,re\ntransfer=sys.modules[__name__]\n"
             + "\n".join(f"{key}={value!r}" for key, value in constants.items()) + "\n"
             + "\n".join(inspect.getsource(function) for function in functions))
    return transfer.remote_script("collect", extra)


def main() -> None:
    result = transfer.run_remote(remote_script())
    if result["complete"]:
        verify_received(result)
        transfer.install_bundle(result, HERE / "remote-evidence", ALLOWED,
                                f"{DIAGNOSTIC}-cpu-audit-transfer.json", Path(__file__))
    result["retrieved_files"] = sorted(result.pop("files"))
    snapshot = HERE / "remote-evidence/snapshots" / f"{DIAGNOSTIC}-cpu-audit-{time.time_ns()}.json"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    with snapshot.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
