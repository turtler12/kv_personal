"""Read alignment diagnostic status and retrieve hash-bound metadata only."""
from __future__ import annotations

import base64
import hashlib
import inspect
import json
import math
from pathlib import Path
import time
from typing import Any

import deploy_alignment_identifiability_v1 as deployment
import retrieve_record_order_training_v1 as transfer

HERE = Path(__file__).resolve().parent
SCHEMA = "scale72-alignment-identifiability/v1"
SOURCE, OUTPUT = deployment.SOURCE, deployment.OUTPUT
BASE_FILES = {
    f"{SOURCE}/deployment-manifest.json", f"{SOURCE}-deploy-RESERVED.json", f"{SOURCE}-deployment.json",
    f"{OUTPUT}-launch-RESERVED.json", f"{OUTPUT}-launch.json",
}
ALLOWED = BASE_FILES | {
    f"{SOURCE}-deploy-FAILED.json", f"{OUTPUT}-launch-FAILED.json", f"{OUTPUT}-process-FAILED.json",
    f"{OUTPUT}-exit.json", *(f"{OUTPUT}/{name}.json" for name in ("RESERVED", "RESULT", "DONE", "FAILED")),
}
PRIVATE_KEYS = {"prefix", "wrong_prefix", "suffix", "answer", "wrong_answer", "input_ids",
                "source_ids", "target_ids", "token_ids", "offsets", "input_text", "generated_ids",
                "tensors", "state_dict", "schedule", "permutation", "source_input_ids", "target_input_ids"}


def require_metadata(value: Any) -> None:
    if isinstance(value, dict):
        if set(value) & PRIVATE_KEYS:
            raise ValueError("diagnostic metadata contains private input fields")
        for child in value.values():
            require_metadata(child)
    elif isinstance(value, list):
        for child in value:
            require_metadata(child)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("diagnostic metadata contains nonfinite values")


def exact_proof(value: Any, expected: dict[str, Any]) -> None:
    if not isinstance(value, dict) or any(json.dumps(value.get(key), sort_keys=True, allow_nan=False) != json.dumps(item, sort_keys=True, allow_nan=False)
                                          for key, item in expected.items()):
        raise ValueError("diagnostic proof binding differs")


def verify_receipts(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    anchors, source = deployment.prerequisites(root), deployment.source_binding(root)
    deployed = deployment.read(deployment.safe(root, f"{SOURCE}-deployment.json"))
    reservation = deployment.safe(root, f"{SOURCE}-deploy-RESERVED.json")
    exact_proof(deployed, {**anchors, **source, "status": "deployed",
                          "reservation_sha256": deployment.sha(reservation), "diagnostic_launched": False,
                          "private_tensors_transferred": False, "frozen_datasets_transferred": False,
                          "private_training_arrays_transferred": False})
    launch_reserved = deployment.safe(root, f"{OUTPUT}-launch-RESERVED.json")
    launch = deployment.read(deployment.safe(root, f"{OUTPUT}-launch.json"))
    expected = {**source, **anchors, "phase": "launch", "cpu_only": True,
                "deployment_receipt_sha256": deployment.sha(deployment.safe(root, f"{SOURCE}-deployment.json")),
                "runner_sha256": deployment.sha(deployment.safe(root, f"{OUTPUT}-runner.py"))}
    exact_proof(deployment.read(launch_reserved), expected)
    exact_proof(launch, {**expected, "reservation_sha256": deployment.sha(launch_reserved)})
    return launch, source


def verify_diagnostic(root: Path, terminal: dict[str, Any]) -> dict[str, Any]:
    launch, source = verify_receipts(root)
    def path(name: str) -> Path:
        return deployment.safe(root, f"{OUTPUT}/{name}.json")

    expected_process = {
        "schema_version": "scale72-alignment-identifiability-process/v1",
        "command": [str(root / "runtime-v2/bin/python"), "-u", str(root / SOURCE / "audit_alignment_identifiability_v1.py")],
        "source_manifest_sha256": deployment.MANIFEST_SHA256, "cpu_only": True,
    }
    exact_proof(terminal, expected_process)
    if type(terminal.get("pid")) is not int or terminal["pid"] <= 0:
        raise ValueError("diagnostic process identity differs")
    times: list[Any] = [launch.get("started"), terminal.get("started"), terminal.get("finished")]
    if (any(type(value) not in (int, float) or not math.isfinite(value) for value in times)
            or times != sorted(times)):
        raise ValueError("diagnostic receipt timing differs")
    actual = {f"{name}.json": deployment.sha(path(name)) for name in ("RESERVED", "RESULT", "DONE", "FAILED") if path(name).is_file()}
    if terminal.get("artifact_sha256") != actual:
        raise ValueError("terminal diagnostic artifact hashes differ")
    if type(terminal.get("exit_code")) is not int:
        raise ValueError("diagnostic exit code differs")
    reserved = deployment.read(path("RESERVED"))
    source_expected = {"source_version": SOURCE, "source_manifest_sha256": deployment.MANIFEST_SHA256,
                       "source_sha256": dict(deployment.FILES)}
    exact_proof(reserved, {**source_expected, "schema_version": SCHEMA, "status": "reserved",
                          "strict_audit_sha256": deployment.STRICT_AUDIT_SHA256,
                          "original_host_machine_id_sha256": deployment.MACHINE_ID_SHA256})
    if (reserved.get("pid") != terminal["pid"] or type(reserved.get("started")) not in (int, float)
            or not terminal["started"] <= reserved["started"] <= terminal["finished"]):
        raise ValueError("diagnostic reservation identity/time differs")
    reservation_sha = deployment.sha(path("RESERVED"))
    if terminal["exit_code"] != 0:
        if not path("FAILED").is_file() or path("DONE").exists():
            raise ValueError("failed diagnostic terminal evidence is incomplete")
        failed = deployment.read(path("FAILED"))
        exact_proof(failed, {**source_expected, "schema_version": SCHEMA, "status": "failed",
                             "attempt_reservation_sha256": reservation_sha})
        if not isinstance(failed.get("error_type"), str):
            raise ValueError("diagnostic failure type is missing")
        return {"status": "failed", "validation_passed": False, "error_type": failed["error_type"]}
    if path("FAILED").exists() or not path("DONE").is_file() or not path("RESULT").is_file():
        raise ValueError("successful diagnostic completion evidence differs")
    result, done = deployment.read(path("RESULT")), deployment.read(path("DONE"))
    require_metadata(result)
    common = {**source_expected, "schema_version": SCHEMA, "validation_passed": True,
              "cpu_only": True, "final_data_bytes_read": False, "attempt_reservation_sha256": reservation_sha}
    exact_proof(result, {**common, "cuda_initialized": False, "model_parameters_loaded": False,
                         "checkpoint_payloads_loaded": False, "private_payloads_emitted": False,
                         "training_outcomes_observed": False, "outcome_repeats_used": [0],
                         "prefix_counts": {"train": 512, "development": 64},
                         "query_counts": {"train": 4096, "development": 512}})
    exact_proof(done, {**common, "status": "complete", "result_sha256": deployment.sha(path("RESULT")),
                      "pid": reserved["pid"], "started": reserved["started"],
                      "strict_audit_sha256": deployment.STRICT_AUDIT_SHA256,
                      "original_host_machine_id_sha256": deployment.MACHINE_ID_SHA256})
    if (type(done.get("finished")) not in (int, float) or not math.isfinite(done["finished"])
            or not reserved["started"] <= done["finished"] <= terminal["finished"]
            or result.get("bindings", {}).get("artifact_sha256", {}).get(deployment.STRICT_AUDIT)
            != deployment.STRICT_AUDIT_SHA256
            or result.get("bindings", {}).get("scientific_acceptance_passed") is not False
            or not isinstance(result.get("factsets"), list) or len(result["factsets"]) != 576):
        raise ValueError("diagnostic completion geometry/lineage differs")
    return {"status": "complete", "validation_passed": True,
            "result_sha256": deployment.sha(path("RESULT")), "done_sha256": deployment.sha(path("DONE")),
            "prefix_counts": result["prefix_counts"], "query_counts": result["query_counts"],
            "source_manifest_sha256": source["source_manifest_sha256"]}


def collect(root: Path) -> dict[str, Any]:
    deployment.require_pins()
    deployment.verify_machine()
    result: dict[str, Any] = {"kind": "alignment_identifiability", "remote_root": str(root),
                              "time": time.time(), "terminal": False, "complete": False,
                              "status": "not_started", "files": {}}
    def path(relative: str) -> Path:
        return deployment.safe(root, relative)
    existing = {name for name in ALLOWED if path(name).is_file()}
    terminal_path = path(f"{OUTPUT}-exit.json")
    failure_paths = [name for name in (f"{SOURCE}-deploy-FAILED.json", f"{OUTPUT}-launch-FAILED.json",
                                     f"{OUTPUT}-process-FAILED.json") if name in existing]
    if not terminal_path.is_file():
        if not failure_paths:
            result["status"] = "running_or_reserved" if any(path(name).exists() for name in
                                (OUTPUT, f"{OUTPUT}-launch-RESERVED.json")) else "deployed" if path(SOURCE).exists() else "not_started"
            return result
        result.update(terminal=True, status="wrapper_failed", failure_receipts=failure_paths)
    else:
        if failure_paths:
            raise ValueError("conflicting process completion and wrapper failure evidence")
        terminal = deployment.read(terminal_path)
        try:
            summary = verify_diagnostic(root, terminal)
        except FileNotFoundError:
            # A CPU admission refusal can exit before the diagnostic creates its
            # own directory. Preserve the bound process failure without inventing
            # a successful diagnostic result.
            if type(terminal.get("exit_code")) is not int or terminal["exit_code"] == 0 or path(OUTPUT).exists():
                raise
            verify_receipts(root)
            summary = {"status": "admission_failed", "validation_passed": False}
        result.update(terminal=True, complete=summary["status"] == "complete", status=summary["status"], summary=summary)
    anchors = {name: deployment.sha(path(name)) for name in existing}
    for name in sorted(existing):
        raw = path(name).read_bytes()
        require_metadata(json.loads(raw))
        result["files"][name] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
                                 "base64": base64.b64encode(raw).decode("ascii")}
    if any(deployment.sha(path(name)) != digest or result["files"][name]["sha256"] != digest
           for name, digest in anchors.items()):
        raise ValueError("diagnostic metadata changed during retrieval")
    return result


def remote_script() -> str:
    names = ("require_pins", "safe", "sha", "read", "verify_machine", "prerequisites", "source_binding")
    aliases = "import types,math\ndeployment=types.SimpleNamespace(" + ",".join(
        f"{name}={name}" for name in (*names, "MANIFEST_SHA256", "FILES", "STRICT_AUDIT", "STRICT_AUDIT_SHA256", "MACHINE_ID_SHA256")) + ")\n"
    constants = {"SCHEMA": SCHEMA, "SOURCE": SOURCE, "OUTPUT": OUTPUT, "BASE_FILES": BASE_FILES,
                 "ALLOWED": ALLOWED, "PRIVATE_KEYS": PRIVATE_KEYS}
    return (deployment.remote_prelude() + "\n" + aliases
            + "\n".join(f"{key}={value!r}" for key, value in constants.items()) + "\n"
            + "\n".join(inspect.getsource(function) for function in
                        (require_metadata, exact_proof, verify_receipts, verify_diagnostic, collect))
            + "\nprint(json.dumps(collect(Path(ROOT)),sort_keys=True,allow_nan=False))\n")


def install_bundle(result: dict[str, Any], evidence: Path) -> Path:
    files = result.get("files")
    if (result.get("kind") != "alignment_identifiability" or result.get("terminal") is not True
            or result.get("remote_root") != deployment.ROOT or not isinstance(files, dict) or not files
            or not set(files) <= ALLOWED or result.get("status") not in {"complete", "failed", "wrapper_failed", "admission_failed"}
            or result.get("complete") is not (result["status"] == "complete")):
        raise ValueError("diagnostic transfer is incomplete or outside allowlist")
    required = BASE_FILES | {f"{OUTPUT}-exit.json", f"{OUTPUT}/RESERVED.json", f"{OUTPUT}/RESULT.json", f"{OUTPUT}/DONE.json"}
    if result["complete"] and set(files) != required:
        raise ValueError("successful diagnostic transfer product differs")
    decoded = {}
    for name, item in files.items():
        raw = base64.b64decode(item["base64"], validate=True)
        if hashlib.sha256(raw).hexdigest() != item["sha256"] or len(raw) != item["bytes"]:
            raise ValueError("diagnostic transfer hash/size differs")
        require_metadata(json.loads(raw))
        path = deployment.safe(evidence, name)
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("preserve different existing diagnostic evidence")
        decoded[name] = raw
    manifest_name = f"{SOURCE}/deployment-manifest.json"
    if manifest_name in decoded and (hashlib.sha256(decoded[manifest_name]).hexdigest() != deployment.MANIFEST_SHA256
                                    or json.loads(decoded[manifest_name]) != {"version": SOURCE, "files": deployment.FILES}):
        raise ValueError("local diagnostic source manifest differs")
    if result["complete"]:
        proof = json.loads(decoded[f"{OUTPUT}/RESULT.json"])
        done = json.loads(decoded[f"{OUTPUT}/DONE.json"])
        reservation_sha = hashlib.sha256(decoded[f"{OUTPUT}/RESERVED.json"]).hexdigest()
        for record in (proof, done):
            exact_proof(record, {"schema_version": SCHEMA, "validation_passed": True, "cpu_only": True,
                                 "source_manifest_sha256": deployment.MANIFEST_SHA256,
                                 "source_version": SOURCE, "source_sha256": dict(deployment.FILES),
                                 "attempt_reservation_sha256": reservation_sha, "final_data_bytes_read": False})
        if done.get("result_sha256") != hashlib.sha256(decoded[f"{OUTPUT}/RESULT.json"]).hexdigest():
            raise ValueError("local diagnostic RESULT/DONE binding differs")
    receipt = {"schema_version": "scale72-alignment-identifiability-transfer/v1", "kind": result["kind"],
               "host": transfer.HOST, "remote_root": result["remote_root"], "status": result["status"],
               "source_manifest_sha256": deployment.MANIFEST_SHA256,
               "collector_sha256": deployment.sha(Path(__file__)),
               "private_training_arrays_transferred": False, "checkpoint_or_tensor_payloads_transferred": False,
               "frozen_dataset_contents_transferred": False, "final_artifacts_transferred": False,
               "artifact_sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in sorted(decoded.items())}}
    raw_receipt = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
    destination = deployment.safe(evidence, f"{OUTPUT}-{result['status']}-transfer.json")
    if destination.exists() and destination.read_bytes() != raw_receipt:
        raise ValueError("preserve different existing diagnostic transfer receipt")
    for name, raw in {**decoded, destination.relative_to(evidence.resolve()).as_posix(): raw_receipt}.items():
        path = deployment.safe(evidence, name)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)
    return destination


def main() -> None:
    deployment.require_pins()
    result = transfer.run_remote(remote_script())
    if result["terminal"]:
        install_bundle(result, HERE / "remote-evidence")
    result["retrieved_files"] = sorted(result.pop("files"))
    output = HERE / "remote-evidence/snapshots" / f"{OUTPUT}-{time.time_ns()}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
