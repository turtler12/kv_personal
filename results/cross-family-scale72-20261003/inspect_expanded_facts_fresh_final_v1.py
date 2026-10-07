"""Inspect fresh-final status and retrieve only complete, hash-bound result artifacts."""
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

import deploy_expanded_facts_fresh_final_v1 as operations

HERE = Path(__file__).resolve().parent


def final_files() -> set[str]:
    output, source = operations.OUTPUT, operations.SOURCE
    return {
        f"{source}/deployment-manifest.json", f"{source}-deploy-RESERVED.json",
        f"{source}-deployment.json", f"{output}-preflight-RESERVED.json",
        f"{output}-preflight.json", f"{output}-final-launch-RESERVED.json",
        f"{output}-final-launch.json", f"{output}-final-supervisor.json",
        f"{output}-final-exit.json", f"{output}/provenance.json",
        *{f"{output}/final/{name}" for name in (
            "DONE.json", "rows.jsonl", "summary.json", "warmup-8k.json")},
    }


def safe_receipt_summary(value: dict[str, Any]) -> dict[str, Any]:
    result = {key: value[key] for key in ("status", "phase", "stage")
              if isinstance(value.get(key), str) and re.fullmatch(r"[a-z_]+", value[key])}
    result.update({key: value[key] for key in ("pid", "worker_pid")
                   if type(value.get(key)) is int and value[key] > 0})
    result["has_error"] = any(key in value for key in ("error", "error_type", "traceback"))
    return result


def latest_progress(root: Path) -> dict[str, Any] | None:
    path = operations.safe(root, f"{operations.OUTPUT}/progress.jsonl")
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 65536))
        raw = stream.read()
    for line in reversed(raw.splitlines()[-20:]):
        try:
            value = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if (isinstance(value, dict) and value.get("stage") == "fresh_final"
                and type(value.get("completed")) is int and type(value.get("total")) is int
                and 0 <= value["completed"] <= value["total"] <= 3840 and value["total"] > 0):
            return {key: value[key] for key in ("stage", "completed", "total")}
    return None


def finite_time(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def collect_final(root: Path) -> dict[str, Any]:
    operations.require_pins()
    if str(root) != operations.ROOT:
        raise ValueError("fresh-final collector root differs")
    output, source, base = operations.OUTPUT, operations.SOURCE, operations.BASE_OUTPUT
    sup_name = f"{output}-final-supervisor.json"
    sup_path = operations.safe(root, sup_name)
    receipt = operations.read(sup_path) if sup_path.is_file() else {}
    result: dict[str, Any] = {
        "kind": "fresh_final", "complete": False, "time": time.time(), "remote_root": str(root),
        "supervisor": safe_receipt_summary(receipt), "progress": latest_progress(root), "files": {},
    }
    if receipt.get("status") != "complete":
        return result
    failures = [f"{source}-deploy-FAILED.json", f"{output}-preflight-FAILED.json",
                f"{output}-final-launch-FAILED.json", f"{output}-final-FAILED.json",
                f"{output}/FAILED.json", f"{output}/final/FAILED.json", f"{base}/final"]
    failures.extend(f"{base}-final-{suffix}" for suffix in (
        "supervisor.json", "exit.json", "FAILED.json", "supervisor.log", "RESERVED.json",
        "launch.json", "launch-RESERVED.json", "launch-FAILED.json"))
    if (result["supervisor"]["has_error"]
            or any(operations.safe(root, name).exists() for name in failures)):
        raise ValueError("completed fresh-final has conflicting failure or predecessor final artifacts")
    # Snapshot all allowlisted bytes before validation; reread hashes before returning.
    payloads = {name: operations.safe(root, name).read_bytes() for name in sorted(final_files())}
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in payloads.items()}
    values = {name: json.loads(raw) for name, raw in payloads.items() if name.endswith(".json")}
    receipt = values[sup_name]
    binding = operations.source_binding(root)
    deployment = values[f"{source}-deployment.json"]
    preflight = values[f"{output}-preflight.json"]
    launch = values[f"{output}-final-launch.json"]
    reservation = values[f"{output}-final-launch-RESERVED.json"]
    done_name = f"{output}/final/DONE.json"
    done = values[done_name]
    exit_record = values[f"{output}-final-exit.json"]
    provenance = values[f"{output}/provenance.json"]
    admission = {name: receipt.get(name) for name in (
        "verified_training", "accepted_development", "independent_development_audit",
        "completed_cpu_audits", "pinned_admission_sha256", "final_data_read")}
    operations.validate_admission(root, admission)
    if (any(value.get(key) != expected for value in (deployment, preflight, launch, reservation)
            for key, expected in binding.items())
            or deployment.get("status") != "deployed"
            or deployment.get("reservation_sha256") != hashes[f"{source}-deploy-RESERVED.json"]
            or deployment.get("independent_development_sha256") != operations.INDEPENDENT_DEVELOPMENT_SHA256
            or deployment.get("canonical_audit_path") != operations.CANONICAL_AUDIT_PATH
            or preflight.get("phase") != "preflight" or preflight.get("cpu_only") is not True
            or preflight.get("cuda_initialized") is not False
            or preflight.get("reservation_sha256") != hashes[f"{output}-preflight-RESERVED.json"]
            or preflight.get("deployment_receipt_sha256") != hashes[f"{source}-deployment.json"]
            or preflight.get("admission") != admission
            or launch.get("phase") != "final" or launch.get("status") != "launched"
            or launch.get("reservation_sha256") != hashes[f"{output}-final-launch-RESERVED.json"]
            or launch.get("preflight_sha256") != hashes[f"{output}-preflight.json"]
            or launch.get("deployment_receipt_sha256") != hashes[f"{source}-deployment.json"]
            or launch.get("admission") != admission or reservation.get("admission") != admission
            or receipt.get("campaign") != output or receipt.get("phase") != "final"
            or receipt.get("source_version") != source
            or receipt.get("fresh_final_source_manifest_sha256") != operations.MANIFEST_SHA256
            or receipt.get("development_source_manifest_sha256") != operations.BASE_MANIFEST_SHA256
            or receipt.get("fresh_final_evaluator_sha256")
            != operations.SOURCE_HASHES["evaluate_expanded_facts_fresh_final_v1.py"]
            or type(receipt.get("attempt")) is not int or receipt.get("attempt") != 1
            or receipt.get("retry_allowed") is not False
            or type(receipt.get("pid")) is not int or receipt["pid"] <= 0
            or receipt.get("pid") != launch.get("pid")
            or type(receipt.get("worker_pid")) is not int or receipt["worker_pid"] <= 0
            or receipt.get("worker_pid") != exit_record.get("worker_pid")
            or receipt.get("exit") != exit_record
            or exit_record.get("stage") != "final" or type(exit_record.get("exit_code")) is not int
            or exit_record.get("exit_code") != 0
            or exit_record.get("done_sha256") != hashes[done_name]
            or receipt.get("final_done_sha256") != hashes[done_name]
            or receipt.get("postrun_admission_recheck") != admission["pinned_admission_sha256"]
            or receipt.get("postrun_source_recheck") != {
                "fresh_final_source_manifest_sha256": operations.MANIFEST_SHA256,
                "development_source_manifest_sha256": operations.BASE_MANIFEST_SHA256,
                "fresh_final_evaluator_sha256": operations.SOURCE_HASHES[
                    "evaluate_expanded_facts_fresh_final_v1.py"]}):
        raise ValueError("fresh-final process/admission/source receipt chain differs")
    times = [deployment.get("started"), deployment.get("finished"), preflight.get("finished"),
             launch.get("started"), receipt.get("started"), exit_record.get("started"),
             exit_record.get("finished"), receipt.get("finished")]
    if any(not finite_time(value) for value in times) or times != sorted(times):
        raise ValueError("fresh-final receipt chronology differs")
    gates = done.get("quality_gates")
    artifact_paths = {"rows": f"{output}/final/rows.jsonl", "summary": f"{output}/final/summary.json",
                      "warmup": f"{output}/final/warmup-8k.json", "provenance": f"{output}/provenance.json"}
    artifacts = done.get("artifact_sha256")
    if (done.get("schema_version") != "scale72-expanded-facts-fresh-final/v1"
            or done.get("status") != "complete" or type(done.get("exit_code")) is not int
            or done.get("exit_code") != 0 or done.get("evaluation_completed") is not True
            or type(done.get("quality_passed")) is not bool
            or not isinstance(gates, dict) or len(gates) != 79
            or any(type(value) is not bool for value in gates.values())
            or done["quality_passed"] != all(gates.values())
            or done.get("failed_quality_gates") != sorted(key for key, passed in gates.items() if not passed)
            or type(done.get("raw_rows")) is not int or done.get("raw_rows") != 3840
            or type(done.get("cases")) is not int or done.get("cases") != 256
            or type(done.get("selected_step")) is not int or done.get("selected_step") != 512
            or done.get("checkpoint_sha256") != operations.SELECTED_CHECKPOINT_SHA256
            or done.get("selection_or_tuning_on_final") is not False
            or type(receipt.get("quality_passed")) is not bool
            or receipt.get("quality_passed") != done["quality_passed"]
            or not isinstance(artifacts, dict) or set(artifacts) != {*artifact_paths, "final_data"}
            or any(artifacts.get(key) != hashes[name] for key, name in artifact_paths.items())
            or receipt.get("final_artifact_sha256") != artifacts
            or not isinstance(artifacts.get("final_data"), str)
            or re.fullmatch(r"[0-9a-f]{64}", artifacts["final_data"]) is None
            or len(payloads[artifact_paths["rows"]].splitlines()) != 3840):
        raise ValueError("fresh-final completed output or quality-gate contract differs")
    if (provenance.get("schema_version") != "scale72-expanded-facts-fresh-final-provenance/v1"
            or provenance.get("final_data_sha256") != artifacts["final_data"]
            or provenance.get("final_data_read_during_admission") is not False
            or provenance.get("final_data_read_after_admission") is not True
            or provenance.get("final_cases_copied") is not False
            or provenance.get("no_tuning_or_retry") is not True
            or provenance.get("selected_checkpoint") != "step-00512.pt"
            or provenance.get("selected_checkpoint_sha256") != operations.SELECTED_CHECKPOINT_SHA256
            or provenance.get("base_evaluation_source_manifest_sha256") != operations.BASE_MANIFEST_SHA256
            or provenance.get("independent_development_validation_sha256") != operations.INDEPENDENT_DEVELOPMENT_SHA256
            or provenance.get("completed_cpu_audit_sha256") != operations.CPU_AUDIT_SHA256
            or provenance.get("pinned_admission_sha256") != admission["pinned_admission_sha256"]
            or provenance.get("development_accepted_sha256")
            != admission["accepted_development"]["accepted_sha256"]):
        raise ValueError("fresh-final output provenance differs")
    if any(operations.sha(operations.safe(root, name)) != digest for name, digest in hashes.items()):
        raise ValueError("fresh-final evidence changed while collecting")
    result.update(complete=True, quality_passed=done["quality_passed"],
                  files={name: {"sha256": hashes[name], "bytes": len(raw),
                                "base64": base64.b64encode(raw).decode()}
                         for name, raw in payloads.items()})
    return result


def install_bundle(result: dict[str, Any], evidence: Path) -> Path:
    """Install authorized result outputs; final input data is never allowlisted."""
    files = result.get("files")
    if (result.get("complete") is not True or result.get("kind") != "fresh_final"
            or result.get("remote_root") != operations.ROOT
            or not isinstance(files, dict) or set(files) != final_files()):
        raise ValueError("fresh-final transfer is incomplete or contains non-allowlisted files")
    decoded: dict[str, bytes] = {}
    for relative, item in files.items():
        raw = base64.b64decode(item["base64"], validate=True)
        if (hashlib.sha256(raw).hexdigest() != item["sha256"]
                or type(item["bytes"]) is not int or len(raw) != item["bytes"]):
            raise ValueError("fresh-final transfer hash/size differs")
        path = operations.safe(evidence, relative)
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("preserve different existing evidence: " + relative)
        decoded[relative] = raw
    manifest = {
        "schema_version": "scale72-expanded-facts-fresh-final-transfer/v1", "kind": "fresh_final",
        "host": operations.HOST, "remote_root": operations.ROOT,
        "collector_sha256": operations.sha(Path(__file__)),
        "operations_utility_sha256": operations.sha(Path(operations.__file__)),
        "checkpoint_or_tensor_payloads_transferred": False, "private_training_arrays_transferred": False,
        "frozen_dataset_contents_transferred": False, "final_input_data_transferred": False,
        "final_result_artifacts_transferred": True,
        "artifact_sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in sorted(decoded.items())},
        "artifact_bytes": {name: len(raw) for name, raw in sorted(decoded.items())},
    }
    manifest_raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    manifest_path = operations.safe(evidence, f"{operations.OUTPUT}-completed-transfer.json")
    if manifest_path.exists() and manifest_path.read_bytes() != manifest_raw:
        raise ValueError("preserve different existing transfer manifest")
    for relative, raw in {**decoded, manifest_path.name: manifest_raw}.items():
        path = operations.safe(evidence, relative)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)
    return manifest_path


def final_remote_script() -> str:
    script = (operations.remote_prelude() + "\nimport math,sys\noperations=sys.modules[__name__]\n"
              + "\n".join(inspect.getsource(function) for function in (
                  final_files, safe_receipt_summary, latest_progress, finite_time, collect_final))
              + "\nprint(json.dumps(collect_final(Path(ROOT)),allow_nan=False,sort_keys=True))\n")
    compile(script, "expanded-facts-fresh-final-collector", "exec")
    return script


def main() -> None:
    operations.require_pins()
    result = operations.ssh_transport(final_remote_script(), 90)
    evidence = HERE / "remote-evidence"
    if result.get("complete") is True:
        result["transfer_manifest"] = str(install_bundle(result, evidence))
    result["retrieved_sha256"] = {name: item["sha256"] for name, item in result.pop("files").items()}
    snapshot = evidence / "snapshots" / f"{operations.OUTPUT}-status-{time.time_ns()}.json"
    operations.write(snapshot, result)
    print(json.dumps({"snapshot": str(snapshot), "complete": result["complete"],
                      "status": result["supervisor"].get("status"), "progress": result["progress"],
                      "retrieved_files": sorted(result["retrieved_sha256"])}, indent=2))


if __name__ == "__main__":
    main()
