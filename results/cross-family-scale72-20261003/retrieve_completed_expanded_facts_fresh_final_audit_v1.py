"""Retrieve only completed fresh-final CPU proofs and their immutable metadata chain."""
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

import deploy_completed_expanded_facts_fresh_final_audit_v1 as operations

HERE = Path(__file__).resolve().parent


def allowed_files() -> set[str]:
    source, run, audits = operations.SOURCE, operations.RUN, operations.AUDITS
    return {f"{source}/deployment-manifest.json", f"{source}/{operations.AUDITOR}",
            f"{source}-deploy-RESERVED.json", f"{source}-deployment.json",
            *{f"{run}/{name}" for name in (
                "RESERVED.json", "launch.json", "auditor-launch.json", "auditor-exit.json", "DONE.json")},
            *{f"{audits}/{name}" for name in ("final-cpu-audit-RESERVED.json", "final-cpu-audit.json", "DONE.json")}}


def is_sha(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def metadata_only(value: Any, case_ids: set[str], location: tuple[str, ...] = ()) -> None:
    """Permit exact public projection fields and digests, never private payload arrays."""
    if isinstance(value, dict):
        private = {"prefix", "wrong_prefix", "suffix", "answer", "wrong_answer", "gold", "base_id",
                   "case_id", "counterfactual_case_id", "context_ids", "case", "input_ids", "source_ids",
                   "target_ids", "token_ids", "generated_ids", "input_text", "labels", "state_dict",
                   "tensors", "schedule", "permutation", "error", "traceback"}
        for key, child in value.items():
            path = (*location, key)
            if key in private:
                schedule_digest = path == ("artifact_sha256", "schedule") and is_sha(child)
                existing_case_id = (path == ("case_projection", "[]", "case_id")
                                    and isinstance(child, str) and child in case_ids)
                if not (schedule_digest or existing_case_id):
                    raise ValueError("fresh-final CPU proof contains a private payload field")
            metadata_only(child, case_ids, path)
    elif isinstance(value, list):
        for child in value:
            metadata_only(child, case_ids, (*location, "[]"))
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("fresh-final CPU proof contains nonfinite metadata")


def existing_case_ids(root: Path) -> set[str]:
    path = operations.safe(root, f"{operations.FINAL}/final/rows.jsonl")
    if operations.sha(path) != operations.FINAL_ARTIFACT_SHA256[f"{operations.FINAL}/final/rows.jsonl"]:
        raise ValueError("existing final output rows differ")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    cases = {row.get("case") for row in rows}
    if len(rows) != 3840 or len(cases) != 256 or any(not isinstance(value, str) for value in cases):
        raise ValueError("existing final output case geometry differs")
    return cases


def safe_receipt_summary(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {"invalid": True}
    result = {key: value[key] for key in ("status", "phase", "task")
              if isinstance(value.get(key), str) and re.fullmatch(r"[a-z_-]+", value[key])}
    result.update({key: value[key] for key in ("pid", "exit_code") if type(value.get(key)) is int})
    result["has_error"] = any(key in value for key in ("error", "traceback", "error_type", "error_sha256"))
    return result


def finite_time(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def verify_proof(proof: dict[str, Any], done: dict[str, Any], reservation: dict[str, Any],
                 hashes: dict[str, str], case_ids: set[str]) -> None:
    source = {"source_version": operations.SOURCE, "source_manifest_sha256": operations.MANIFEST_SHA256,
              "auditor_sha256": operations.AUDITOR_SHA256}
    reservation_sha = hashes[f"{operations.AUDITS}/final-cpu-audit-RESERVED.json"]
    if (proof.get("schema_version") != "scale72-expanded-facts-fresh-final-cpu-audit/v1"
            or proof.get("validation_passed") is not True or proof.get("cpu_only") is not True
            or proof.get("cuda_initialized") is not False or proof.get("campaign") != operations.FINAL
            or proof.get("checkpoint_sha256") != operations.CHECKPOINT_SHA256
            or proof.get("config_sha256") != operations.CONFIG_SHA256
            or proof.get("train_done_sha256") != operations.TRAIN_DONE_SHA256
            or proof.get("terminal_sha256") != operations.FINAL_ARTIFACT_SHA256
            or proof.get("admission_proof_sha256") != operations.ADMISSION_PROOF_SHA256
            or proof.get("source") != source or proof.get("reservation_sha256") != reservation_sha
            or proof.get("private_final_cases_exported") is not False
            or proof.get("private_token_arrays_exported") is not False
            or done.get("schema_version") != "scale72-expanded-facts-fresh-final-cpu-audit-done/v1"
            or done.get("status") != "complete" or type(done.get("exit_code")) is not int
            or done.get("exit_code") != 0 or done.get("cpu_only") is not True
            or done.get("cuda_initialized") is not False
            or done.get("proof_sha256") != hashes[f"{operations.AUDITS}/final-cpu-audit.json"]
            or done.get("reservation_sha256") != reservation_sha
            or {key: done.get(key) for key in source} != source
            or reservation.get("schema_version") != "scale72-expanded-facts-fresh-final-cpu-audit-reservation/v1"
            or reservation.get("status") != "reserved"
            or reservation.get("terminal_sha256") != operations.FINAL_ARTIFACT_SHA256
            or {key: reservation.get(key) for key in source} != source):
        raise ValueError("fresh-final CPU proof/source/reservation contract differs")
    projection = proof.get("case_projection")
    if not isinstance(projection, list) or len(projection) != 256:
        raise ValueError("fresh-final case projection count differs")
    expected_fields = {"case_id", "bucket", "base_id_sha256", "original_identity_sha256", "wrong_identity_sha256"}
    if (any(not isinstance(row, dict) or set(row) != expected_fields
            or row.get("case_id") not in case_ids or type(row.get("bucket")) is not int
            or row.get("bucket") not in (1024, 2048, 4096, 8192)
            or any(not is_sha(row.get(key)) for key in expected_fields - {"case_id", "bucket"})
            for row in projection)
            or {row["case_id"] for row in projection} != case_ids
            or proof.get("case_projection_sha256") != hashlib.sha256(json.dumps(
                projection, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()):
        raise ValueError("fresh-final case projection is not the approved metadata-only projection")
    decoder = proof.get("decode_audit", {})
    if (decoder.get("rows") != 3840 or decoder.get("cases") != 256 or decoder.get("rows_per_case") != 15
            or decoder.get("rows_sha256") != operations.FINAL_ARTIFACT_SHA256[f"{operations.FINAL}/final/rows.jsonl"]
            or decoder.get("cases_sha256") != proof.get("final_data_sha256")
            or any(decoder.get(key) is not True for key in (
                "all_answers_redecoded_exactly", "all_correctness_recomputed",
                "no_terminal_eos_ids_retained", "termination_trace_geometry_valid"))):
        raise ValueError("fresh-final CPU decode geometry differs")
    metadata_only(proof, case_ids)
    metadata_only(done, case_ids)
    metadata_only(reservation, case_ids)


def collect(root: Path) -> dict[str, Any]:
    operations.require_pins()
    if str(root) != operations.ROOT:
        raise ValueError("CPU retrieval root differs")
    result: dict[str, Any] = {"kind": "completed_fresh_final_cpu_audit", "complete": False,
                              "remote_root": str(root), "time": time.time(), "files": {}, "receipts": {},
                              "logs_transferred": False, "private_payloads_transferred": False}
    run, audits, source = operations.RUN, operations.AUDITS, operations.SOURCE
    for name in ("launch.json", "auditor-exit.json", "DONE.json", "FAILED.json"):
        path = operations.safe(root, f"{run}/{name}")
        if path.is_file():
            result["receipts"][name] = safe_receipt_summary(operations.read(path))
    if not operations.safe(root, f"{run}/DONE.json").is_file():
        return result
    if any(operations.safe(root, name).exists() for name in (
        f"{run}/FAILED.json", f"{source}-deploy-FAILED.json", f"{audits}/final-cpu-audit-FAILED.json")):
        raise ValueError("fresh-final CPU failure evidence is present")
    terminal = operations.verify_final(root)
    binding = operations.source_binding(root)
    case_ids = existing_case_ids(root)
    payloads = {name: operations.safe(root, name).read_bytes() for name in sorted(allowed_files())}
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in payloads.items()}
    values = {name: json.loads(raw) for name, raw in payloads.items() if name.endswith(".json")}
    deployment = values[f"{source}-deployment.json"]
    reserved = values[f"{run}/RESERVED.json"]
    launch = values[f"{run}/launch.json"]
    worker_launch = values[f"{run}/auditor-launch.json"]
    worker_exit = values[f"{run}/auditor-exit.json"]
    wrapper_done = values[f"{run}/DONE.json"]
    proof = values[f"{audits}/final-cpu-audit.json"]
    audit_done = values[f"{audits}/DONE.json"]
    audit_reservation = values[f"{audits}/final-cpu-audit-RESERVED.json"]
    if (any(value.get(key) != wanted for value in (deployment, reserved, launch, worker_launch, worker_exit, wrapper_done)
            for key, wanted in {**binding, **terminal}.items())
            or deployment.get("status") != "deployed"
            or deployment.get("reservation_sha256") != hashes[f"{source}-deploy-RESERVED.json"]
            or launch.get("status") != "launched"
            or launch.get("reservation_sha256") != hashes[f"{run}/RESERVED.json"]
            or launch.get("deployment_receipt_sha256") != hashes[f"{source}-deployment.json"]
            or launch.get("runner_sha256") != operations.sha(operations.safe(root, f"{run}/runner.py"))
            or any(value.get("cpu_only") is not True for value in (reserved, launch, worker_launch, worker_exit, wrapper_done))
            or reserved.get("cuda_visible_devices") != "" or launch.get("cuda_visible_devices") != ""
            or reserved.get("inherited_campaign_lock") is not True or launch.get("inherited_campaign_lock") is not True
            or type(launch.get("pid")) is not int or launch["pid"] <= 0
            or type(worker_launch.get("pid")) is not int or worker_launch["pid"] <= 0
            or worker_launch.get("pid") != worker_exit.get("pid")
            or worker_launch.get("pid") != audit_reservation.get("pid")
            or worker_launch.get("command") != operations.auditor_command(root)
            or worker_exit.get("command") != worker_launch.get("command")
            or worker_exit.get("started") != worker_launch.get("started")
            or type(worker_exit.get("exit_code")) is not int or worker_exit.get("exit_code") != 0
            or wrapper_done.get("status") != "complete" or wrapper_done.get("task") != "final-cpu-audit"
            or type(wrapper_done.get("exit_code")) is not int or wrapper_done.get("exit_code") != 0
            or wrapper_done.get("proof_sha256") != hashes[f"{audits}/final-cpu-audit.json"]
            or wrapper_done.get("audit_done_sha256") != hashes[f"{audits}/DONE.json"]):
        raise ValueError("fresh-final CPU wrapper process/receipt chain differs")
    times = [deployment.get("started"), deployment.get("finished"), reserved.get("started"),
             worker_launch.get("started"), audit_reservation.get("time"),
             worker_exit.get("finished"), wrapper_done.get("finished")]
    if any(not finite_time(value) for value in times) or times != sorted(times):
        raise ValueError("fresh-final CPU receipt chronology differs")
    if (type(reserved.get("lock_inode")) is not int or reserved["lock_inode"] <= 0
            or audit_reservation.get("lock_inode") != reserved["lock_inode"]
            or launch.get("lock_inode") != reserved["lock_inode"]):
        raise ValueError("fresh-final CPU inherited lock receipt differs")
    verify_proof(proof, audit_done, audit_reservation, hashes, case_ids)
    for name, value in values.items():
        metadata_only(value, case_ids)
    if (any(operations.sha(operations.safe(root, name)) != digest for name, digest in hashes.items())
            or operations.verify_final(root) != terminal or operations.source_binding(root) != binding):
        raise ValueError("fresh-final CPU immutable evidence changed during collection")
    result.update(complete=True, files={name: {"sha256": hashes[name], "bytes": len(raw),
                                             "base64": base64.b64encode(raw).decode()}
                                       for name, raw in payloads.items()})
    return result


def install_bundle(result: dict[str, Any], evidence: Path) -> Path:
    operations.require_pins()
    files = result.get("files")
    if (result.get("complete") is not True or result.get("kind") != "completed_fresh_final_cpu_audit"
            or result.get("remote_root") != operations.ROOT or result.get("logs_transferred") is not False
            or result.get("private_payloads_transferred") is not False
            or not isinstance(files, dict) or set(files) != allowed_files()):
        raise ValueError("fresh-final CPU transfer is incomplete or not allowlisted")
    cases = existing_case_ids(evidence)
    decoded: dict[str, bytes] = {}
    for relative, item in files.items():
        raw = base64.b64decode(item["base64"], validate=True)
        if (hashlib.sha256(raw).hexdigest() != item["sha256"]
                or type(item["bytes"]) is not int or len(raw) != item["bytes"]):
            raise ValueError("fresh-final CPU transfer digest/size differs")
        if relative == f"{operations.SOURCE}/{operations.AUDITOR}":
            if item["sha256"] != operations.AUDITOR_SHA256:
                raise ValueError("fresh-final CPU transferred source differs")
        else:
            metadata_only(json.loads(raw), cases)
        path = operations.safe(evidence, relative)
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("preserve different existing CPU evidence")
        decoded[relative] = raw
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in decoded.items()}
    source = operations.SOURCE
    manifest = json.loads(decoded[f"{source}/deployment-manifest.json"])
    if (hashes[f"{source}/deployment-manifest.json"] != operations.MANIFEST_SHA256
            or manifest != {"version": source, "files": {operations.AUDITOR: operations.AUDITOR_SHA256}}):
        raise ValueError("fresh-final CPU transfer source manifest differs")
    audits = operations.AUDITS
    verify_proof(json.loads(decoded[f"{audits}/final-cpu-audit.json"]),
                 json.loads(decoded[f"{audits}/DONE.json"]),
                 json.loads(decoded[f"{audits}/final-cpu-audit-RESERVED.json"]), hashes, cases)
    receipt = {
        "schema_version": "scale72-expanded-facts-fresh-final-cpu-transfer/v1",
        "kind": "completed_fresh_final_cpu_audit", "remote_root": operations.ROOT,
        "collector_sha256": operations.sha(Path(__file__)),
        "operations_utility_sha256": operations.sha(Path(operations.__file__)),
        "artifact_sha256": hashes, "artifact_bytes": {name: len(raw) for name, raw in decoded.items()},
        "private_final_text_transferred": False, "private_token_arrays_transferred": False,
        "checkpoint_or_tensor_payloads_transferred": False, "logs_transferred": False,
        "case_ids_already_in_final_results_transferred": True,
        "one_way_base_and_identity_hashes_transferred": True, "public_auditor_source_transferred": True,
    }
    receipt_path = operations.safe(evidence, f"{operations.RUN}-transfer.json")
    receipt_raw = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
    if receipt_path.exists() and receipt_path.read_bytes() != receipt_raw:
        raise ValueError("preserve different existing CPU transfer receipt")
    for name, raw in {**decoded, receipt_path.name: receipt_raw}.items():
        path = operations.safe(evidence, name)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)
    return receipt_path


def remote_script() -> str:
    operations.require_pins()
    script = (operations.remote_prelude() + "\nimport math,sys\noperations=sys.modules[__name__]\n"
              + "\n".join(inspect.getsource(function) for function in (
                  allowed_files, is_sha, metadata_only, existing_case_ids, safe_receipt_summary,
                  finite_time, verify_proof, collect))
              + "\nprint(json.dumps(collect(Path(ROOT)),sort_keys=True,allow_nan=False))\n")
    compile(script, "fresh-final-cpu-collector", "exec")
    return script


def main() -> None:
    operations.require_pins()
    result = operations.host_ops.ssh_transport(remote_script(), 900)
    evidence = HERE / "remote-evidence"
    if result.get("complete") is True:
        result["transfer_manifest"] = str(install_bundle(result, evidence))
    result["retrieved_files"] = sorted(result.pop("files"))
    snapshot = evidence / "snapshots" / f"{operations.RUN}-status-{time.time_ns()}.json"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    operations.write(snapshot, result)
    print(json.dumps({"snapshot": str(snapshot), "complete": result["complete"],
                      "receipts": result["receipts"], "retrieved_files": result["retrieved_files"]}, indent=2))


if __name__ == "__main__":
    main()
