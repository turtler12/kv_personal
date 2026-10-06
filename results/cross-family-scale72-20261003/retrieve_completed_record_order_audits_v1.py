"""Read status and retrieve only completed CPU audit receipts, never input data."""
from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
import time
from typing import Any

import retrieve_record_order_training_v1 as transfer

HERE = Path(__file__).resolve().parent
SOURCE = "completed-record-order-audit-src-v1"
RUN = "completed-record-order-cpu-audit-run-v1"
AUDITS = "record-order-evaluation-v1/audits-v1"
EVALUATION = "record-order-evaluation-v1"
MANIFEST_SHA = "b99cd03330e73e01c8886f268425cd64cc114d8614d8400cc3c723f9f0f0f669"
EVALUATION_MANIFEST_SHA = "5b70c9697b8556ff4fcf876e84a8b6d20cb96f84debd2e6d05b8557ff02d9fbc"
TRAINING_MANIFEST_SHA = "fc3d560b98b8cb164fdb7e1865c4cf3fe5f14d6267126e51b5d76a7f8bf5ef66"
TRAIN_CONFIG_SHA = "c1a468265c3c8241c66c8b15676d3512546bb05ba31b5f5ccf584ea9abc260c5"
FILES = {
    "run_completed_record_order_audits_v1.py": "494a546f43bf4b40187f5e0f6b335eeae0d522edccd16ce4abcd2f74397c8638",
    "run_completed_record_order_decode_audit_v1.py": "423b7d85c80a45df8fd6d44341a1c90a076a600b0c0909dc00103b9ad32b3ee2",
}
ALLOWED = {
    "completed-record-order-audit-src-v1/deployment-manifest.json",
    "completed-record-order-audit-src-v1-deployment.json",
    *(f"{RUN}/{name}" for name in ("RESERVED.json", "launch.json", "DONE.json",
      "tokenizer-checkpoints-launch.json", "tokenizer-checkpoints-exit.json",
      "decode-launch.json", "decode-exit.json")),
    *(f"{AUDITS}/{name}" for name in ("development-tokenizer-audit.json",
      "checkpoint-hash-validation.json", "completed-cpu-audits.json",
      "generated-token-decode-audit.json", "completed-cpu-audits-RESERVED.json",
      "generated-token-decode-audit-RESERVED.json")),
}


def verify_completion(root: Path, receipts: dict[str, Any]) -> dict[str, str]:
    final_paths = [f"{EVALUATION}/final"] + [f"{EVALUATION}-final{suffix}" for suffix in (
        "-supervisor.json", "-exit.json", "-FAILED.json", ".log", "-supervisor.log",
        "-launch.json", "-launch-reserved.json", "-launch-FAILED.json",
    )]
    if any(transfer.safe_path(root, name).exists() for name in final_paths):
        raise ValueError("development-only CPU retrieval refuses final artifacts")
    manifest_name = f"{SOURCE}/deployment-manifest.json"
    manifest = transfer.read_json(root, manifest_name)
    if (transfer.file_hash(root, manifest_name) != MANIFEST_SHA
            or manifest != {"version": SOURCE, "files": FILES}
            or any(transfer.file_hash(root, f"{SOURCE}/{name}") != digest for name, digest in FILES.items())
            or transfer.file_hash(root, "record-order-evaluation-src-v1/deployment-manifest.json") != EVALUATION_MANIFEST_SHA
            or transfer.file_hash(root, "record-order-src-v1/deployment-manifest.json") != TRAINING_MANIFEST_SHA):
        raise ValueError("completed CPU source manifest differs")
    supervisor_name = f"{EVALUATION}-development-supervisor.json"
    exit_name, done_name = f"{EVALUATION}-development-exit.json", f"{EVALUATION}/development/DONE.json"
    supervisor, exit_record = transfer.read_json(root, supervisor_name), transfer.read_json(root, exit_name)
    exits = {"development_rejected": 2, "development_complete_independent_audit_pending": 0}
    if (supervisor.get("status") not in exits or supervisor.get("phase") != "development"
            or supervisor.get("campaign") != EVALUATION
            or supervisor.get("source_version") != "record-order-evaluation-src-v1"
            or supervisor.get("evaluation_source_manifest_sha256") != EVALUATION_MANIFEST_SHA
            or supervisor.get("training_source_manifest_sha256") != TRAINING_MANIFEST_SHA
            or supervisor.get("verified_training", {}).get("candidate") != "record-order-v1"
            or supervisor.get("verified_training", {}).get("config_sha256") != TRAIN_CONFIG_SHA
            or transfer.file_hash(root, "record-order-v1/config.json") != TRAIN_CONFIG_SHA
            or supervisor.get("verified_training", {}).get("train_done_sha256") != transfer.file_hash(root, "record-order-v1/train/DONE.json")
            or supervisor.get("completed") != [exit_record]
            or exit_record.get("stage") != "development"
            or type(exit_record.get("exit_code")) is not int
            or exit_record["exit_code"] != exits[supervisor["status"]]
            or exit_record.get("done_sha256") != transfer.file_hash(root, done_name)):
        raise ValueError("CPU audit terminal development binding differs")
    deployment = transfer.read_json(root, f"{SOURCE}-deployment.json")
    if (deployment.get("manifest_sha256") != MANIFEST_SHA or deployment.get("files") != FILES
            or deployment.get("completed_evaluation_supervisor_sha256") != transfer.file_hash(root, supervisor_name)):
        raise ValueError("CPU audit deployment binding differs")
    for name in ("RESERVED.json", "launch.json"):
        record = transfer.read_json(root, f"{RUN}/{name}")
        if (record.get("source_manifest_sha256") != MANIFEST_SHA
                or record.get("cpu_only") is not True
                or record.get("completed_evaluation_supervisor_sha256") != transfer.file_hash(root, supervisor_name)
                or record.get("runner_sha256") != transfer.file_hash(root, f"{RUN}/runner.py")):
            raise ValueError("CPU audit wrapper source binding differs")
    previous = 0.0
    for task, filename in (("tokenizer-checkpoints", "run_completed_record_order_audits_v1.py"),
                           ("decode", "run_completed_record_order_decode_audit_v1.py")):
        launch = transfer.read_json(root, f"{RUN}/{task}-launch.json")
        terminal = receipts[f"{task}-exit.json"]
        started, finished = terminal.get("started"), terminal.get("finished")
        if (launch.get("command") != [str(root / "runtime-v2/bin/python"), "-u", str(root / SOURCE / filename)]
                or type(terminal.get("pid")) is not int or terminal["pid"] <= 0
                or launch.get("pid") != terminal["pid"] or launch.get("started") != started
                or type(started) not in (int, float) or type(finished) not in (int, float)
                or not math.isfinite(started) or not math.isfinite(finished)
                or not previous < started < finished):
            raise ValueError("CPU audit sequential task receipt differs")
        previous = finished
    finished = receipts["DONE.json"].get("finished")
    if type(finished) not in (int, float) or not math.isfinite(finished) or finished < previous:
        raise ValueError("CPU audit wrapper completion time differs")
    return {name: transfer.file_hash(root, name) for name in (supervisor_name, exit_name, done_name)}


def collect(root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"remote_root": str(root), "complete": False, "kind": "completed_cpu_audits",
                              "time": time.time(), "files": {}, "receipts": {}, "logs": {}}
    for name in ("launch.json", "tokenizer-checkpoints-exit.json", "decode-exit.json", "DONE.json"):
        if transfer.safe_path(root, f"{RUN}/{name}").is_file():
            result["receipts"][name] = transfer.read_json(root, f"{RUN}/{name}")
    for name in ("runner.log", "tokenizer-checkpoints.log", "decode.log"):
        path = transfer.safe_path(root, f"{RUN}/{name}")
        if path.is_file():
            result["logs"][name] = path.read_text()[-4000:]
    if "DONE.json" not in result["receipts"]:
        return result
    receipts = result["receipts"]
    if (receipts["DONE.json"].get("tasks") != ["tokenizer-checkpoints", "decode"]
            or any(type(receipts.get(name, {}).get("exit_code")) is not int or receipts[name]["exit_code"] != 0
                   for name in ("DONE.json", "tokenizer-checkpoints-exit.json", "decode-exit.json"))):
        raise ValueError("CPU audit runner completion differs")
    if (transfer.safe_path(root, f"{RUN}/FAILED.json").exists()
            or any(transfer.safe_path(root, f"{AUDITS}/{name}-FAILED.json").exists()
                   for name in ("completed-cpu-audits", "generated-token-decode-audit"))):
        raise ValueError("CPU audit failure evidence present")
    anchors = {name: transfer.file_hash(root, name) for name in ALLOWED}
    anchors.update(verify_completion(root, receipts))
    proofs = {}
    for name, schema in {
        "development-tokenizer-audit.json": "scale72-record-order-development-tokenizer-audit/v1",
        "checkpoint-hash-validation.json": "scale72-record-order-checkpoint-hash-validation/v1",
        "completed-cpu-audits.json": "scale72-record-order-completed-cpu-audits/v1",
        "generated-token-decode-audit.json": "scale72-record-order-generated-token-decode-audit/v1",
    }.items():
        proof = transfer.read_json(root, f"{AUDITS}/{name}")
        reservation = "generated-token-decode-audit" if name == "generated-token-decode-audit.json" else "completed-cpu-audits"
        if (proof.get("schema_version") != schema
                or proof.get("validation_passed") is not True or proof.get("cpu_only") is not True
                or proof.get("campaign") != EVALUATION
                or proof.get("source_version") != SOURCE or proof.get("source_manifest_sha256") != MANIFEST_SHA
                or proof.get("audit_source_sha256") != FILES
                or proof.get("attempt_reservation_sha256") != transfer.file_hash(root, f"{AUDITS}/{reservation}-RESERVED.json")):
            raise ValueError("CPU audit proof did not pass")
        proofs[name] = proof
    completed, decoded = proofs["completed-cpu-audits.json"], proofs["generated-token-decode-audit.json"]
    augmentation = completed.get("record_order_augmentation_validation")
    if (not isinstance(augmentation, dict) or augmentation.get("validation_passed") is not True
            or augmentation.get("private_arrays_rehashed_on_original_host") is not True
            or augmentation.get("private_arrays_transferred") is not False
            or augmentation.get("private_arrays_emitted") is not False
            or any(proof.get("record_order_augmentation_validation") != augmentation for proof in proofs.values())
            or any(proof.get("final_data_bytes_read") is not False for proof in (
                proofs["development-tokenizer-audit.json"], completed, decoded))
            or any(proof.get("final_completed") is not False or proof.get("final_supervisor_sha256") is not None
                   for proof in (completed, decoded))
            or completed.get("tokenizer_audit_sha256") != transfer.file_hash(root, f"{AUDITS}/development-tokenizer-audit.json")
            or completed.get("checkpoint_hash_audit_sha256") != transfer.file_hash(root, f"{AUDITS}/checkpoint-hash-validation.json")
            or decoded.get("artifact_sha256", {}).get("completed_cpu_audits") != transfer.file_hash(root, f"{AUDITS}/completed-cpu-audits.json")
            or completed.get("evaluation_source_manifest_sha256") != EVALUATION_MANIFEST_SHA
            or completed.get("training_source_manifest_sha256") != TRAINING_MANIFEST_SHA):
        raise ValueError("CPU audit aggregate proof binding differs")
    result["files"] = transfer.bundle_files(root, ALLOWED)
    if (any(transfer.file_hash(root, name) != expected for name, expected in anchors.items())
            or any(result["files"][name]["sha256"] != anchors[name] for name in ALLOWED)):
        raise ValueError("completed CPU audit changed during retrieval")
    result["complete"] = True
    return result


def remote_script() -> str:
    constants = {"SOURCE": SOURCE, "RUN": RUN, "AUDITS": AUDITS, "ALLOWED": ALLOWED,
                 "EVALUATION": EVALUATION, "MANIFEST_SHA": MANIFEST_SHA, "FILES": FILES,
                 "EVALUATION_MANIFEST_SHA": EVALUATION_MANIFEST_SHA, "TRAINING_MANIFEST_SHA": TRAINING_MANIFEST_SHA,
                 "TRAIN_CONFIG_SHA": TRAIN_CONFIG_SHA}
    extra = ("import sys,math\ntransfer=sys.modules[__name__]\n"
             + "\n".join(f"{key}={value!r}" for key, value in constants.items()) + "\n"
             + inspect.getsource(verify_completion) + "\n" + inspect.getsource(collect))
    return transfer.remote_script("collect", extra)


def main() -> None:
    result = transfer.run_remote(remote_script())
    if result["complete"]:
        transfer.install_bundle(result, HERE / "remote-evidence", ALLOWED,
                                "record-order-evaluation-v1-cpu-audits-transfer.json", Path(__file__))
    result["retrieved_files"] = sorted(result.pop("files"))
    output = HERE / "remote-evidence/snapshots" / f"record-order-cpu-audits-{time.time_ns()}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
