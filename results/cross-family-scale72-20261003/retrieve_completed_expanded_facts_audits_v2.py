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
SOURCE = "completed-expanded-facts-audit-src-v1"
RUN = "completed-expanded-facts-cpu-audit-run-v1"
AUDITS = "expanded-facts-evaluation-v1/audits-v1"
EVALUATION = "expanded-facts-evaluation-v1"
MANIFEST_SHA: str | None = '089c19556dc6d3d7705ee4154183c0b70791927a5610df9fb0a97bed070635f5'
EVALUATION_MANIFEST_SHA: str | None = 'd9a79e658128c45d30eb6d66d928b7465dd17eb163ea62a422ffa983e26d2128'
TRAINING_MANIFEST_SHA = "2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d"
TRAIN_CONFIG_SHA: str | None = '8500fad33f853f4480bc009a8cc34079d3a4e6c0e16cd2e21f9bb7d9abfcf1dd'
TRAIN_DONE_SHA: str | None = '67788263f74a529f0074b7763c1c5d168695da89095c649603ecdaaf020da524'
TRAIN_CHECKPOINT_SHA: dict[str, str | None] = {
    "step-00000.pt": "98c81b9346a094b091bb262bd2dbfbd2eb8d124d13dfe983893945f1a1b4e21c",
    "step-00128.pt": "9027ed70c790ab3ac624c08c50b1fe8e39f3ab7c1af7e66c8cf6d2aaa77f52fe",
    "step-00256.pt": "315091c912b3af01d31628e1baa330a04890409d7b91c47758c3f2c3c53f3fd3",
    "step-00384.pt": "d6f03bba085f611f434e4fabfee25946bb2c44c0934d564bfca98c3b195922f8",
    "step-00512.pt": "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
}
FILES: dict[str, str | None] = {'run_completed_expanded_facts_audits_v1.py': '12f56af4a5b5849d35cdeb8c2f977f1b59b6f81ba04174519f0d32c4154f6da7', 'run_completed_expanded_facts_decode_audit_v1.py': 'ddbbc0ed458a732e654b16d3e7d8c87babdd5e813b153ba20d13fa15bbbd14f7'}
ALLOWED = {
    "completed-expanded-facts-audit-src-v1/deployment-manifest.json",
    "completed-expanded-facts-audit-src-v1-deployment.json",
    *(f"{RUN}/{name}" for name in ("RESERVED.json", "launch.json", "DONE.json",
      "tokenizer-checkpoints-launch.json", "tokenizer-checkpoints-exit.json",
      "decode-launch.json", "decode-exit.json")),
    *(f"{AUDITS}/{name}" for name in ("development-tokenizer-audit.json",
      "checkpoint-hash-validation.json", "completed-cpu-audits.json",
      "generated-token-decode-audit.json", "completed-cpu-audits-RESERVED.json",
      "generated-token-decode-audit-RESERVED.json")),
}


def require_pins() -> None:
    checkpoints = TRAIN_CHECKPOINT_SHA
    if (set(FILES) != {"run_completed_expanded_facts_audits_v1.py", "run_completed_expanded_facts_decode_audit_v1.py"}
            or not isinstance(checkpoints, dict)
            or set(checkpoints) != {f"step-{step:05d}.pt" for step in (0, 128, 256, 384, 512)}
            or any(not isinstance(value, str) or len(value) != 64
                   or any(character not in "0123456789abcdef" for character in value)
                   for value in (MANIFEST_SHA, EVALUATION_MANIFEST_SHA, TRAINING_MANIFEST_SHA,
                                 TRAIN_CONFIG_SHA, TRAIN_DONE_SHA, *FILES.values(), *checkpoints.values()))):
        raise ValueError("completed CPU audit source/training pins are unresolved")


def metadata_only(value: Any, location: tuple[str, ...] = ()) -> None:
    """Reject private payload fields; public numeric EOS metadata remains allowed."""
    if isinstance(value, dict):
        private = {"prefix", "wrong_prefix", "suffix", "answer", "wrong_answer", "gold",
                   "case_id", "base_id", "counterfactual_case_id", "context_ids", "case",
                   "input_ids", "source_ids", "target_ids", "token_ids", "generated_ids",
                   "input_text", "labels", "state_dict", "tensors", "schedule", "permutation",
                   "error", "traceback"}
        for key, child in value.items():
            child_location = (*location, key)
            if key in private:
                # This exact proof field is a digest, never schedule contents.
                schedule_digest = (child_location == ("artifact_sha256", "schedule")
                                   and isinstance(child, str) and len(child) == 64
                                   and all(char in "0123456789abcdef" for char in child))
                if not schedule_digest:
                    raise ValueError("private payload fields cannot be transferred")
            metadata_only(child, child_location)
    elif isinstance(value, list):
        for child in value:
            metadata_only(child, (*location, "[]"))
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite CPU audit metadata")


def verify_received_metadata(result: dict[str, Any]) -> None:
    import base64
    files = result.get("files")
    if (result.get("complete") is not True or not isinstance(files, dict)
            or set(files) != ALLOWED or result.get("logs") != {}
            or result.get("logs_transferred") is not False
            or result.get("private_payloads_transferred") is not False):
        raise ValueError("CPU audit transfer contains unapproved payloads")
    metadata_only(result.get("receipts"))
    for item in files.values():
        metadata_only(json.loads(base64.b64decode(item["base64"], validate=True)))


def verify_completion(root: Path, receipts: dict[str, Any]) -> dict[str, str]:
    require_pins()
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
            or transfer.file_hash(root, "expanded-facts-evaluation-src-v1/deployment-manifest.json") != EVALUATION_MANIFEST_SHA
            or transfer.file_hash(root, "expanded-facts-src-v1/deployment-manifest.json") != TRAINING_MANIFEST_SHA):
        raise ValueError("completed CPU source manifest differs")
    supervisor_name = f"{EVALUATION}-development-supervisor.json"
    exit_name, done_name = f"{EVALUATION}-development-exit.json", f"{EVALUATION}/development/DONE.json"
    supervisor, exit_record = transfer.read_json(root, supervisor_name), transfer.read_json(root, exit_name)
    exits = {"development_rejected": 2, "development_complete_independent_audit_pending": 0}
    if (supervisor.get("status") not in exits or supervisor.get("phase") != "development"
            or supervisor.get("campaign") != EVALUATION
            or supervisor.get("source_version") != "expanded-facts-evaluation-src-v1"
            or supervisor.get("evaluation_source_manifest_sha256") != EVALUATION_MANIFEST_SHA
            or supervisor.get("training_source_manifest_sha256") != TRAINING_MANIFEST_SHA
            or supervisor.get("verified_training", {}).get("candidate") != "expanded-facts-v1"
            or supervisor.get("verified_training", {}).get("config_sha256") != TRAIN_CONFIG_SHA
            or transfer.file_hash(root, "expanded-facts-v1/config.json") != TRAIN_CONFIG_SHA
            or transfer.file_hash(root, "expanded-facts-v1/train/DONE.json") != TRAIN_DONE_SHA
            or supervisor.get("verified_training", {}).get("train_done_sha256") != TRAIN_DONE_SHA
            or supervisor.get("verified_training", {}).get("checkpoint_sha256") != TRAIN_CHECKPOINT_SHA
            or transfer.read_json(root, "expanded-facts-v1/train/DONE.json").get("checkpoint_sha256") != TRAIN_CHECKPOINT_SHA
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
    for task, filename in (("tokenizer-checkpoints", "run_completed_expanded_facts_audits_v1.py"),
                           ("decode", "run_completed_expanded_facts_decode_audit_v1.py")):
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
    anchors = {supervisor_name, exit_name, done_name,
               "expanded-facts-evaluation-src-v1/deployment-manifest.json",
               "expanded-facts-src-v1/deployment-manifest.json",
               "expanded-facts-v1/config.json", "expanded-facts-v1/train/DONE.json",
               f"{RUN}/runner.py", *(f"{SOURCE}/{name}" for name in FILES)}
    return {name: transfer.file_hash(root, name) for name in anchors}


def collect(root: Path) -> dict[str, Any]:
    require_pins()
    result: dict[str, Any] = {"remote_root": str(root), "complete": False, "kind": "completed_cpu_audits",
                              "time": time.time(), "files": {}, "receipts": {}, "logs": {},
                              "logs_transferred": False, "private_payloads_transferred": False}
    for name in ("launch.json", "tokenizer-checkpoints-exit.json", "decode-exit.json", "DONE.json"):
        if transfer.safe_path(root, f"{RUN}/{name}").is_file():
            result["receipts"][name] = transfer.read_json(root, f"{RUN}/{name}")
            metadata_only(result["receipts"][name])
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
        "development-tokenizer-audit.json": "scale72-expanded-facts-development-tokenizer-audit/v1",
        "checkpoint-hash-validation.json": "scale72-expanded-facts-checkpoint-hash-validation/v1",
        "completed-cpu-audits.json": "scale72-expanded-facts-completed-cpu-audits/v1",
        "generated-token-decode-audit.json": "scale72-expanded-facts-generated-token-decode-audit/v1",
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
    augmentation = completed.get("expanded_training_preparation_validation")
    if (not isinstance(augmentation, dict)
            or augmentation.get("schema_version") != "scale72-expanded-facts-preparation-rehash/v1"
            or augmentation.get("validation_passed") is not True
            or augmentation.get("private_arrays_rehashed_on_original_host") is not True
            or augmentation.get("private_arrays_transferred") is not False
            or augmentation.get("private_arrays_emitted") is not False
            or any(proof.get("expanded_training_preparation_validation") != augmentation for proof in proofs.values())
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
    for name in ALLOWED:
        metadata_only(transfer.read_json(root, name))
    result["files"] = transfer.bundle_files(root, ALLOWED)
    if (any(transfer.file_hash(root, name) != expected for name, expected in anchors.items())
            or any(result["files"][name]["sha256"] != anchors[name] for name in ALLOWED)):
        raise ValueError("completed CPU audit changed during retrieval")
    result["complete"] = True
    return result


def remote_script() -> str:
    require_pins()
    constants = {"SOURCE": SOURCE, "RUN": RUN, "AUDITS": AUDITS, "ALLOWED": ALLOWED,
                 "EVALUATION": EVALUATION, "MANIFEST_SHA": MANIFEST_SHA, "FILES": FILES,
                 "EVALUATION_MANIFEST_SHA": EVALUATION_MANIFEST_SHA, "TRAINING_MANIFEST_SHA": TRAINING_MANIFEST_SHA,
                 "TRAIN_CONFIG_SHA": TRAIN_CONFIG_SHA, "TRAIN_DONE_SHA": TRAIN_DONE_SHA,
                 "TRAIN_CHECKPOINT_SHA": TRAIN_CHECKPOINT_SHA}
    extra = ("import sys,math\ntransfer=sys.modules[__name__]\n"
             + "\n".join(f"{key}={value!r}" for key, value in constants.items()) + "\n"
             + inspect.getsource(require_pins) + "\n" + inspect.getsource(metadata_only)
             + "\n" + inspect.getsource(verify_completion) + "\n" + inspect.getsource(collect))
    return transfer.remote_script("collect", extra)


def main() -> None:
    result = transfer.run_remote(remote_script())
    if result["complete"]:
        verify_received_metadata(result)
        transfer.install_bundle(result, HERE / "remote-evidence", ALLOWED,
                                "expanded-facts-evaluation-v1-cpu-audits-transfer-v2.json", Path(__file__))
    result["retrieved_files"] = sorted(result.pop("files"))
    output = HERE / "remote-evidence/snapshots" / f"expanded-facts-cpu-audits-v2-{time.time_ns()}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
