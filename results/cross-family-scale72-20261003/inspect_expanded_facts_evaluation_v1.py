"""Inspect and retrieve only a completed expanded-facts development evaluation."""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import re
import time
from typing import Any

import retrieve_record_order_training_v1 as transfer


HERE = Path(__file__).resolve().parent
EVALUATION = "expanded-facts-evaluation-v1"
EVAL_SOURCE = "expanded-facts-evaluation-src-v1"
EVAL_SOURCE_SHA256: str | None = "d9a79e658128c45d30eb6d66d928b7465dd17eb163ea62a422ffa983e26d2128"
TRAIN_CANDIDATE = "expanded-facts-v1"
TRAIN_SOURCE_SHA256 = "2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d"
TRAIN_CONFIG_SHA256: str | None = "8500fad33f853f4480bc009a8cc34079d3a4e6c0e16cd2e21f9bb7d9abfcf1dd"
TRAIN_DONE_SHA256: str | None = "67788263f74a529f0074b7763c1c5d168695da89095c649603ecdaaf020da524"
TRAIN_CHECKPOINT_SHA256: dict[str, str | None] = {
    "step-00000.pt": "98c81b9346a094b091bb262bd2dbfbd2eb8d124d13dfe983893945f1a1b4e21c",
    "step-00128.pt": "9027ed70c790ab3ac624c08c50b1fe8e39f3ab7c1af7e66c8cf6d2aaa77f52fe",
    "step-00256.pt": "315091c912b3af01d31628e1baa330a04890409d7b91c47758c3f2c3c53f3fd3",
    "step-00384.pt": "d6f03bba085f611f434e4fabfee25946bb2c44c0934d564bfca98c3b195922f8",
    "step-00512.pt": "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2",
}
TRAIN_PROOF_SHA256: dict[str, str | None] = {
    "training-identity-registry-v1/DONE.json": "8be4c834cb8673314864dc25d866c0c4dfb070545639c28b2825ce2d158318bf",
    "expanded-facts-v1/prepare/DONE.json": "74b0b54341003c9663d697bbd6b5e2526aa9edf6b7baef784f49873557c89581",
    "expanded-facts-v1/prepare/independent-audit.json": "732dc13731405c1d97351c24e56ca963d6c430505f8f3c70be9ea4b526d26195",
    "expanded-facts-v1/smoke/DONE.json": "224674027ccabeb652101604354b8e64623667eb8d234dcbd0583b3f53638722",
    "expanded-facts-v1-supervisor.json": "71c3edabebf98ef0cdebcf97f7fec282112796717ff9be578063df1836fa5845",
    "expanded-facts-v1-registry-exit.json": "ecfb6d2f37ab91269f2f3a20cd445b4f2abefc8b2ba635b40072e6a4b3c129d0",
    "expanded-facts-v1-prepare-exit.json": "b0def0fde10ef3665572d107c4bdd6982cf0def66755f6f8d34a9b8173dd34c7",
    "expanded-facts-v1-audit-exit.json": "07df5f42d0bd12bc01aec9106caf6f2359a1a6fed8b23e706a5dc33e81f48589",
    "expanded-facts-v1-smoke-exit.json": "80b4bfa2095234f930cba4f6696f789d67d3b5c5d7a546cecd072bb87c435893",
    "expanded-facts-v1-train-exit.json": "edfce4c8cb4482c4dbe7c5f94934ed3416bdf6269d856a1db358cc51cf83cd22",
}
TERMINAL_STATUSES = {
    "development_rejected": (2, False, "REJECTED.json"),
    "development_complete_independent_audit_pending": (0, True, "ACCEPTED.json"),
}
SAFE_RECEIPT_STRING_FIELDS = ("status", "stage", "phase")
SAFE_RECEIPT_INT_FIELDS = ("pid", "worker_pid")
SAFE_PROGRESS_STRING_FIELDS = ("status", "stage", "phase")
SAFE_PROGRESS_INT_FIELDS = ("step", "checkpoint_step", "completed", "total", "cases", "rows")


def require_pins() -> None:
    expected = {f"step-{step:05d}.pt" for step in (0, 128, 256, 384, 512)}
    expected_proofs = {
        "training-identity-registry-v1/DONE.json", "expanded-facts-v1/prepare/DONE.json",
        "expanded-facts-v1/prepare/independent-audit.json", "expanded-facts-v1/smoke/DONE.json",
        "expanded-facts-v1-supervisor.json",
        *{f"expanded-facts-v1-{stage}-exit.json"
          for stage in ("registry", "prepare", "audit", "smoke", "train")},
    }
    values = (EVAL_SOURCE_SHA256, TRAIN_CONFIG_SHA256, TRAIN_DONE_SHA256,
              *TRAIN_CHECKPOINT_SHA256.values(), *TRAIN_PROOF_SHA256.values())
    if (set(TRAIN_CHECKPOINT_SHA256) != expected or set(TRAIN_PROOF_SHA256) != expected_proofs
            or any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
                   for value in values)):
        raise RuntimeError("expanded-facts evaluation immutable pins are unresolved")


def evaluation_files(verdict: str) -> set[str]:
    if verdict not in {"ACCEPTED.json", "REJECTED.json"}:
        raise ValueError("unexpected development verdict")
    stage = f"{EVALUATION}/development"
    return {
        f"{EVAL_SOURCE}/deployment-manifest.json", f"{EVALUATION}/provenance.json",
        f"{EVALUATION}-development-supervisor.json", f"{EVALUATION}-development-exit.json",
        f"{stage}/DONE.json", f"{stage}/selection.json", f"{stage}/paired-summary.json",
        f"{stage}/paired-rows.jsonl", f"{stage}/warmup-8k.json", f"{stage}/{verdict}",
    } | {f"{stage}/selection-step-{step:05d}{suffix}"
         for step in (0, 128, 256, 384, 512) for suffix in (".jsonl", ".summary.json")}


def safe_receipt_summary(raw: bytes, receipt: Any) -> dict[str, Any]:
    if not isinstance(receipt, dict):
        raise ValueError("evaluation supervisor receipt must be an object")
    summary = {key: receipt[key] for key in SAFE_RECEIPT_STRING_FIELDS
               if type(receipt.get(key)) is str}
    summary.update({key: receipt[key] for key in SAFE_RECEIPT_INT_FIELDS
                    if type(receipt.get(key)) is int})
    summary["sha256"] = hashlib.sha256(raw).hexdigest()
    summary["has_error"] = any(key in receipt for key in ("error", "traceback", "error_type", "error_sha256"))
    return summary


def safe_progress_summary(raw: bytes) -> dict[str, Any] | None:
    try:
        row = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(row, dict):
        raise ValueError("evaluation progress row must be an object")
    summary = {key: row[key] for key in SAFE_PROGRESS_STRING_FIELDS if type(row.get(key)) is str}
    summary.update({key: row[key] for key in SAFE_PROGRESS_INT_FIELDS if type(row.get(key)) is int})
    summary["sha256"] = hashlib.sha256(raw).hexdigest()
    return summary


def refuse_conflicts(root: Path) -> None:
    paths = [f"{EVALUATION}/final", f"{EVALUATION}-final-supervisor.json",
             f"{EVALUATION}-final-exit.json", f"{EVALUATION}-final-FAILED.json",
             f"{EVALUATION}-development-FAILED.json"]
    if any(transfer.safe_path(root, name).exists() for name in paths):
        raise ValueError("conflicting final or failed evaluation artifact")


def collect_evaluation(root: Path) -> dict[str, Any]:
    require_pins()
    refuse_conflicts(root)
    supervisor_name = f"{EVALUATION}-development-supervisor.json"
    supervisor_path = transfer.safe_path(root, supervisor_name)
    supervisor_raw = supervisor_path.read_bytes() if supervisor_path.is_file() else b"{}"
    receipt = json.loads(supervisor_raw)
    result: dict[str, Any] = {
        "kind": "development", "complete": False, "time": time.time(), "remote_root": str(root),
        "supervisor": safe_receipt_summary(supervisor_raw, receipt), "files": {}, "logs": {}, "progress": [],
    }
    for name in (f"{EVALUATION}-launcher.log", f"{EVALUATION}-development-supervisor.log"):
        path = transfer.safe_path(root, name)
        if path.is_file():
            result["logs"][name] = {"bytes": path.stat().st_size,
                                     "sha256": transfer.file_hash(root, name)}
    progress = transfer.safe_path(root, f"{EVALUATION}/progress.jsonl")
    if progress.is_file():
        with progress.open("rb") as stream:
            stream.seek(max(0, progress.stat().st_size - 2400))
            for line in stream.read().splitlines()[-3:]:
                summary = safe_progress_summary(line)
                if summary is not None:
                    result["progress"].append(summary)
    stage = f"{EVALUATION}/development"
    done_name = f"{stage}/DONE.json"
    status = receipt.get("status")
    if status not in TERMINAL_STATUSES or not transfer.safe_path(root, done_name).is_file():
        return result
    if any(key in receipt for key in ("error", "traceback", "error_type", "error_sha256", "traceback_sha256")):
        raise ValueError("terminal evaluation receipt carries failure metadata")
    assert EVAL_SOURCE_SHA256 is not None
    assert TRAIN_CONFIG_SHA256 is not None
    assert TRAIN_DONE_SHA256 is not None
    manifest_name = f"{EVAL_SOURCE}/deployment-manifest.json"
    verified = receipt.get("verified_training")
    stage_receipts = {
        stage: TRAIN_PROOF_SHA256[f"expanded-facts-v1-{stage}-exit.json"]
        for stage in ("registry", "prepare", "audit", "smoke", "train")
    }
    if (transfer.file_hash(root, manifest_name) != EVAL_SOURCE_SHA256
            or any(transfer.file_hash(root, name) != digest
                   for name, digest in TRAIN_PROOF_SHA256.items())
            or not isinstance(verified, dict) or verified.get("candidate") != TRAIN_CANDIDATE
            or verified.get("config_sha256") != TRAIN_CONFIG_SHA256
            or verified.get("train_done_sha256") != TRAIN_DONE_SHA256
            or verified.get("checkpoint_sha256") != TRAIN_CHECKPOINT_SHA256
            or verified.get("preparation_audit_sha256")
            != TRAIN_PROOF_SHA256["expanded-facts-v1/prepare/independent-audit.json"]
            or verified.get("training_supervisor_sha256")
            != TRAIN_PROOF_SHA256["expanded-facts-v1-supervisor.json"]
            or verified.get("training_stage_receipts_sha256") != stage_receipts):
        raise ValueError("frozen evaluation source or training proof differs")
    code, accepted, verdict_name = TERMINAL_STATUSES[status]
    done = transfer.read_json(root, done_name)
    completed = receipt.get("completed")
    exit_name = f"{EVALUATION}-development-exit.json"
    exit_record = transfer.read_json(root, exit_name)
    accepted_value = done.get("accepted")
    if (type(exit_record.get("exit_code")) is not int or type(done.get("exit_code")) is not int
            or type(accepted_value) is not bool):
        raise ValueError("completed development terminal scalar types differ")
    other_verdict = "REJECTED.json" if verdict_name == "ACCEPTED.json" else "ACCEPTED.json"
    if (not transfer.safe_path(root, f"{stage}/{verdict_name}").is_file()
            or transfer.safe_path(root, f"{stage}/{other_verdict}").exists()):
        raise ValueError("development verdict markers are not mutually exclusive")
    if (receipt.get("campaign") != EVALUATION or receipt.get("phase") != "development"
            or receipt.get("training_campaign") != TRAIN_CANDIDATE
            or receipt.get("source_version") != EVAL_SOURCE
            or receipt.get("training_source_manifest_sha256") != TRAIN_SOURCE_SHA256
            or receipt.get("evaluation_source_manifest_sha256") != EVAL_SOURCE_SHA256
            or receipt.get("final_data_used") is not False
            or not isinstance(completed, list) or completed != [exit_record]
            or exit_record.get("stage") != "development" or exit_record.get("exit_code") != code
            or exit_record.get("done_sha256") != transfer.file_hash(root, done_name)
            or accepted_value is not accepted or done.get("exit_code") != code
            or done.get("raw_rows") != 3840 or done.get("verdict") != verdict_name
            or done.get("acceptance_gates_nonempty") is not True):
        raise ValueError("completed development terminal receipt differs")
    bindings = {
        "selection_sha256": f"{stage}/selection.json",
        "paired_rows_sha256": f"{stage}/paired-rows.jsonl",
        "paired_summary_sha256": f"{stage}/paired-summary.json",
        "verdict_sha256": f"{stage}/{verdict_name}",
    }
    if any(done.get(field) != transfer.file_hash(root, name) for field, name in bindings.items()):
        raise ValueError("completed development artifact hash differs")
    files = evaluation_files(verdict_name)
    result["files"] = transfer.bundle_files(root, files)
    if len(transfer.safe_path(root, f"{stage}/paired-rows.jsonl").read_text().splitlines()) != 3840:
        raise ValueError("paired results are incomplete")
    for step in (0, 128, 256, 384, 512):
        name = f"{stage}/selection-step-{step:05d}.jsonl"
        if len(transfer.safe_path(root, name).read_text().splitlines()) != 512:
            raise ValueError("selection results are incomplete")
    anchors = {supervisor_name: hashlib.sha256(supervisor_raw).hexdigest(),
               exit_name: transfer.file_hash(root, exit_name), done_name: transfer.file_hash(root, done_name),
               manifest_name: EVAL_SOURCE_SHA256}
    if any(result["files"][name]["sha256"] != digest for name, digest in anchors.items()):
        raise ValueError("development completion changed while collecting")
    result.update(complete=True, verdict=verdict_name)
    return result


def evaluation_remote_script() -> str:
    names = ("EVALUATION", "EVAL_SOURCE", "EVAL_SOURCE_SHA256", "TRAIN_CANDIDATE",
             "TRAIN_SOURCE_SHA256", "TRAIN_CONFIG_SHA256", "TRAIN_DONE_SHA256",
             "TRAIN_CHECKPOINT_SHA256", "TRAIN_PROOF_SHA256", "TERMINAL_STATUSES", "SAFE_RECEIPT_STRING_FIELDS",
             "SAFE_RECEIPT_INT_FIELDS", "SAFE_PROGRESS_STRING_FIELDS", "SAFE_PROGRESS_INT_FIELDS")
    extra = ("import hashlib,re,sys\ntransfer=sys.modules[__name__]\n"
             + "\n".join(f"{name}={globals()[name]!r}" for name in names) + "\n"
             + "\n".join(inspect.getsource(function) for function in
                         (require_pins, evaluation_files, safe_receipt_summary,
                          safe_progress_summary, refuse_conflicts, collect_evaluation)))
    return transfer.remote_script("collect_evaluation", extra)


def main() -> None:
    require_pins()  # Resolve locally before SSH or any remote reads.
    result = transfer.run_remote(evaluation_remote_script())
    evidence = HERE / "remote-evidence"
    if result["complete"]:
        manifest = transfer.install_bundle(
            result, evidence, evaluation_files(result["verdict"]),
            f"{EVALUATION}-completed-transfer.json", Path(__file__))
        result["transfer_manifest"] = str(manifest)
    result["retrieved_sha256"] = {
        name: item["sha256"] for name, item in result.pop("files").items()
    }
    snapshot = evidence / "snapshots" / f"{EVALUATION}-status-{time.time_ns()}.json"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    with snapshot.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"snapshot": str(snapshot), "complete": result["complete"],
                      "status": result["supervisor"].get("status"),
                      "progress": result["progress"],
                      "retrieved_files": sorted(result["retrieved_sha256"])}, indent=2))


if __name__ == "__main__":
    main()
