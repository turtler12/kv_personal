"""Inspect development evaluation and retrieve only completed, allowlisted result artifacts."""
from __future__ import annotations

import inspect
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import retrieve_record_order_training_v1 as transfer


HERE = Path(__file__).resolve().parent
EVALUATION = "hardest-record-color-evaluation-v1"
EVAL_SOURCE = "hardest-record-color-evaluation-src-v1"
EVAL_SOURCE_SHA256 = '2b2f9ef460d4079dba3d3e00022e81bbab71ee4ba6c2f453e19c7e9c199ed06f'
TRAIN_CANDIDATE = "hardest-record-color-v1"
TRAIN_SOURCE_SHA256 = "06565608728663d20a3c27aa3e07f6a679faa989eeee91b79dfa0d8e5b761184"
TRAIN_CONFIG_SHA256 = "b9e3a6afe77b6700e1ba3627502c22f1368e0c53cf67ee748c14f2205efae2e3"
TRAIN_DONE_SHA256 = 'aa1aac1c521f9eb0143d35d2b21115c95ce3c202b9dcd8faaa729408297b0c3c'
TRAIN_CHECKPOINT_SHA256 = {
    "step-00000.pt": "00c606e5e845bc4a0260da5638284516e1fcea3f8d97881db5019c84cf0f3db8",
    "step-00032.pt": "5bd31666f1cbcbb6ca0f635ed164ea1a0a27e95a08c29e866b543c1fbd12097c",
    "step-00064.pt": "2a1f949badf237775434b429f11fc62b1799dd7f5e3c5e77737ad8b89d1669d7",
    "step-00096.pt": "e765e262ef457144df08233bb3392078d1f0aaf87f2a568b7f940ccd3bac4425",
    "step-00128.pt": "5495bc4eacd2028bc75fca568210846bc7c0490305d29308bdd2b123b582f266"
}
TERMINAL_STATUSES = {
    "development_rejected": (2, False, "REJECTED.json"),
    "development_complete_independent_audit_pending": (0, True, "ACCEPTED.json"),
}
SAFE_RECEIPT_STRING_FIELDS = ("status", "stage", "phase")
SAFE_RECEIPT_INT_FIELDS = ("pid", "worker_pid")
SAFE_PROGRESS_STRING_FIELDS = ("status", "stage", "phase")
SAFE_PROGRESS_INT_FIELDS = (
    "step", "checkpoint_step", "completed", "total", "cases", "rows",
)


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
         for step in (0, 32, 64, 96, 128) for suffix in (".jsonl", ".summary.json")}


def safe_receipt_summary(raw: bytes, receipt: Any) -> dict[str, Any]:
    if not isinstance(receipt, dict):
        raise ValueError("evaluation supervisor receipt must be an object")
    summary = {key: receipt[key] for key in SAFE_RECEIPT_STRING_FIELDS
               if type(receipt.get(key)) is str}
    summary.update({key: receipt[key] for key in SAFE_RECEIPT_INT_FIELDS
                    if type(receipt.get(key)) is int})
    summary["sha256"] = hashlib.sha256(raw).hexdigest()
    summary["has_error"] = "error" in receipt or "traceback" in receipt
    return summary


def safe_progress_summary(raw: bytes) -> dict[str, Any] | None:
    try:
        row = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(row, dict):
        raise ValueError("evaluation progress row must be an object")
    summary = {key: row[key] for key in SAFE_PROGRESS_STRING_FIELDS
               if type(row.get(key)) is str}
    summary.update({key: row[key] for key in SAFE_PROGRESS_INT_FIELDS
                    if type(row.get(key)) is int})
    summary["sha256"] = hashlib.sha256(raw).hexdigest()
    return summary


def collect_evaluation(root: Path) -> dict[str, Any]:
    supervisor_name = f"{EVALUATION}-development-supervisor.json"
    supervisor_path = transfer.safe_path(root, supervisor_name)
    supervisor_raw = supervisor_path.read_bytes() if supervisor_path.is_file() else b"{}"
    receipt = json.loads(supervisor_raw)
    result: dict[str, Any] = {"kind": "development", "complete": False, "time": time.time(),
                              "remote_root": str(root),
                              "supervisor": safe_receipt_summary(supervisor_raw, receipt),
                              "files": {}, "logs": {}, "progress": []}
    for name in (f"{EVALUATION}-development-supervisor.log", f"{EVALUATION}-development.log"):
        path = transfer.safe_path(root, name)
        if path.is_file():
            result["logs"][name] = {
                "bytes": path.stat().st_size, "sha256": transfer.file_hash(root, name),
            }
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
    unresolved = {
        "evaluation_source_manifest_sha256": EVAL_SOURCE_SHA256,
        "training_config_sha256": TRAIN_CONFIG_SHA256,
        "training_done_sha256": TRAIN_DONE_SHA256,
        "training_checkpoint_sha256": TRAIN_CHECKPOINT_SHA256,
    }
    missing = sorted(name for name, value in unresolved.items() if value is None)
    if missing:
        raise RuntimeError("unresolved immutable evaluation pins: " + ", ".join(missing))
    assert EVAL_SOURCE_SHA256 is not None
    assert TRAIN_CONFIG_SHA256 is not None
    assert TRAIN_DONE_SHA256 is not None
    assert TRAIN_CHECKPOINT_SHA256 is not None
    if set(TRAIN_CHECKPOINT_SHA256) != {
            f"step-{step:05d}.pt" for step in (0, 32, 64, 96, 128)}:
        raise ValueError("frozen five-checkpoint pin set differs")
    anchors = {name: transfer.file_hash(root, name) for name in (supervisor_name, done_name)}
    verified_training = receipt.get("verified_training")
    if (transfer.file_hash(root, f"{EVAL_SOURCE}/deployment-manifest.json") != EVAL_SOURCE_SHA256
            or transfer.file_hash(root, f"{TRAIN_CANDIDATE}/config.json") != TRAIN_CONFIG_SHA256
            or not isinstance(verified_training, dict)
            or verified_training.get("candidate") != TRAIN_CANDIDATE
            or verified_training.get("config_sha256") != TRAIN_CONFIG_SHA256
            or verified_training.get("checkpoint_sha256") != TRAIN_CHECKPOINT_SHA256
            or verified_training.get("train_done_sha256") != transfer.file_hash(
                root, f"{TRAIN_CANDIDATE}/train/DONE.json")
            or verified_training.get("train_done_sha256") != TRAIN_DONE_SHA256):
        raise ValueError("frozen evaluation manifest/training proof differs")
    anchors[f"{EVAL_SOURCE}/deployment-manifest.json"] = EVAL_SOURCE_SHA256
    training_anchors = {f"{TRAIN_CANDIDATE}/config.json": TRAIN_CONFIG_SHA256,
                        f"{TRAIN_CANDIDATE}/train/DONE.json": TRAIN_DONE_SHA256}
    code, accepted, verdict_name = TERMINAL_STATUSES[status]
    done = transfer.read_json(root, done_name)
    completed = receipt.get("completed", [])
    exit_record = transfer.read_json(root, f"{EVALUATION}-development-exit.json")
    if (receipt.get("campaign") != EVALUATION or receipt.get("phase") != "development"
            or receipt.get("training_campaign") != TRAIN_CANDIDATE
            or receipt.get("source_version") != EVAL_SOURCE
            or receipt.get("training_source_manifest_sha256") != TRAIN_SOURCE_SHA256
            or receipt.get("evaluation_source_manifest_sha256") != transfer.file_hash(
                root, f"{EVAL_SOURCE}/deployment-manifest.json")
            or len(completed) != 1 or completed[0] != exit_record
            or exit_record.get("stage") != "development"
            or type(exit_record.get("exit_code")) is not int or exit_record["exit_code"] != code
            or exit_record.get("done_sha256") != anchors[done_name]
            or done.get("accepted") is not accepted or done.get("exit_code") != code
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
    rows = transfer.safe_path(root, f"{stage}/paired-rows.jsonl").read_text().splitlines()
    if len(rows) != 3840:
        raise ValueError("paired results are incomplete")
    for step in (0, 32, 64, 96, 128):
        selection_rows = transfer.safe_path(root, f"{stage}/selection-step-{step:05d}.jsonl")
        if len(selection_rows.read_text().splitlines()) != 512:
            raise ValueError("selection results are incomplete")
    if (any(transfer.file_hash(root, name) != expected for name, expected in training_anchors.items())
            or any(result["files"][name]["sha256"] != done[field]
            for field, name in bindings.items())
            or any(transfer.file_hash(root, name) != expected
                   or result["files"][name]["sha256"] != expected
                   for name, expected in anchors.items())):
        raise ValueError("development completion changed while collecting")
    result.update(complete=True, verdict=verdict_name)
    return result


def evaluation_remote_script() -> str:
    extra = ("import hashlib, sys\ntransfer = sys.modules[__name__]\n"
             + f"EVALUATION = {EVALUATION!r}\nEVAL_SOURCE = {EVAL_SOURCE!r}\n"
             + f"EVAL_SOURCE_SHA256 = {EVAL_SOURCE_SHA256!r}\n"
             + f"TRAIN_CANDIDATE = {TRAIN_CANDIDATE!r}\n"
             + f"TRAIN_SOURCE_SHA256 = {TRAIN_SOURCE_SHA256!r}\n"
             + f"TRAIN_CONFIG_SHA256 = {TRAIN_CONFIG_SHA256!r}\n"
             + f"TRAIN_DONE_SHA256 = {TRAIN_DONE_SHA256!r}\n"
             + f"TRAIN_CHECKPOINT_SHA256 = {TRAIN_CHECKPOINT_SHA256!r}\n"
             + f"TERMINAL_STATUSES = {TERMINAL_STATUSES!r}\n"
             + f"SAFE_RECEIPT_STRING_FIELDS = {SAFE_RECEIPT_STRING_FIELDS!r}\n"
             + f"SAFE_RECEIPT_INT_FIELDS = {SAFE_RECEIPT_INT_FIELDS!r}\n"
             + f"SAFE_PROGRESS_STRING_FIELDS = {SAFE_PROGRESS_STRING_FIELDS!r}\n"
             + f"SAFE_PROGRESS_INT_FIELDS = {SAFE_PROGRESS_INT_FIELDS!r}\n"
             + inspect.getsource(evaluation_files) + "\n"
             + inspect.getsource(safe_receipt_summary) + "\n"
             + inspect.getsource(safe_progress_summary) + "\n"
             + inspect.getsource(collect_evaluation))
    return transfer.remote_script("collect_evaluation", extra)


def main() -> None:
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
    snapshot = evidence / "snapshots" / f"hardest-record-color-evaluation-v1-status-{time.time_ns()}.json"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    with snapshot.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"snapshot": str(snapshot), "complete": result["complete"],
                      "status": result["supervisor"].get("status"),
                      "progress": result["progress"], "hardware": result.get("hardware"),
                      "retrieved_files": sorted(result["retrieved_sha256"])}, indent=2))


if __name__ == "__main__":
    main()
