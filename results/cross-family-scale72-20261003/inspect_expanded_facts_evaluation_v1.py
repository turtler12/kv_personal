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
EVAL_SOURCE_SHA256: str | None = None
TRAIN_CANDIDATE = "expanded-facts-v1"
TRAIN_SOURCE_SHA256 = "2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d"
TRAIN_CONFIG_SHA256: str | None = None
TRAIN_DONE_SHA256: str | None = None
TRAIN_CHECKPOINT_SHA256: dict[str, str | None] = {
    f"step-{step:05d}.pt": None for step in (0, 128, 256, 384, 512)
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
    values = (EVAL_SOURCE_SHA256, TRAIN_CONFIG_SHA256, TRAIN_DONE_SHA256,
              *TRAIN_CHECKPOINT_SHA256.values())
    if (set(TRAIN_CHECKPOINT_SHA256) != expected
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
    if (transfer.file_hash(root, manifest_name) != EVAL_SOURCE_SHA256
            or not isinstance(verified, dict) or verified.get("candidate") != TRAIN_CANDIDATE
            or verified.get("config_sha256") != TRAIN_CONFIG_SHA256
            or verified.get("train_done_sha256") != TRAIN_DONE_SHA256
            or verified.get("checkpoint_sha256") != TRAIN_CHECKPOINT_SHA256):
        raise ValueError("frozen evaluation source or training proof differs")
    code, accepted, verdict_name = TERMINAL_STATUSES[status]
    done = transfer.read_json(root, done_name)
    completed = receipt.get("completed")
    exit_name = f"{EVALUATION}-development-exit.json"
    exit_record = transfer.read_json(root, exit_name)
    if (receipt.get("campaign") != EVALUATION or receipt.get("phase") != "development"
            or receipt.get("training_campaign") != TRAIN_CANDIDATE
            or receipt.get("source_version") != EVAL_SOURCE
            or receipt.get("training_source_manifest_sha256") != TRAIN_SOURCE_SHA256
            or receipt.get("evaluation_source_manifest_sha256") != EVAL_SOURCE_SHA256
            or receipt.get("final_data_used") is not False
            or not isinstance(completed, list) or completed != [exit_record]
            or exit_record.get("stage") != "development" or exit_record.get("exit_code") != code
            or exit_record.get("done_sha256") != transfer.file_hash(root, done_name)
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
             "TRAIN_CHECKPOINT_SHA256", "TERMINAL_STATUSES", "SAFE_RECEIPT_STRING_FIELDS",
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
