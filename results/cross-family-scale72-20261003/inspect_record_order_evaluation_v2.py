"""Inspect development evaluation and retrieve only completed, allowlisted result artifacts."""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import time
from typing import Any

import retrieve_record_order_training_v1 as transfer


HERE = Path(__file__).resolve().parent
EVALUATION = "record-order-evaluation-v2"
EVAL_SOURCE = "record-order-evaluation-src-v2"
EVAL_SOURCE_SHA256 = "4455c86b3fd167582504d88b555eb682eeca9ec3175399d3155586c4938944e9"
TERMINAL_STATUSES = {
    "development_rejected": (2, False, "REJECTED.json"),
    "development_complete_independent_audit_pending": (0, True, "ACCEPTED.json"),
}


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


def collect_evaluation(root: Path) -> dict[str, Any]:
    supervisor_name = f"{EVALUATION}-development-supervisor.json"
    receipt = (transfer.read_json(root, supervisor_name)
               if transfer.safe_path(root, supervisor_name).is_file() else {})
    result: dict[str, Any] = {"kind": "development", "complete": False, "time": time.time(),
                              "remote_root": str(root), "supervisor": receipt,
                              "files": {}, "logs": {}, "progress": []}
    for name in (f"{EVALUATION}-development-supervisor.log", f"{EVALUATION}-development.log"):
        path = transfer.safe_path(root, name)
        if path.is_file():
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 2400))
                result["logs"][name] = stream.read().decode(errors="replace")
    progress = transfer.safe_path(root, f"{EVALUATION}/progress.jsonl")
    if progress.is_file():
        with progress.open("rb") as stream:
            stream.seek(max(0, progress.stat().st_size - 2400))
            for line in stream.read().splitlines()[-3:]:
                try:
                    result["progress"].append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    stage = f"{EVALUATION}/development"
    done_name = f"{stage}/DONE.json"
    status = receipt.get("status")
    if status not in TERMINAL_STATUSES or not transfer.safe_path(root, done_name).is_file():
        return result
    anchors = {name: transfer.file_hash(root, name) for name in (supervisor_name, done_name)}
    verified_training = receipt.get("verified_training")
    if (transfer.file_hash(root, f"{EVAL_SOURCE}/deployment-manifest.json") != EVAL_SOURCE_SHA256
            or transfer.file_hash(root, f"{transfer.CANDIDATE}/config.json") != transfer.TRAIN_CONFIG_SHA256
            or not isinstance(verified_training, dict)
            or verified_training.get("candidate") != transfer.CANDIDATE
            or verified_training.get("config_sha256") != transfer.TRAIN_CONFIG_SHA256
            or verified_training.get("train_done_sha256") != transfer.file_hash(
                root, f"{transfer.CANDIDATE}/train/DONE.json")):
        raise ValueError("frozen evaluation manifest/training proof differs")
    anchors[f"{EVAL_SOURCE}/deployment-manifest.json"] = EVAL_SOURCE_SHA256
    training_anchors = {f"{transfer.CANDIDATE}/config.json": transfer.TRAIN_CONFIG_SHA256,
                        f"{transfer.CANDIDATE}/train/DONE.json": verified_training["train_done_sha256"]}
    code, accepted, verdict_name = TERMINAL_STATUSES[status]
    done = transfer.read_json(root, done_name)
    completed = receipt.get("completed", [])
    exit_record = transfer.read_json(root, f"{EVALUATION}-development-exit.json")
    if (receipt.get("campaign") != EVALUATION or receipt.get("phase") != "development"
            or receipt.get("training_campaign") != transfer.CANDIDATE
            or receipt.get("source_version") != EVAL_SOURCE
            or receipt.get("training_source_manifest_sha256") != transfer.TRAIN_SOURCE_SHA256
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
    extra = ("import sys\ntransfer = sys.modules[__name__]\n"
             + f"EVALUATION = {EVALUATION!r}\nEVAL_SOURCE = {EVAL_SOURCE!r}\n"
             + f"EVAL_SOURCE_SHA256 = {EVAL_SOURCE_SHA256!r}\n"
             + f"TERMINAL_STATUSES = {TERMINAL_STATUSES!r}\n"
             + inspect.getsource(evaluation_files) + "\n" + inspect.getsource(collect_evaluation))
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
    snapshot = evidence / "snapshots" / f"record-order-evaluation-v2-status-{time.time_ns()}.json"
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
