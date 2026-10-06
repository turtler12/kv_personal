"""Inspect safe progress and retrieve completed expanded-facts metadata only."""
from __future__ import annotations

import hashlib
import inspect
import json
import math
from pathlib import Path
import time
from typing import Any

import retrieve_record_order_training_v1 as transfer


HERE = Path(__file__).resolve().parent
SOURCE = "expanded-facts-src-v1"
OUTPUT = "expanded-facts-v1"
SOURCE_MANIFEST_SHA256: str | None = "2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d"
EXPECTED_UPDATES = 512
SAFE_STRING_FIELDS = ("status", "candidate", "phase", "stage", "source_version")
SAFE_INT_FIELDS = ("pid", "worker_pid")
PRIVATE_KEYS = {
    "case", "case_id", "base_id", "context_ids", "original_identity", "wrong_identity",
    "prefix", "suffix", "question", "answer", "wrong_answer", "records", "colors",
    "input_ids", "target_ids", "source_ids", "token_ids", "candidate_token_ids",
    "negative_token_ids", "schedule", "permutation", "augmentations", "negatives",
    "state_dict", "tensors", "error", "traceback",
}


def completed_files() -> set[str]:
    files = {
        f"{SOURCE}/deployment-manifest.json", f"{SOURCE}-deployment.json",
        f"{OUTPUT}-launch-RESERVED.json", f"{OUTPUT}-launch.json", f"{OUTPUT}-supervisor.json",
        "training-identity-registry-v1/RESERVED.json", "training-identity-registry-v1/DONE.json",
        f"{OUTPUT}/config.json", f"{OUTPUT}/prepare/RESERVED.json", f"{OUTPUT}/prepare/DONE.json",
        f"{OUTPUT}/prepare/audit-RESERVED.json",
        f"{OUTPUT}/prepare/record-order-augmentation-audit.json",
        f"{OUTPUT}/prepare/hardest-color-negative-audit.json",
        f"{OUTPUT}/prepare/independent-audit.json",
        f"{OUTPUT}/smoke/DONE.json", f"{OUTPUT}/smoke/result.json",
        f"{OUTPUT}/train/DONE.json", f"{OUTPUT}/train/state-proof.json",
    }
    files.update(f"{OUTPUT}-{stage}-exit.json" for stage in ("registry", "prepare", "audit", "smoke", "train"))
    return files


def private_free(value: Any) -> None:
    if isinstance(value, dict):
        if set(value) & PRIVATE_KEYS:
            raise ValueError("private expanded-facts fields cannot be transferred")
        for key, child in value.items():
            sensitive = (key in {"id", "ids", "label", "labels", "text"}
                         or key.endswith(("_id", "_ids", "_text", "_prefix", "_suffix")))
            if sensitive and type(child) not in (int, float, bool, type(None)):
                if not (key.endswith("_sha256") and isinstance(child, str)
                        and len(child) == 64 and all(char in "0123456789abcdef" for char in child)):
                    raise ValueError("private expanded-facts field family cannot be transferred")
            private_free(child)
    elif isinstance(value, list):
        for child in value:
            private_free(child)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite expanded-facts metadata")


def safe_receipt(raw: bytes, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("expanded-facts receipt must be an object")
    result = {key: value[key] for key in SAFE_STRING_FIELDS if type(value.get(key)) is str}
    result.update({key: value[key] for key in SAFE_INT_FIELDS if type(value.get(key)) is int})
    result["sha256"] = hashlib.sha256(raw).hexdigest()
    result["has_error"] = "error" in value or "traceback" in value or value.get("has_failure") is True
    return result


def line_count(path: Path, maximum: int) -> dict[str, Any]:
    digest = hashlib.sha256()
    rows = 0
    size = 0
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            size += len(line)
            rows += 1
            if rows > maximum:
                raise ValueError("expanded-facts progress count exceeds the fixed maximum")
    return {"count": rows, "maximum": maximum, "bytes": size, "sha256": digest.hexdigest()}


def collect(root: Path) -> dict[str, Any]:
    supervisor_name = f"{OUTPUT}-supervisor.json"
    supervisor_path = transfer.safe_path(root, supervisor_name)
    raw = supervisor_path.read_bytes() if supervisor_path.is_file() else b"{}"
    supervisor = json.loads(raw)
    result: dict[str, Any] = {
        "kind": "training", "complete": False, "time": time.time(), "remote_root": str(root),
        "supervisor": safe_receipt(raw, supervisor), "states": {}, "progress": {}, "logs": {}, "files": {},
    }
    for name in (f"{OUTPUT}-launch-RESERVED.json", f"{OUTPUT}-launch.json",
                 *(f"{OUTPUT}-{stage}-exit.json" for stage in ("registry", "prepare", "audit", "smoke", "train"))):
        path = transfer.safe_path(root, name)
        if path.is_file():
            state_raw = path.read_bytes()
            result["states"][name] = safe_receipt(state_raw, json.loads(state_raw))
    for name in (f"{OUTPUT}-launcher.log", *(f"{OUTPUT}-{stage}.log"
                                               for stage in ("registry", "prepare", "audit", "smoke", "train"))):
        path = transfer.safe_path(root, name)
        if path.is_file():
            result["logs"][name] = {"bytes": path.stat().st_size,
                                     "sha256": transfer.file_hash(root, name)}
    events_name = f"{OUTPUT}/train/events.jsonl"
    events = transfer.safe_path(root, events_name)
    if events.is_file():
        result["progress"]["train_updates"] = line_count(events, EXPECTED_UPDATES)
    if supervisor.get("status") != "training_complete_evaluation_pending":
        return result
    if result["supervisor"]["has_error"]:
        raise ValueError("completed expanded-facts supervisor contains failure evidence")
    forbidden = [f"{OUTPUT}-FAILED.json", f"{OUTPUT}/development", f"{OUTPUT}/final"]
    forbidden.extend(f"{OUTPUT}-{stage}-FAILED.json" for stage in
                     ("registry", "prepare", "audit", "smoke", "train", "development", "final"))
    forbidden.extend((f"{OUTPUT}/prepare/FAILED.json", f"{OUTPUT}/prepare/audit-FAILED.json",
                      f"{OUTPUT}/smoke/FAILED.json", f"{OUTPUT}/train/FAILED.json",
                      "training-identity-registry-v1/FAILED.json"))
    if any(transfer.safe_path(root, name).exists() for name in forbidden):
        raise ValueError("completed expanded-facts training conflicts with failure or evaluation artifacts")
    if SOURCE_MANIFEST_SHA256 is None:
        raise RuntimeError("reviewed expanded-facts source manifest pin is unresolved")
    source_manifest = f"{SOURCE}/deployment-manifest.json"
    prepare_done_name = f"{OUTPUT}/prepare/DONE.json"
    audit_name = f"{OUTPUT}/prepare/independent-audit.json"
    smoke_done_name = f"{OUTPUT}/smoke/DONE.json"
    train_done_name = f"{OUTPUT}/train/DONE.json"
    prepare_done = transfer.read_json(root, prepare_done_name)
    audit = transfer.read_json(root, audit_name)
    smoke_done = transfer.read_json(root, smoke_done_name)
    train_done = transfer.read_json(root, train_done_name)
    completed = supervisor.get("completed")
    if (supervisor.get("source_manifest_sha256") != SOURCE_MANIFEST_SHA256
            or transfer.file_hash(root, source_manifest) != SOURCE_MANIFEST_SHA256
            or not isinstance(completed, list) or [item.get("stage") for item in completed]
            != ["registry", "prepare", "audit", "smoke", "train"]
            or any(item.get("exit_code") != 0 for item in completed)
            or any(item.get("terminal_sha256") != transfer.file_hash(root, name) for item, name in zip(
                completed, ("training-identity-registry-v1/DONE.json", prepare_done_name,
                            audit_name, smoke_done_name, train_done_name), strict=True))
            or prepare_done.get("status") != "complete"
            or audit.get("schema_version") != "scale72-expanded-facts-preparation-audit/v1"
            or audit.get("validation_passed") is not True or audit.get("cpu_only") is not True
            or audit.get("cuda_initialized") is not False or audit.get("final_data_bytes_read") is not False
            or audit.get("prepare_done_sha256") != transfer.file_hash(root, prepare_done_name)
            or smoke_done.get("hard_gate_passed") is not True
            or smoke_done.get("result_sha256") != transfer.file_hash(root, f"{OUTPUT}/smoke/result.json")
            or train_done.get("updates") != EXPECTED_UPDATES):
        raise ValueError("completed expanded-facts training receipt differs")
    files = completed_files()
    if not all(transfer.safe_path(root, name).is_file() for name in files):
        missing = sorted(name for name in files if not transfer.safe_path(root, name).is_file())
        raise ValueError("completed expanded-facts metadata is missing: " + ", ".join(missing))
    for name in files:
        private_free(transfer.read_json(root, name))
    result["files"] = transfer.bundle_files(root, files)
    anchors = {name: transfer.file_hash(root, name) for name in files}
    if (anchors[source_manifest] != SOURCE_MANIFEST_SHA256
            or any(result["files"][name]["sha256"] != digest for name, digest in anchors.items())):
        raise ValueError("completed expanded-facts metadata changed while collecting")
    result["complete"] = True
    return result


def remote_script() -> str:
    extra = ("import hashlib,math,sys\ntransfer=sys.modules[__name__]\n"
             + f"SOURCE={SOURCE!r}\nOUTPUT={OUTPUT!r}\n"
             + f"SOURCE_MANIFEST_SHA256={SOURCE_MANIFEST_SHA256!r}\n"
             + f"EXPECTED_UPDATES={EXPECTED_UPDATES!r}\n"
             + f"SAFE_STRING_FIELDS={SAFE_STRING_FIELDS!r}\nSAFE_INT_FIELDS={SAFE_INT_FIELDS!r}\n"
             + f"PRIVATE_KEYS={PRIVATE_KEYS!r}\n"
             + "\n".join(inspect.getsource(fn) for fn in
                         (completed_files, private_free, safe_receipt, line_count, collect)))
    return transfer.remote_script("collect", extra)


def main() -> None:
    result = transfer.run_remote(remote_script())
    evidence = HERE / "remote-evidence"
    if result["complete"]:
        manifest = transfer.install_bundle(result, evidence, completed_files(),
                                           f"{OUTPUT}-completed-transfer.json", Path(__file__))
        result["transfer_manifest"] = str(manifest)
    result["retrieved_sha256"] = {name: item["sha256"] for name, item in result.pop("files").items()}
    snapshot = evidence / "snapshots" / f"{OUTPUT}-status-{time.time_ns()}.json"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    with snapshot.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"snapshot": str(snapshot), "complete": result["complete"],
                      "status": result["supervisor"].get("status"), "progress": result["progress"],
                      "retrieved_files": sorted(result["retrieved_sha256"])}, indent=2))


if __name__ == "__main__":
    main()
