"""Read the fixed successor's numeric progress and allowlisted metadata only."""
from __future__ import annotations

import base64
import hashlib
import inspect
import json
import math
from pathlib import Path
import time
from typing import Any

import retrieve_record_order_training_v1 as transport

HERE = Path(__file__).resolve().parent
CANDIDATE = "hardest-record-color-v1"
SOURCE = "hardest-record-color-src-v1"
PRIVATE_KEYS = {"case_id", "base_id", "context_ids", "counterfactual_case_id", "prefix", "suffix",
                "input_ids", "target_ids", "source_ids", "answer", "wrong_answer", "wrong_prefix",
                "schedule", "permutation", "tensors", "state_dict", "input_text", "token_ids",
                "error", "traceback"}
METADATA = {f"{SOURCE}/deployment-manifest.json", *(f"{CANDIDATE}/{name}" for name in (
    "config.json", "prepare/DONE.json", "prepare/hardest-color-negative-audit.json",
    "prepare/record-order-augmentation-audit.json", "prepare/independent-audit.json",
    "smoke/DONE.json", "smoke/result.json", "train/DONE.json", "train/state-proof.json")),
    *(f"{CANDIDATE}-{stage}-exit.json" for stage in ("prepare", "smoke", "train"))}
PROGRESS_SCALARS = {"step", "assigned_length", "source_tokens", "target_tokens",
                    "counterfactual_source_tokens", "counterfactual_target_tokens"}


def private_free(value: Any) -> None:
    if isinstance(value, dict):
        if set(value) & PRIVATE_KEYS:
            raise ValueError("private input fields cannot be transferred")
        for key, child in value.items():
            sensitive_family = (key in {"id", "ids", "color", "colors", "label", "labels", "question", "questions"}
                                or key.endswith(("_id", "_ids", "_text", "_prefix", "_suffix")))
            # Counts such as unique_base_ids and public numeric EOS IDs are
            # metadata; raw identities, question text and token-ID arrays are not.
            if sensitive_family and type(child) not in (int, float, bool, type(None)):
                raise ValueError("private input field family cannot be transferred")
            private_free(child)
    elif isinstance(value, list):
        for child in value:
            private_free(child)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite diagnostic metadata")


def numeric_tree(value: Any) -> Any:
    if type(value) in (int, float):
        if not math.isfinite(value):
            raise ValueError("nonfinite training progress")
        return value
    if type(value) is bool:
        return value
    if isinstance(value, dict):
        private_free(value)
        return {key: numeric_tree(child) for key, child in value.items()}
    raise ValueError("training progress must contain numeric aggregates only")


def safe_progress(line: str) -> dict[str, Any] | None:
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(row, dict):
        raise ValueError("training event must be an object")
    result = {key: numeric_tree(row[key]) for key in PROGRESS_SCALARS if key in row}
    for key in ("metrics", "cuda_peak_memory"):
        if key in row:
            result[key] = numeric_tree(row[key])
    if type(result.get("step")) is not int or not 1 <= result["step"] <= 128:
        raise ValueError("training progress step differs")
    return result


def collect(root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"time": time.time(), "states": {}, "files": {}, "logs": {}, "train_progress": []}
    paths = set(METADATA)
    for phase in (f"prepare-{CANDIDATE}", f"audit-{CANDIDATE}", CANDIDATE):
        for suffix in ("-launch.json", "-supervisor.json", "-FAILED.json"):
            path = root / (phase + suffix)
            if not path.is_file():
                continue
            value = json.loads(path.read_bytes())
            state = {key: value.get(key) for key in ("pid", "worker_pid", "status", "stage", "phase")}
            state["has_error"] = "error" in value or suffix == "-FAILED.json"
            state["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            result["states"][path.name] = state
            if suffix != "-FAILED.json" and value.get("status") in (
                    "launched", "complete", "training_complete_evaluation_pending"):
                paths.add(path.name)
    for name in sorted(paths):
        path = root / name
        if not path.is_file():
            continue
        raw = path.read_bytes()
        value = json.loads(raw)
        private_free(value)
        result["files"][name] = {"sha256": hashlib.sha256(raw).hexdigest(),
                                  "base64": base64.b64encode(raw).decode()}
    for stem in (f"prepare-{CANDIDATE}-supervisor", f"audit-{CANDIDATE}-supervisor",
                 f"{CANDIDATE}-supervisor", *(f"{CANDIDATE}-{stage}" for stage in ("prepare", "smoke", "train"))):
        path = root / (stem + ".log")
        if path.is_file():
            raw = path.read_bytes()
            result["logs"][path.name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    events = root / CANDIDATE / "train/events.jsonl"
    if events.is_file():
        for line in events.read_text().splitlines()[-2:]:
            progress = safe_progress(line)
            if progress is not None:
                result["train_progress"].append(progress)
    return result


def remote_script() -> str:
    constants = {name: globals()[name] for name in ("CANDIDATE", "SOURCE", "PRIVATE_KEYS", "METADATA", "PROGRESS_SCALARS")}
    return ("import base64,hashlib,json,math,time\nfrom pathlib import Path\nfrom typing import Any\n"
            + "\n".join(f"{key}={value!r}" for key, value in constants.items()) + "\n"
            + "\n".join(inspect.getsource(fn) for fn in (private_free, numeric_tree, safe_progress, collect))
            + "\nprint(json.dumps(collect(Path(" + repr(transport.REMOTE_ROOT) + ")),allow_nan=False))\n")


def main() -> None:
    result = transport.run_remote(remote_script())
    evidence = HERE / "remote-evidence"
    files = result.pop("files")
    result["retrieved_sha256"] = {}
    for relative, item in files.items():
        if relative not in METADATA and relative not in {
            phase + suffix for phase in (f"prepare-{CANDIDATE}", f"audit-{CANDIDATE}", CANDIDATE)
            for suffix in ("-launch.json", "-supervisor.json")
        }:
            raise ValueError("non-allowlisted successor metadata")
        raw = base64.b64decode(item["base64"], validate=True)
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError("successor metadata hash differs")
        private_free(json.loads(raw))
        path = transport.safe_path(evidence, relative)
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("preserve different existing metadata")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)
        result["retrieved_sha256"][relative] = item["sha256"]
    private_free(result)
    destination = evidence / "snapshots" / f"hardest-record-color-status-{time.time_ns()}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
