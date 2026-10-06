"""Create the one-time descriptive summary of accepted TRAIN-fit evidence."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import types
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parent
COMPARATOR_SHA256 = "58cb3bea92a2da672457a6a16a766c954b5ee43debb83c92fa7c9bc444209fa0"
LABELS = ("current_endpoint_00576", "extended_endpoint_01536")
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


def read_bound(path: Path) -> tuple[bytes, dict[str, Any]]:
    """Read one regular file once and bind exactly the bytes returned."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise ValueError(f"missing regular evidence: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"missing regular evidence: {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 8 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    try:
        current = path.lstat()
    except OSError as error:
        raise ValueError(f"evidence changed while reading: {path}") from error
    def identity(value: os.stat_result) -> tuple[int, int, int, int]:
        return (value.st_dev, value.st_ino, value.st_mtime_ns, value.st_size)
    if identity(before) != identity(after) or identity(after) != identity(current):
        raise ValueError(f"evidence changed while reading: {path}")
    raw = b"".join(chunks)
    if len(raw) != after.st_size:
        raise ValueError(f"evidence changed while reading: {path}")
    return raw, {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def read_json_bound(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    raw, bound = read_bound(path)
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"expected object: {path}")
    return value, bound


def same_binding(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not False for key in FLAGS):
        raise ValueError(f"{label} qualification flags changed")


def load_rows_bound(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw, bound = read_bound(path)
    rows = [json.loads(line) for line in raw.splitlines() if line]
    if len(rows) != 64 or any(not isinstance(row, dict) for row in rows):
        raise ValueError("expected exactly 64 measurement rows")
    return rows, bound


def comparator(root: Path) -> tuple[Any, dict[str, Any]]:
    path = root / "compare_train_fit.py"
    raw, bound = read_bound(path)
    if bound["sha256"] != COMPARATOR_SHA256:
        raise ValueError("frozen TRAIN-fit comparator changed")
    module = types.ModuleType("accepted_train_fit_comparator")
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module, bound


def summarize(root: Path = ROOT) -> dict[str, Any]:
    output = root / "comparison-v1.json"
    if output.exists():
        raise FileExistsError(output)
    config_path = root / "protocol-gh200-v1.json"
    selection_path = root / "data-v1/selection-v1.json"
    acceptance_path = root / "train-fit-independent-acceptance-v1.json"
    physical_path = root / "train-fit-physical-closure-v1.json"
    retrieved = root / "retrieved-train-fit-v1"
    result_path = retrieved / "run-v1/result.json"
    _, postprocessor_bound = read_bound(Path(__file__).resolve())
    config, config_bound = read_json_bound(config_path)
    acceptance, acceptance_bound = read_json_bound(acceptance_path)
    physical, physical_bound = read_json_bound(physical_path)
    result, result_bound = read_json_bound(result_path)
    selection, selection_bound = read_json_bound(selection_path)
    for label, value in (
        ("acceptance", acceptance),
        ("physical closure", physical),
        ("result", result),
    ):
        false_flags(value, label)
    if (
        acceptance.get("schema")
        != "qwen-granite-1536-train-fit-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_VALID_TRAIN_FIT_DIAGNOSTIC"
        or acceptance.get("approved") is not True
        or not same_binding(acceptance.get("config"), config_bound)
        or not same_binding(acceptance.get("result"), result_bound)
        or not same_binding(acceptance.get("physical_closure"), physical_bound)
    ):
        raise ValueError("TRAIN-fit diagnostic is not independently accepted")
    if (
        physical.get("schema") != "qwen-granite-1536-train-fit-physical-closure/v1"
        or physical.get("verdict") != "PASS_TRAIN_FIT_PHYSICAL_CLOSURE"
        or not same_binding(physical.get("config"), config_bound)
        or not same_binding(physical.get("result"), result_bound)
        or physical.get("prehash_metadata_validated") is not True
        or physical.get("source_files_statted") != 64
        or len(physical.get("source_stat_identities", [])) != 64
        or physical.get("historical_source_files_rehashed") != 0
        or physical.get("checkpoint_files_statted") != 3
        or len(physical.get("checkpoint_stat_identities", [])) != 3
        or physical.get("historical_checkpoint_files_rehashed") != 0
        or physical.get("new_native_reference_files_rehashed") != 64
        or len(physical.get("native_reference_bindings", [])) != 64
        or len(physical.get("native_reference_stat_identities", [])) != 64
        or physical.get("contains_tensors") is not False
        or physical.get("strict_zero_cleanup") is not True
    ):
        raise ValueError("TRAIN-fit physical closure changed")
    files = physical.get("files")
    if not isinstance(files, Mapping) or not files:
        raise ValueError("metadata inventory missing")
    for name, expected in files.items():
        if not isinstance(name, str) or Path(name).suffix == ".pt":
            raise ValueError("metadata inventory contains tensor")
        path = retrieved / name
        _, observed = read_bound(path)
        if not same_binding(expected, observed):
            raise ValueError(f"retrieved metadata changed: {name}")
    if (
        result.get("schema") != "qwen-granite-1536-train-fit-result/v1"
        or result.get("classification")
        != "TRAIN_FIT_DIAGNOSTIC_COMPLETE_UNQUALIFIED"
        or result.get("training_only") is not True
        or result.get("evaluation_rows") != 128
        or result.get("training_performed") is not False
        or result.get("dev_evaluation_performed") is not False
        or result.get("strict_zero") is not True
        or set(result.get("evaluations", {})) != set(LABELS)
        or not same_binding(config.get("selection"), selection_bound)
        or not same_binding(result.get("selection"), config.get("selection"))
    ):
        raise ValueError("accepted TRAIN-fit result changed")
    rows: dict[str, list[dict[str, Any]]] = {}
    measurement_bindings: dict[str, Any] = {}
    for label in LABELS:
        path = retrieved / f"run-v1/evaluation/{label}-measurements.jsonl"
        evidence = result["evaluations"][label]
        if (
            evidence.get("label") != label
            or evidence.get("rows") != 64
        ):
            raise ValueError(f"{label} measurement binding changed")
        rows[label], measurement_bindings[label] = load_rows_bound(path)
        if not same_binding(
            evidence.get("measurements"), measurement_bindings[label]
        ):
            raise ValueError(f"{label} measurement binding changed")
        if (
            [row["case_id"] for row in rows[label]] != selection.get("selected_ids")
            or [row["selection"] for row in rows[label]]
            != selection.get("records")
        ):
            raise ValueError(f"{label} rows do not match frozen selection")
    frozen_comparator, comparator_bound = comparator(root)
    summary = frozen_comparator.summarize(rows)
    payload = {
        **summary,
        "inputs": {
            "acceptance": acceptance_bound,
            "config": config_bound,
            "result": result_bound,
            "physical_closure": physical_bound,
            "selection": selection_bound,
            "comparator": comparator_bound,
            "postprocessor": postprocessor_bound,
            "measurements": measurement_bindings,
        },
    }
    with output.open("x") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return payload


if __name__ == "__main__":
    print(json.dumps(summarize(), sort_keys=True))
