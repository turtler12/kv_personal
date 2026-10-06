"""Apply frozen cache-supervision gates once to independently accepted evidence."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import types
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parent
COMPARATOR_SHA256 = "fb94b8ce9e7c985b674eade826f44181d445d5092f4e0e59e4a6bd3be3962641"
LABELS = ("pure_kl_primary_monotone", "kl_cache_primary_monotone")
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


def summarize(root: Path = ROOT) -> dict[str, Any]:
    output = root / "comparison-v1.json"
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    snapshots: dict[Path, tuple[bytes, dict[str, Any]]] = {}

    def snapshot(path: Path) -> tuple[bytes, dict[str, Any]]:
        if path not in snapshots:
            snapshots[path] = read_bound(path)
        return snapshots[path]

    def document(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        raw, bound = snapshot(path)
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError(f"expected metadata object: {path}")
        return value, bound

    retrieved = root / "retrieved-evaluation-v1"
    config, config_bound = document(root / "protocol-h100-v1.json")
    acceptance, acceptance_bound = document(
        root / "evaluation-independent-acceptance-v1.json"
    )
    physical, physical_bound = document(root / "evaluation-physical-closure-v1.json")
    result, result_bound = document(retrieved / "run-v1/result.json")
    cohort, cohort_bound = document(root / "upload-v1/fresh-dev-cases-v1.json")
    _, self_bound = snapshot(Path(__file__).resolve())
    for label, value in (
        ("acceptance", acceptance), ("physical closure", physical), ("result", result)
    ):
        false_flags(value, label)
    false_flags(config.get("flags", {}), "config")
    if (
        config.get("schema") != "olmo-granite-cache-supervision-evaluation-config/v1"
        or acceptance.get("schema")
        != "olmo-granite-cache-supervision-evaluation-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_VALID_CACHE_SUPERVISION_EVALUATION"
        or acceptance.get("approved") is not True
        or acceptance.get("config_sha256") != config_bound["sha256"]
        or not same_binding(acceptance.get("result"), result_bound)
        or not same_binding(acceptance.get("physical_closure"), physical_bound)
    ):
        raise ValueError("cache-supervision evaluation is not independently accepted")
    if (
        physical.get("schema")
        != "olmo-granite-cache-supervision-evaluation-physical-closure/v1"
        or physical.get("verdict") != "PASS_CACHE_SUPERVISION_EVALUATION_PHYSICAL_CLOSURE"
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
        or physical.get("protected_pid_preserved") != 68068
        or physical.get("contains_tensors") is not False
        or physical.get("strict_zero_cleanup") is not True
    ):
        raise ValueError("cache-supervision physical closure changed")
    files = physical.get("files")
    if not isinstance(files, Mapping) or not files:
        raise ValueError("metadata inventory missing")
    required_files = {
        "run-v1/result.json",
        *[f"run-v1/evaluation/{label}-measurements.jsonl" for label in LABELS],
    }
    if not required_files <= set(files):
        raise ValueError("metadata inventory omits required evidence")
    for name, expected in files.items():
        if (
            not isinstance(name, str)
            or Path(name).is_absolute()
            or ".." in Path(name).parts
            or Path(name).suffix not in {".json", ".jsonl", ".log"}
        ):
            raise ValueError("metadata inventory contains unsafe or nonmetadata path")
        path = retrieved / name
        if any(parent.is_symlink() for parent in (path, *path.parents)):
            raise ValueError("metadata inventory contains symlink")
        _, observed = snapshot(path)
        if not same_binding(expected, observed):
            raise ValueError(f"retrieved metadata changed: {name}")
    if (
        result.get("schema") != "olmo-granite-cache-supervision-evaluation-result/v1"
        or result.get("config_sha256") != config_bound["sha256"]
        or result.get("evaluation_rows") != 128
        or result.get("training_performed") is not False
        or result.get("dev_evaluation_performed") is not True
        or result.get("strict_zero") is not True
        or set(result.get("evaluations", {})) != set(LABELS)
    ):
        raise ValueError("accepted evaluation result changed")
    cases = cohort.get("cases")
    if (
        cohort.get("schema") != "olmo-granite-cache-supervision-fresh-dev-preparation/v1"
        or not same_binding(config.get("fresh_dev_cases"), cohort_bound)
        or not isinstance(cases, list)
        or len(cases) != 64
        or any(not isinstance(case, dict) for case in cases)
        or cohort.get("case_ids") != [case.get("id") for case in cases]
    ):
        raise ValueError("frozen fresh DEV changed")
    rows: dict[str, list[dict[str, Any]]] = {}
    measurement_bindings: dict[str, Any] = {}
    for label in LABELS:
        path = retrieved / f"run-v1/evaluation/{label}-measurements.jsonl"
        raw, measurement_bindings[label] = snapshot(path)
        rows[label] = [json.loads(line) for line in raw.splitlines() if line]
        evidence = result["evaluations"][label]
        if (
            evidence.get("label") != label
            or evidence.get("rows") != 64
            or not same_binding(evidence.get("measurements"), measurement_bindings[label])
            or len(rows[label]) != 64
            or any(not isinstance(row, dict) for row in rows[label])
            or [row.get("case_id") for row in rows[label]] != cohort["case_ids"]
        ):
            raise ValueError(f"{label} measurement binding changed")
        for row in rows[label]:
            false_flags(row, label)
            if any(
                row.get(key) != "primary_monotone"
                for key in ("candidate_mapping", "seeded_control_mapping")
            ):
                raise ValueError(f"{label} mapping changed")
    comparator_path = root / "compare_cache_supervision.py"
    raw, comparator_bound = snapshot(comparator_path)
    if (
        comparator_bound["sha256"] != COMPARATOR_SHA256
        or not same_binding(config.get("comparator"), comparator_bound)
    ):
        raise ValueError("frozen cache-supervision comparator changed")
    module = types.ModuleType("accepted_cache_supervision_comparator")
    module.__file__ = str(comparator_path)
    exec(compile(raw, str(comparator_path), "exec"), module.__dict__)
    summary = module.summarize(rows, cases)
    false_flags(summary, "summary")
    payload = {
        **summary,
        "inputs": {
            "acceptance": acceptance_bound,
            "config": config_bound,
            "result": result_bound,
            "physical_closure": physical_bound,
            "fresh_dev_cases": cohort_bound,
            "comparator": comparator_bound,
            "postprocessor": self_bound,
            "measurements": measurement_bindings,
        },
    }
    with output.open("x") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return payload


if __name__ == "__main__":
    print(json.dumps(summarize(), sort_keys=True))

