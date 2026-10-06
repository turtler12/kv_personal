"""Freeze balanced, disjoint TRAIN-only diagnostic subsets from accepted metadata."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT.parent / "qwen-granite-cache-supervision-v1" / "training-v1"
REMOTE = "/home/ubuntu/model-mesh-20260926/qwen-granite-cache-supervision-v1/training-v1/code-v1"
DATA_SHA = "9860b6072800e92749486fbeffe310ac86405844724991e60cee229eed7ea1db"
SOURCE_SHA = "08da5e54b4064bfe08dd8ea9b2eec5a47874ec9d077b516759a60cb546bb8d9c"
BUCKETS = ("approximately-256", "approximately-512")
FLAGS = dict.fromkeys(
    (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    ),
    False,
)


def canonical(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def read_bound(path: Path, expected: str) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(fd)

        def identity(s: os.stat_result) -> tuple[int, int, int, int]:
            return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns

        if (
            not stat.S_ISREG(before.st_mode)
            or identity(before) != identity(after)
            or identity(after) != identity(path.lstat())
        ):
            raise ValueError("metadata identity changed")
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("accepted metadata content changed")
        return raw
    finally:
        os.close(fd)


def select(data: dict[str, Any], sources: dict[str, Any]) -> dict[str, Any]:
    cases = {c["id"]: c for c in data["training_cases"]}
    records = {r["case_id"]: r for r in sources["records"]}
    order = data["training_order"]
    ids = [r["case_id"] for r in order]
    if (
        len(data["training_cases"]) != 960
        or len(sources["records"]) != 960
        or len(cases) != 960
        or len(records) != 960
        or len(ids) != 960
        or len(set(ids)) != 960
        or set(ids) != set(cases)
        or set(ids) != set(records)
    ):
        raise ValueError("exact accepted TRAIN960 inventory required")
    if [r["step"] for r in order] != list(range(1, 961)) or any(
        r["epoch"] != 1 for r in order
    ):
        raise ValueError("accepted training order changed")
    groups: dict[str, dict[str, Any]] = {
        name: {"case_ids": [], "original_steps": [], "cases": [], "records": []}
        for name in ("calibration", "measurement")
    }
    counts = dict.fromkeys(BUCKETS, 0)
    for item in order:
        case, record = cases[item["case_id"]], records[item["case_id"]]
        bucket = case["prefix_bucket"]
        if bucket not in counts:
            raise ValueError("unknown prefix bucket")
        if (
            record["article_sha256"] != case["article_sha256"]
            or record["stat_identity"]["path"] != record["file"]["path"]
        ):
            raise ValueError("source metadata join changed")
        slot = counts[bucket]
        counts[bucket] += 1
        if slot >= 32:
            continue
        group = groups["calibration" if slot < 16 else "measurement"]
        group["case_ids"].append(case["id"])
        group["original_steps"].append(item["step"])
        group["cases"].append(case)
        group["records"].append(record)
    all_cases = groups["calibration"]["cases"] + groups["measurement"]["cases"]
    all_records = groups["calibration"]["records"] + groups["measurement"]["records"]
    if (
        len(all_cases) != 64
        or len({c["article_sha256"] for c in all_cases}) != 64
        or len({r["file"]["path"] for r in all_records}) != 64
    ):
        raise ValueError("diagnostic groups must have unique articles and source files")
    for group in groups.values():
        if len(group["cases"]) != 32 or any(
            sum(c["prefix_bucket"] == b for c in group["cases"]) != 16 for b in BUCKETS
        ):
            raise ValueError("balanced 32-case split unavailable")
        group["case_ids_sha256"] = hashlib.sha256(
            canonical(group["case_ids"])
        ).hexdigest()
        group["bucket_counts"] = {b: 16 for b in BUCKETS}
    return {
        "schema": "qwen-granite-input-normalization-selection/v1",
        "selection_rule": "Within accepted TRAIN960 order: first16 per bucket calibration, next16 measurement; preserve relative order.",
        **groups,
        "case_disjoint": True,
        "article_disjoint": True,
        "source_file_disjoint": True,
        "outcome_blind": True,
        "tensor_values_read": False,
        "new_dev_cases": 0,
        **FLAGS,
    }


def main() -> None:
    data_raw = read_bound(TRAIN / "upload-v1/data.json", DATA_SHA)
    source_raw = read_bound(
        TRAIN / "upload-v1/training_source_manifest.json", SOURCE_SHA
    )
    result = select(json.loads(data_raw), json.loads(source_raw))
    result["provenance"] = {
        "data": {
            "path": REMOTE + "/data.json",
            "bytes": len(data_raw),
            "sha256": DATA_SHA,
        },
        "source_manifest": {
            "path": REMOTE + "/training_source_manifest.json",
            "bytes": len(source_raw),
            "sha256": SOURCE_SHA,
        },
    }
    output = ROOT / "selection-v1.json"
    raw = canonical(result)
    with output.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    print(
        json.dumps(
            {
                "path": str(output),
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "steps": {
                    g: result[g]["original_steps"]
                    for g in ("calibration", "measurement")
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
