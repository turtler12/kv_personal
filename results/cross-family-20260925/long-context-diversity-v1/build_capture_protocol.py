"""Freeze the first diversity capture protocol from verified local artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = HERE.parent / "long-context-curriculum-v1"


def bind(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
            "sha256": digest.hexdigest()}


def build() -> dict[str, Any]:
    heldout = json.loads((PREVIOUS / "heldout-v1/protocol-v3.json").read_text())
    training = json.loads((PREVIOUS / "training-v1/protocol-v4.json").read_text())
    manifest = json.loads((HERE / "data-v1/manifest.json").read_text())
    cases = json.loads((HERE / "data-v1/train-cases.json").read_text())
    shards = []
    for index, case in enumerate(cases):
        payload = 169984 * case["target_prefix_tokens"]
        raw = payload + 1024**2
        compressed = raw + (raw >> 12) + (raw >> 14) + (raw >> 25) + 13
        shards.append({"index": index, "case_id": case["id"],
                       "source_tokens": case["source_prefix_tokens"],
                       "target_tokens": case["target_prefix_tokens"],
                       "raw_tensor_bytes": payload, "serialized_raw_max_bytes": raw,
                       "compressed_max_bytes": compressed})
    assert len(shards) == 256
    assert sum(row["raw_tensor_bytes"] for row in shards) == 20435476480
    totals = {
        "compressed_corpus_max_bytes": sum(row["compressed_max_bytes"] for row in shards),
        "max_raw_spool_bytes": max(row["serialized_raw_max_bytes"] for row in shards),
        "max_compressed_partial_bytes": max(row["compressed_max_bytes"] for row in shards),
        "logs_manifests_max_bytes": 64 * 1024**2,
    }
    totals["phase_peak_bytes"] = (30 * 1024**3 + totals["compressed_corpus_max_bytes"]
                                 + totals["max_raw_spool_bytes"] + 4 * 331760758
                                 + 1024**3 + totals["logs_manifests_max_bytes"])
    direct = {
        "runner": HERE / "capture_run.py", "supervisor": HERE / "launch.py",
        "capture_storage": HERE / "capture_storage.py",
        "codec": PREVIOUS / "lossless-captures-v1/capture_codec.py",
        "curriculum_data": PREVIOUS / "training-v1/curriculum_data.py",
        "cases": HERE / "data-v1/train-cases.json", "dev_cases": HERE / "data-v1/dev-cases.json",
        "case_manifest": HERE / "data-v1/manifest.json",
        "heldout_completion_review": PREVIOUS / "heldout-v1/independent-completion-review-v1.json",
        "heldout_process_release": PREVIOUS / "heldout-v1/process-release-mps-v2.json",
        "plan": HERE / "PLAN.md",
    }
    preparations = [
        bind(HERE / name) for name in (
            "build_capture_protocol.py", "prepare_data.py", "test_prepare_data.py",
            "test_capture_storage.py", "test_capture_run.py", "data-v1/dev-documents.json",
            "data-v1/validation-audit.json", "independent-data-review-v1.json",
            "independent-storage-review-v2.json",
        )
    ]
    preparations.extend(manifest[name] for name in (
        "frozen_prepare", "frozen_heldout_prepare", "frozen_curriculum_data",
        "frozen_length_helper", "frozen_training_enumerator",
    ))
    preparations.extend(manifest["exclusions"]["inputs"])
    preparations.extend(bind(PREVIOUS / "lossless-captures-v1" / name) for name in (
        "CONTRACT.md", "INTEGRATION-NOTES.md", "test_capture_codec.py",
        "independent-codec-review-v3.json", "root-cpu-verification-v3.json",
    ))
    return {
        "schema": "cross-family-long-context-diversity-capture/v1", "phase": "capture-only",
        "seed": 20261005, "quality_certified": False, "route_qualification": False,
        "training_performed": False, "memory_fraction": 0.75, "capture_timeout_seconds": 3600,
        "min_memory_free_percent": 70, "required_reserve_bytes": 30 * 1024**3,
        "concurrency_headroom_bytes": 1024**3, "future_checkpoint_bytes": 4 * 331760758,
        "output_root": str((HERE / "capture-mps-v1").relative_to(ROOT)),
        **{key: bind(path) for key, path in direct.items()},
        "old_driver": training["old_driver"], "frozen_helper": training["frozen_helper"],
        "v8_checkpoint": training["checkpoint"], "models": training["models"],
        "implementation_files": training["implementation_files"],
        "preparation_files": preparations, "capture_bounds": {"shards": shards, "totals": totals},
        **{key: heldout[key] for key in ("lock_path", "lock_device", "lock_inode")},
        "conflict_process_patterns": heldout["conflict_process_patterns"] + [
            "long-context-diversity-v1/capture_run.py --run",
            "long-context-diversity-v1/capture_run.py --child",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "capture-protocol-v1.json")
    args = parser.parse_args()
    protocol = build()
    with args.output.open("x") as out:
        json.dump(protocol, out, indent=2, sort_keys=True)
        out.write("\n")
    print(json.dumps({"protocol": str(args.output), "binding": bind(args.output),
                      "totals": protocol["capture_bounds"]["totals"]}))
