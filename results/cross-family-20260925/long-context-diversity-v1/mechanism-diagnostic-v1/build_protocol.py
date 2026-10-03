#!/usr/bin/env python3
"""Freeze exact mechanism protocol bindings after the preceding run is released."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
STUDY = HERE.parent
RECOVERY = STUDY / "heldout-v1/evaluation-recovery-v1"


def binding(path: Path) -> dict[str, str | int]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024**2), b""):
            digest.update(block)
    return {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
            "sha256": digest.hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "protocol-v1.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    from run import (CHILD_TIMEOUT_SECONDS, EMPIRICAL_MARGIN_BYTES, SCHEMA, STAGE_FREE_BYTES,
                     VERSIONS)

    previous = json.loads((RECOVERY / "protocol-v3.json").read_text())
    training = json.loads((STUDY / "training-v1/protocol-v1.json").read_text())
    prepare = json.loads((HERE / "prepared-metadata-v1.json").read_text())
    lock_path = ROOT / "results/cache-alignment-optimization-20260928/.mps-benchmark.lock"
    lock = lock_path.stat()
    files = {
        "numerical_runner": HERE / "runner.py", "scorer": HERE / "score.py",
        "preparer": HERE / "prepare.py", "prepared_metadata": HERE / "prepared-metadata-v1.json",
        "train_cases": STUDY / "data-v1/train-cases.json", "data_manifest": STUDY / "data-v1/manifest.json",
        "runner": HERE / "run.py", "supervisor": HERE / "launch.py", "plan": HERE / "PLAN.md",
        "experiment": HERE / "EXPERIMENT.md", "preparation_review": HERE / "independent-cpu-review-v1.json",
        "prior_release": RECOVERY / "failed-process-release-mps-v2.json",
        "prior_completion_review": RECOVERY / "independent-completed-measurements-review-mps-v2.json",
        "prior_score": RECOVERY / "mps-v2/evaluation/heldout-score.json",
        "prior_failure": RECOVERY / "mps-v2/evaluation/FAILED.json",
        "prior_supervisor_exit": RECOVERY / "mps-v2-supervisor-exit.json",
    }
    protocol = {
        "schema": SCHEMA, "cases": 24, "expected_rows": 240, "repeats": 2,
        "arms": ["native", "mapped", "fact_hybrid", "nonfact_hybrid", "native_clone"],
        "max_new_tokens": 16, "parity_tolerance": 1e-5,
        "bootstrap_seed": 20261008, "bootstrap_resamples": 10000,
        "output_root": str((HERE / "mps-v1").relative_to(ROOT)),
        "target_model": previous["models"]["target"],
        "selected_checkpoint": previous["selected_checkpoint"], "selection": previous["selection"],
        "old_driver": previous["old_driver"], "frozen_helper": previous["frozen_helper"],
        "implementation_files": previous["implementation_files"],
        **{name: training[name] for name in ("capture_manifest", "capture_storage", "codec", "curriculum_data")},
        **{name: binding(path) for name, path in files.items()},
        "versions": VERSIONS, "memory_fraction": .6, "min_memory_free_percent": 70,
        "min_disk_free_bytes": STAGE_FREE_BYTES,
        "launch_min_free_bytes": STAGE_FREE_BYTES + EMPIRICAL_MARGIN_BYTES,
        "child_timeout_seconds": CHILD_TIMEOUT_SECONDS, "supervisor_timeout_seconds": 3900,
        "lock_path": str(lock_path.relative_to(ROOT)), "lock_device": lock.st_dev, "lock_inode": lock.st_ino,
        "conflict_process_patterns": previous["conflict_process_patterns"] + [
            str(HERE / "run.py") + " --run", str(HERE / "run.py") + " --child"],
        "preparation_files": [binding(HERE / name) for name in (
            "build_metadata.py", "build_protocol.py", "test_prepare.py", "test_runner.py",
            "test_score.py", "test_run.py", "README.md", "independent-numerical-core-review-v1.json",
        )],
        "prepared_case_ids_sha256": prepare["case_ids_sha256"],
        "storage_budget": {"decoded_spool_max_bytes": 174575621,
                           "serialized_logits_max_bytes": 140 * 1024**2,
                           "other_output_max_bytes": 64 * 1024**2,
                           "free_reserve_bytes": 30 * 1024**3,
                           "headroom_bytes": 1024**3,
                           "empirical_launch_margin_bytes": EMPIRICAL_MARGIN_BYTES},
        "training_performed": False, "quality_certified": False, "route_qualification": False,
    }
    with args.output.open("x") as handle:
        json.dump(protocol, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(binding(args.output)))


if __name__ == "__main__":
    main()
