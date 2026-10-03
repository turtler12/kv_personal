#!/usr/bin/env python3
"""Bind the frozen fresh heldout experiment after independent data review."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CROSS = HERE.parent.parent
PRIOR = CROSS / "long-context-curriculum-v1/heldout-v1"
TRAINING = HERE.parent / "training-v1"
RECOVERY = TRAINING / "evaluation-recovery-v1"


def binding(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
            "sha256": digest.hexdigest()}


def main() -> None:
    prior = json.loads((PRIOR / "protocol-v3.json").read_text())
    score = json.loads((RECOVERY / "mps-v1/evaluation/development-score.json").read_text())
    review = json.loads((RECOVERY / "independent-completion-review-v1.json").read_text())
    if not score["development_count_gates_passed"] or not all(value is True for value in score["gates"].values()):
        raise ValueError("development gates did not pass")
    if review.get("verdict") != "PASS_RECOVERY_EXECUTION_AND_DEVELOPMENT_SCORER_REPLAY" or review.get("fresh_heldout_eligible") is not True:
        raise ValueError("independent completion review does not permit heldout")
    files = {
        "runner": HERE / "run.py", "supervisor": HERE / "launch.py",
        "old_driver": CROSS / "long-context-curriculum-v1/memory_probe.py",
        "frozen_helper": CROSS / "length-sweep-v1/run.py",
        "curriculum_data": CROSS / "long-context-curriculum-v1/training-v1/curriculum_data.py",
        "scorer": PRIOR / "score_heldout.py", "plan": HERE / "PLAN.md",
        "data_preparer": HERE / "prepare_heldout.py",
        "cases": HERE / "data-v2/heldout-cases.json",
        "case_manifest": HERE / "data-v2/manifest.json",
        "data_review": HERE / "independent-data-review-v1.json",
        "selected_checkpoint": TRAINING / "mps-v1/training/step-00256.pt",
        "selection": TRAINING / "mps-v1/training/selection-frozen.json",
        "recovery_protocol": RECOVERY / "protocol-v2.json",
        "recovery_score": RECOVERY / "mps-v1/evaluation/development-score.json",
        "recovery_completion_review": RECOVERY / "independent-completion-review-v1.json",
        "recovery_parent_done": RECOVERY / "mps-v1/DONE.json",
        "recovery_child_done": RECOVERY / "mps-v1/evaluation/DONE.json",
        "recovery_parent_exit": RECOVERY / "mps-v1/exit.json",
        "recovery_child_exit": RECOVERY / "mps-v1/evaluation/exit.json",
        "recovery_supervisor_exit": RECOVERY / "mps-v1-supervisor-exit.json",
        "recovery_process_release": RECOVERY / "completed-process-release-v1.json",
    }
    preparation = [
        HERE / "build_protocol.py", HERE / "test_run.py", HERE / "test_prepare_heldout.py",
        HERE / "data-v1/UNAPPROVED.json",
        PRIOR / "test_score_heldout.py", PRIOR / "protocol-v3.json",
        CROSS / "long-context-curriculum-v1/prepare.py",
        TRAINING / "protocol-v1.json", TRAINING / "run.py",
        TRAINING / "score_development.py", TRAINING / "root-selection-review-v1.json",
        TRAINING / "independent-training-completion-review-v1.json",
        TRAINING / "mps-v1/FAILED.json", TRAINING / "mps-v1/training/FAILED.json",
        RECOVERY / "mps-v1/evaluation/measurement-sources.json",
        RECOVERY / "mps-v1/evaluation/measurement-reuse.json",
        RECOVERY / "run.py", RECOVERY / "launch.py",
    ]
    patterns = list(dict.fromkeys(prior["conflict_process_patterns"] + [
        "long-context-diversity-v1/training-v1/run.py --run",
        "long-context-diversity-v1/training-v1/run.py --child",
        "evaluation-recovery-v1/run.py --run", "evaluation-recovery-v1/run.py --child",
        "long-context-diversity-v1/heldout-v1/run.py --run",
        "long-context-diversity-v1/heldout-v1/run.py --child",
    ]))
    protocol = {
        "schema": "cross-family-long-context-diversity-heldout/v1",
        "quality_certified": False, "route_qualification": False,
        "seed": 20261007, "arms": prior["arms"], "max_new_tokens": 8,
        "memory_fraction": 0.75, "child_timeout_seconds": 21600,
        "supervisor_timeout_seconds": 21900,
        "min_memory_free_percent": 70, "min_disk_free_bytes": 30 * 1024**3,
        "evaluation_storage_budget": {
            "reserve_bytes": 30 * 1024**3, "journal_max_bytes": 256 * 1024**2,
            "concurrency_headroom_bytes": 1024**3, "phase_peak_bytes": 33554432000,
        },
        "models": prior["models"], "implementation_files": prior["implementation_files"],
        **{key: binding(path) for key, path in files.items()},
        "preparation_files": [binding(path) for path in preparation],
        "output_root": str((HERE / "mps-v1").relative_to(ROOT)),
        "conflict_process_patterns": patterns,
        "lock_path": prior["lock_path"], "lock_device": 16777232, "lock_inode": 175999365,
        "expected_cases": 768, "expected_rows": 6144,
        "scientific_scope": "One frozen candidate; fresh synthetic eight-record recall; 192 independent factual bases across four lengths and eight arms. No training, reselection, mesh route qualification, or speed claim.",
        "observed_runtime": {
            "python": platform.python_version(),
            "packages": {name: importlib.metadata.version(name) for name in (
                "torch", "transformers", "numpy", "safetensors", "tokenizers")},
            "cpu_observed_unix": time.time(),
        },
    }
    protocol["rejected_predecessor"] = binding(HERE / "protocol-v1.json")
    protocol["preparation_files"].append(protocol["rejected_predecessor"])
    protocol["preparation_files"].append(binding(HERE / "independent-cpu-findings-v1.json"))
    destination = HERE / "protocol-v2.json"
    with destination.open("x") as stream:
        json.dump(protocol, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(binding(destination), sort_keys=True))


if __name__ == "__main__":
    main()
