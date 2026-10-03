#!/usr/bin/env python3
"""Freeze additive recovery inputs without changing the original heldout."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
ORIGINAL = HERE.parent
REUSED = ("native", "split_native", "mapped")


def binding(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
            "sha256": digest.hexdigest()}


def main() -> None:
    original_protocol = ORIGINAL / "protocol-v2.json"
    original = json.loads(original_protocol.read_text())
    if binding(original_protocol)["sha256"] != "caae13fc130bd4eec2a98625e88d360f9d7ab8c2ee90e81e6500bcfc0061c97d":
        raise ValueError("original heldout protocol changed")
    cases = json.loads((ROOT / original["cases"]["path"]).read_text())
    parity_ids = [case["id"] for case in cases[:8]]
    if [case["bucket"] for case in cases[:8]] != [90, 256, 512, 1024] * 2:
        raise ValueError("first two frozen bases do not cover the four lengths in order")
    evaluated = ORIGINAL / "mps-v1/evaluation"
    files = {
        "runner": HERE / "run.py", "supervisor": HERE / "launch.py",
        "recovery_plan": HERE / "PLAN.md",
        "original_runner": ORIGINAL / "run.py",
        "original_supervisor": ORIGINAL / "launch.py",
        "original_tests": ORIGINAL / "test_run.py",
        "original_protocol": original_protocol,
        "original_failed": evaluated / "FAILED.json",
        "original_child_exit": evaluated / "exit.json",
        "original_parent_failed": ORIGINAL / "mps-v1/FAILED.json",
        "original_parent_exit": ORIGINAL / "mps-v1/exit.json",
        "original_launch": ORIGINAL / "mps-v1-launch.json",
        "original_supervisor_exit": ORIGINAL / "mps-v1-supervisor-exit.json",
        "original_process_release": ORIGINAL / "failed-process-release-v1.json",
        "original_completed_arms_review": ORIGINAL / "independent-completed-arms-review-v1.json",
        "original_runtime": evaluated / "runtime.json",
        "original_combined_rows": evaluated / "combined-rows.jsonl",
        "original_target_forwards": evaluated / "target-forwards.jsonl",
        "original_source_forwards": evaluated / "source-forwards.jsonl",
        "original_memory": evaluated / "memory-observations.jsonl",
        "original_admissions": evaluated / "resource-admissions.jsonl",
    }
    protocol = {
        **original,
        "schema": "cross-family-long-context-diversity-heldout-recovery/v1",
        **{name: binding(path) for name, path in files.items()},
        "remaining_arms": ["wrong_source", "wrong_native", "targetzero", "no_context", "sourcezero"],
        "parity_arms": ["native", "mapped"], "parity_case_ids": parity_ids,
        "parity_rows": 16, "expected_reused_rows": 2304,
        "expected_new_rows": 3840, "expected_total_rows": 6144,
        "training_performed": False, "reselection_performed": False,
        "launch_min_free_bytes": 36401033216,
        "empirical_transient_margin_bytes": 2846601216,
        "original_raw_rows": {arm: binding(evaluated / f"raw-{arm}-rows.jsonl") for arm in REUSED},
        "original_arm_done": {arm: binding(evaluated / f"{arm}-DONE.json") for arm in REUSED},
        "original_output": str(evaluated.relative_to(ROOT)),
        "output_root": str((HERE / "mps-v1").relative_to(ROOT)),
        "scientific_scope": "Complete five missing controls with three audited reused arms. Same failed heldout candidate and gates; no training/reselection or certification.",
    }
    protocol["conflict_process_patterns"] = list(dict.fromkeys(original["conflict_process_patterns"] + [
        "heldout-v1/evaluation-recovery-v1/run.py --run",
        "heldout-v1/evaluation-recovery-v1/run.py --child",
    ]))
    protocol["preparation_files"] = original["preparation_files"] + [binding(path) for path in (
        HERE / "build_protocol.py", HERE / "test_run.py", ORIGINAL / "independent-cpu-review-v2.json",
        ORIGINAL / "root-cpu-validation-v2.json", ORIGINAL / "mps-v1-supervisor.log",
        evaluated / "raw-native-summary.json", evaluated / "raw-split_native-summary.json",
        evaluated / "raw-mapped-summary.json",
        HERE / "protocol-v1.json", HERE / "UNAPPROVED-protocol-v1.json",
    )]
    destination = HERE / "protocol-v2.json"
    with destination.open("x") as stream:
        json.dump(protocol, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps(binding(destination), sort_keys=True))


if __name__ == "__main__":
    main()
