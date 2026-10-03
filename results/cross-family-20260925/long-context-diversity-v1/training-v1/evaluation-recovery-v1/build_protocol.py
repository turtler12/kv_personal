"""Freeze evaluation-only continuation without altering failed training evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
ROOT = TRAINING.parents[3]
ORIGINAL = TRAINING / "mps-v1/training"
COMPLETED_LABELS = (
    "selection-step-00000-mapped", "selection-step-00128-mapped",
    "selection-step-00256-mapped", "selection-step-00384-mapped",
    "selection-step-00512-mapped", "reference-native",
    "reference-split_native", "reference-wrong_native", "reference-targetzero",
)
REMAINING_LABELS = (
    "reference-no_context", "baseline-wrong_source", "baseline-sourcezero",
    "selected-wrong_source", "selected-sourcezero",
)


def bind(path: Path) -> dict[str, Any]:
    path = path.resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
            "sha256": digest.hexdigest()}


def build(output_name: str = "mps-v1") -> dict[str, Any]:
    if Path(output_name).name != output_name or output_name in ("", ".", ".."):
        raise ValueError("output name must be a single directory name")
    old = json.loads((TRAINING / "protocol-v1.json").read_text())
    selection = json.loads((ORIGINAL / "selection-frozen.json").read_text())
    if (selection.get("step") != 256 or selection.get("frozen_before_controls") is not True
            or selection.get("sha256") != "fe6b451e518895ca1470c9011b9b14dce70e95c26f78f00ddec089471f1bbaae"):
        raise ValueError("original frozen selection changed")
    found = {path.name.removeprefix("measurement-").removesuffix(".json")
             for path in ORIGINAL.glob("measurement-*.json")}
    if found != set(COMPLETED_LABELS):
        raise ValueError("original completed measurement coverage changed")
    dev = json.loads((ROOT / old["dev_cases"]["path"]).read_text())
    parity = [case["id"] for case in dev
              if case["base_id"] == dev[0]["base_id"]
              and case["evaluation_query_index"] in (0, 7)]
    if len(parity) != 8:
        raise ValueError("parity case selection must cover eight cases")
    direct = {
        "runner": HERE / "run.py", "supervisor": HERE / "launch.py",
        "original_runner": TRAINING / "run.py",
        "scorer": TRAINING / "score_development.py",
        "recovery_contract": HERE / "EXECUTION-CONTRACT.md",
        "original_protocol": TRAINING / "protocol-v1.json",
        "original_failed": ORIGINAL / "FAILED.json",
        "original_runtime": ORIGINAL / "runtime.json",
        "original_selection": ORIGINAL / "selection-frozen.json",
        "original_candidates": ORIGINAL / "selection-candidates.json",
        "selected_checkpoint": Path(selection["path"]),
    }
    prepared = list(old["preparation_files"])
    prepared.extend(bind(path) for path in (
        HERE / "build_protocol.py", HERE / "test_run.py",
        HERE / "independent-provenance-review-v1.json",
        TRAINING / "independent-training-completion-review-v1.json",
        TRAINING / "root-selection-review-v1.json",
        TRAINING / "independent-baseline-review-v1.json",
        TRAINING / "independent-step128-review-v1.json",
        TRAINING / "independent-step256-review-v1.json",
        TRAINING / "independent-final-milestones-native-review-v1.json",
        TRAINING / "independent-split-native-review-v1.json",
        TRAINING / "independent-wrong-native-review-v1.json",
        TRAINING / "independent-targetzero-failure-review-v1.json",
        TRAINING / "failed-process-release-v1.json",
        TRAINING / "mps-v1/FAILED.json", TRAINING / "mps-v1/exit.json",
        ORIGINAL / "exit.json", TRAINING / "mps-v1-supervisor-exit.json",
    ))
    copied = ("old_driver", "frozen_helper", "curriculum_data", "plan", "dev_cases",
              "data_manifest", "data_review", "v8_checkpoint", "models",
              "implementation_files", "lock_path", "lock_device", "lock_inode")
    return {
        "schema": "cross-family-long-context-diversity-evaluation-recovery/v1",
        "seed": 20261005, "development_only": True,
        "quality_certified": False, "route_qualification": False,
        "training_performed": False, "reselection_performed": False,
        "memory_fraction": 0.75, "child_timeout_seconds": 21600,
        "min_disk_free_bytes": 32212254720, "min_memory_free_percent": 70,
        "evaluation_storage_budget": {"reserve_bytes": 32212254720,
                                      "journal_max_bytes": 268435456,
                                      "concurrency_headroom_bytes": 1073741824,
                                      "phase_peak_bytes": 33554432000},
        "original_output": str(ORIGINAL.relative_to(ROOT)),
        "output_root": str((HERE / output_name).relative_to(ROOT)),
        "remaining_labels": list(REMAINING_LABELS),
        "parity_case_ids": parity, "parity_nll_abs_tolerance": 1e-6,
        "original_measurements": {label: bind(ORIGINAL / f"measurement-{label}.json")
                                  for label in COMPLETED_LABELS},
        **{key: bind(path) for key, path in direct.items()},
        **{key: old[key] for key in copied},
        "preparation_files": prepared,
        "conflict_process_patterns": old["conflict_process_patterns"] + [
            "evaluation-recovery-v1/run.py --run",
            "evaluation-recovery-v1/run.py --child",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--output-name", default="mps-v1")
    args = parser.parse_args()
    protocol = build(args.output_name)
    with args.output.resolve().open("x") as stream:
        json.dump(protocol, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"protocol": bind(args.output.resolve())}))
