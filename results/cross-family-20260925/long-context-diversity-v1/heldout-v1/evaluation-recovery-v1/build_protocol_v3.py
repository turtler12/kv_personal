#!/usr/bin/env python3
"""Rebind the path-validation repair while preserving all scientific inputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
EXPECTED_V2 = "0999b739b1da6bf7ce6280f73d7cfc71fb8e5fe437ef83dea763693f2c71f0d3"


def binding(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    return {"path": str(path.relative_to(ROOT)), "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest()}


def main() -> None:
    old_path = HERE / "protocol-v2.json"
    if binding(old_path)["sha256"] != EXPECTED_V2:
        raise ValueError("frozen v2 protocol changed")
    original = json.loads(old_path.read_text())
    release = json.loads((HERE / "failed-process-release-recovery-v1.json").read_text())
    if not release["physical_release_verified"] or release["exec_exit_code"] != 1:
        raise ValueError("failed v2 recovery has not been released")
    protocol = dict(original)
    protocol["runner"] = binding(HERE / "run-v3.py")
    protocol["output_root"] = str((HERE / "mps-v2").relative_to(ROOT))
    protocol["conflict_process_patterns"] = original["conflict_process_patterns"] + [
        "heldout-v1/evaluation-recovery-v1/run-v3.py --run",
        "heldout-v1/evaluation-recovery-v1/run-v3.py --child",
    ]
    additions = [HERE / name for name in (
        "build_protocol_v3.py", "test_run_v3.py", "protocol-v2.json", "run.py",
        "independent-cpu-review-v2.json", "startup-failure-review-v1.json",
        "failed-process-release-recovery-v1.json", "mps-v1-launch.json",
        "mps-v1-supervisor.log", "mps-v1-supervisor-exit.json",
    )]
    additions.extend(sorted((HERE / "mps-v1").rglob("*.json")))
    protocol["preparation_files"] = original["preparation_files"] + [binding(p) for p in additions]
    changed = {key for key in original if protocol[key] != original[key]}
    if changed != {"runner", "output_root", "conflict_process_patterns", "preparation_files"}:
        raise ValueError("unexpected protocol change")
    destination = HERE / "protocol-v3.json"
    with destination.open("x") as stream:
        json.dump(protocol, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps(binding(destination), sort_keys=True))


if __name__ == "__main__":
    main()
