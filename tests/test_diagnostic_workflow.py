from __future__ import annotations

import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "research" / "kv-transfer" / "run_diagnostic_phase.sh"


def test_full_diagnostic_profile_matches_bounded_runbook_defaults(tmp_path: Path) -> None:
    run_dir = tmp_path / "dry-run"
    environment = os.environ.copy()
    environment.update({"KV_DIAGNOSTIC_DRY_RUN": "1", "KV_DIAGNOSTIC_PROFILE": "full"})

    completed = subprocess.run(
        [str(SCRIPT), str(run_dir), "all"],
        cwd=ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )

    replay = next(
        line for line in completed.stdout.splitlines() if "diagnostic_execution replay" in line
    )
    interventions = next(
        line for line in completed.stdout.splitlines() if "diagnostic_interventions" in line
    )

    assert "--count 48" in replay
    assert "--chunk-offset 0" in replay
    assert "--rollout-tokens 64" in replay
    assert "--count 24" in interventions
    assert "--chunk-offset 48" in interventions
    assert not run_dir.exists()
