from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_public_fix_validation_rerun_improves_every_seed(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    script = root / "results" / "toy_fix_validation" / "generate.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--output-dir", str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr

    summary = json.loads(
        (tmp_path / "fix_validation_summary.json").read_text(encoding="utf-8")
    )
    aggregates = {row["variant"]: row for row in summary["aggregate"]}
    effect = summary["fix_effect"]

    assert summary["protocol"]["seeds"] == list(range(17, 27))
    assert effect["l2_improved_seeds"] == 10
    assert effect["l3_improved_seeds"] == 10
    assert effect["l2_mean_logit_reduction"] > 0.20
    assert (
        aggregates["recompute through L2"]["mean_logit_error"]
        < aggregates["mapped"]["mean_logit_error"]
    )
    assert (
        aggregates["recompute through L2"]["mean_top1_agreement"]
        > aggregates["mapped"]["mean_top1_agreement"]
    )
    assert aggregates["recompute through L3"]["max_logit_error"] < 1e-7
    assert aggregates["recompute through L3"]["min_top1_agreement"] == 1.0
    assert (tmp_path / "fix_validation_by_seed.csv").exists()
    assert (
        (tmp_path / "fix_validation.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    )
    assert (
        "<svg" in (tmp_path / "fix_validation.svg").read_text(encoding="utf-8")[:1000]
    )
