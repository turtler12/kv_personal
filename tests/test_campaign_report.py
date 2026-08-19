from __future__ import annotations

import json
from pathlib import Path

from research.router.research.real_kv_transfer import campaign_report


def _write(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_campaign_report_full_synthetic_fixtures(tmp_path: Path) -> None:
    audit = _write(
        tmp_path / "audit.json",
        {
            "campaign_id": "synthetic-campaign",
            "selected": {"rank": 8, "ridge_lambda": 0.01, "seed": 7, "variant": "mapped"},
            "direct_score": 0.20,
            "ridge_score": 0.45,
            "verdict": "pass",
        },
    )
    ruler_eval = _write(
        tmp_path / "ruler-eval.json",
        {
            "per_example": [
                {"variant": "mapped", "task": "niah_single_2", "context_length": 4096, "position": "early", "f1": 1.0},
                {"variant": "mapped", "task": "niah_single_2", "context_length": 4096, "position": "late", "f1": 0.8},
                {"variant": "direct", "task": "niah_single_2", "context_length": 4096, "position": "early", "f1": 0.2},
            ],
            "native_relative": [{"variant": "mapped", "delta_f1": -0.02}],
        },
    )
    ruler_acceptance = _write(tmp_path / "ruler-acceptance.json", {"verdict": "pass", "checks": [{"name": "synthetic", "passed": True}]})
    longbench = _write(
        tmp_path / "longbench.json",
        {
            "per_example": [
                {"variant": "mapped", "category": "reasoning", "length": "8k", "correct": 1, "target_native_answer": "A", "mapped_answer": "B"},
                {"variant": "mapped", "category": "reasoning", "length": "8k", "correct": 0},
            ]
        },
    )
    ttft = _write(tmp_path / "ttft-cost.json", {"ttft": {"mapped_ms": 12.5}, "cost": {"gpu_seconds": 3.0}, "break_even": {"requests": 10}})

    summary_out = tmp_path / "summary.json"
    markdown_out = tmp_path / "REPORT.md"
    manifest_out = tmp_path / "manifest.json"
    rc = campaign_report.main(
        [
            "--audit-json", str(audit),
            "--ruler-eval-json", str(ruler_eval),
            "--ruler-acceptance-json", str(ruler_acceptance),
            "--longbench-json", str(longbench),
            "--ttft-cost-json", str(ttft),
            "--summary-out", str(summary_out),
            "--markdown-out", str(markdown_out),
            "--manifest-out", str(manifest_out),
        ]
    )

    assert rc == 0
    summary = json.loads(summary_out.read_text(encoding="utf-8"))
    assert summary["schema_version"] == campaign_report.SCHEMA
    assert summary["conclusion"] == "pass"
    assert summary["audit"]["selected_mapper_parameters"]["rank"] == 8
    assert summary["ruler"]["by_task"][1]["mean_f1"] == 0.9
    assert summary["longbench"]["disagreement_summary"]["n"] == 1
    assert len(summary["provenance"]) == 5
    assert "## Limitations" in markdown_out.read_text(encoding="utf-8")
    manifest = json.loads(manifest_out.read_text(encoding="utf-8"))
    assert {Path(entry["path"]).name for entry in manifest["entries"]} == {"summary.json", "REPORT.md"}


def test_campaign_report_absent_artifacts_are_not_invented(tmp_path: Path) -> None:
    summary_out = tmp_path / "summary.json"
    markdown_out = tmp_path / "REPORT.md"
    manifest_out = tmp_path / "manifest.json"

    campaign_report.main(["--summary-out", str(summary_out), "--markdown-out", str(markdown_out), "--manifest-out", str(manifest_out)])

    summary = json.loads(summary_out.read_text(encoding="utf-8"))
    assert summary["conclusion"] == "inconclusive"
    assert summary["provenance"] == []
    assert summary["audit"] == {"available": False}
    assert summary["ttft_cost"] == {"available": False}
    assert "not reported" in markdown_out.read_text(encoding="utf-8")
