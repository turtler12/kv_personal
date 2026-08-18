from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).parents[2] / "kv-transfer" / "generate_minitron_llama_report.py"
spec = importlib.util.spec_from_file_location("generate_minitron_llama_report", MODULE_PATH)
assert spec and spec.loader
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def populate_campaign(root: Path) -> None:
    write_json(root / "screen-selection.json", {"selected": [{"arm_id": "s01"}]})
    write_json(root / "validation-selection.json", {"selected": [{"arm_id": "s01", "validation_kl32": 0.2}]})
    write_json(root / "confirmation-selection.json", {"selected": {"arm_id": "s01", "mean_validation_kl32": 0.18}})
    write_json(root / "final/learned/final_summary.json", {"final_kl32": 0.12, "final_kl32_se": 0.01, "final_top1": 0.84, "sample_count": 2})
    write_json(root / "final/ridge-comparator/final_summary.json", {"final_kl32": 0.2, "final_kl32_se": 0.02, "final_top1": 0.8, "sample_count": 2})
    write_json(root / "final/learned/final_samples.json", [{"learned_kl32": 0.1, "base_kl32": 0.2}, {"learned_kl32": 0.2, "base_kl32": 0.3}])
    write_json(root / "final/ridge-comparator/final_samples.json", [{"ridge_kl32": 0.2, "direct_kl32": 0.25}, {"ridge_kl32": 0.3, "direct_kl32": 0.2}])
    write_json(root / "ttft-four-way.json", {"cells": [{"prefix_length": 128, "timings": {"direct_online": {"p50_ms": 3}, "ridge_mapping": {"p50_ms": 1}, "ridge_online": {"p50_ms": 4}, "learned_mapping": {"p50_ms": 2}, "learned_online": {"p50_ms": 5}, "native_prefill": {"p50_ms": 40}}}, {"prefix_length": 256, "timings": {"direct_online": {"p50_ms": 4}, "ridge_mapping": {"p50_ms": 1}, "ridge_online": {"p50_ms": 5}, "learned_mapping": {"p50_ms": 2}, "learned_online": {"p50_ms": 6}, "native_prefill": {"p50_ms": 70}}}]})
    write_json(root / "screen/s01/worker-result.json", {"exit_status": 0, "started_at_utc": "2026-01-01T00:00:00Z", "finished_at_utc": "2026-01-01T00:01:00Z"})


def test_build_report_writes_deterministic_tables_and_native_reference(tmp_path: Path) -> None:
    root = tmp_path / "campaign"
    populate_campaign(root)

    summary = report.build_report(root, tmp_path / "out")

    assert summary["schema_version"] == "minitron-llama-four-way-report/v1"
    native = next(row for row in summary["quality"] if row["method"] == "native")
    assert native["kl32"] == 0.0
    assert native["top1"] == 1.0
    learned = next(row for row in summary["quality"] if row["method"] == "learned")
    assert learned["paired_sample_count"] == 2
    assert learned["mean_delta_kl32"] == pytest.approx(-0.1)
    ridge_256 = next(row for row in summary["ttft"] if row["method"] == "ridge" and row["prefix_length"] == 256)
    assert ridge_256["ttft_p50_ms"] == 6
    for name in ["summary.json", "quality.csv", "ttft.csv", "worker_cost.csv", "REPORT.md", "quality.png", "quality.svg", "ttft_vs_prefix.png", "ttft_vs_prefix.svg", "quality_vs_ttft_256.png", "quality_vs_ttft_256.svg", "training_selection_cost.png", "training_selection_cost.svg"]:
        assert (tmp_path / "out" / name).is_file(), name


def test_build_report_fails_clearly_for_missing_required_artifact(tmp_path: Path) -> None:
    root = tmp_path / "campaign"
    write_json(root / "screen-selection.json", {"selected": []})

    with pytest.raises(report.MissingArtifactError, match="validation-selection.json"):
        report.build_report(root, tmp_path / "out")


def test_build_report_refuses_to_fabricate_missing_quality(tmp_path: Path) -> None:
    root = tmp_path / "campaign"
    populate_campaign(root)
    write_json(root / "final/learned/final_summary.json", {"final_top1": 0.9})

    with pytest.raises(ValueError, match="missing required quality metrics for learned"):
        report.build_report(root, tmp_path / "out")
