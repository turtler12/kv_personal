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
            "selected": {
                "rank": 8,
                "ridge_lambda": 0.01,
                "seed": 7,
                "variant": "mapped",
            },
            "ridge_selected": {"rank": 8, "alpha": 0.5, "checkpoint": "ckpt.pt"},
            "direct_baseline": {"variant": "direct", "f1": 0.20},
            "justification": "best validation f1 under firewall",
            "selection_firewall": {"final_test_seen": False},
            "verdict": "pass",
        },
    )
    ruler_eval = _write(
        tmp_path / "ruler-eval.json",
        {
            "aggregates": {
                "variant": [{"variant": "mapped", "f1": 0.9}],
                "variant_task": [
                    {
                        "variant": "mapped",
                        "task": "niah_single_2",
                        "f1": 0.9,
                        "precision": 1.0,
                        "recall": 0.8,
                    }
                ],
                "variant_context": [
                    {"variant": "mapped", "context_length": 4096, "f1": 0.9}
                ],
                "variant_task_context": [
                    {
                        "variant": "mapped",
                        "task": "niah_single_2",
                        "context_length": 4096,
                        "f1": 0.9,
                    }
                ],
                "variant_position": [
                    {"variant": "mapped", "position_bin": "late", "f1": 0.8}
                ],
                "variant_task_position": [
                    {
                        "variant": "mapped",
                        "task": "niah_single_2",
                        "position_bin": "late",
                        "f1": 0.8,
                    }
                ],
            },
            "per_example": [
                {
                    "case_id": "case-1",
                    "variant": "optimized_mapped",
                    "task": "niah_single_2",
                    "context_length": 4096,
                    "position_bins": ["early"],
                    "f1": 1.0,
                    "precision": 1.0,
                    "recall": 1.0,
                    "exact_set_match": True,
                    "hallucinated_count": 0,
                    "missing_count": 0,
                },
            ],
            "native_relative": [
                {"variant": "mapped", "delta_f1": -0.02, "delta_f1_ci": [-0.03, 0.01]}
            ],
            "validity": {"generation_truncation_gate_passed": True},
        },
    )
    ruler_acceptance = _write(
        tmp_path / "ruler-acceptance.json",
        {
            "outcome": "pass_ruler_pilot",
            "passed": True,
            "checks": [{"name": "synthetic", "passed": True}],
        },
    )
    longbench = _write(
        tmp_path / "longbench.json",
        {
            "variants": {
                "optimized_mapped": {"accuracy": 0.8, "n": 2},
                "target_native": {"accuracy": 0.85, "n": 2},
            },
            "category_slices": {
                "reasoning": {"optimized_mapped": 0.8, "target_native": 0.85}
            },
            "length_slices": {"8k": {"optimized_mapped": 0.8, "target_native": 0.85}},
            "mapped_minus_native_bootstrap_ci": [-0.1, 0.0],
            "optimized_minus_native": -0.05,
            "optimized_minus_native_bootstrap_ci": [-0.12, 0.02],
            "improvement_over_direct": 0.2,
            "improvement_over_mapped": 0.1,
            "disagreements": ["case-1"],
        },
    )
    notes = _write(
        tmp_path / "notes.json",
        {"decision": "Decision: synthetic.", "items": ["Synthetic execution note."]},
    )
    ttft = _write(
        tmp_path / "ttft-cost.json",
        {
            "models": {
                "source": {"id": "source", "revision": "s1"},
                "target": {"id": "target", "revision": "t1"},
            },
            "artifacts": {"ridge_mapper": {"path": "mapper.pt", "sha256": "abc"}},
            "cells": [
                {
                    "prefix_length": 4096,
                    "transferred_bytes": 1024,
                    "component_timings": {
                        "source_prefill": {
                            "p50_ms": 3,
                            "p95_ms": 4,
                            "mean_ms": 3.5,
                            "samples_ms": [3.0, 4.0],
                        }
                    },
                    "methods": {
                        "target_native": {
                            "e2e": {"p50_ms": 20, "p95_ms": 25, "mean_ms": 21},
                            "gpu_seconds_mean": {
                                "source_gpu_seconds": 0.0,
                                "target_gpu_seconds": 0.021,
                                "total_gpu_seconds": 0.021,
                            },
                            "active_compute_cost": {
                                "dollars_per_1000_requests_mean": 0.0204
                            },
                            "reserved_capacity_cost": {
                                "total_gpu_seconds_mean": 0.042,
                                "dollars_per_1000_requests_mean": 0.0408,
                            },
                            "transferred_bytes": 0,
                            "peak_allocated_gpu_memory_bytes": {"cuda:1": 2048},
                        },
                        "ridge_mapped": {
                            "e2e": {"p50_ms": 12, "p95_ms": 15, "mean_ms": 13},
                            "absolute_ms_saved_vs_target_native_p50": 8,
                            "speedup_vs_target_native_p50": 1.67,
                            "gpu_seconds_mean": {
                                "source_gpu_seconds": 0.004,
                                "target_gpu_seconds": 0.009,
                                "total_gpu_seconds": 0.013,
                            },
                            "active_compute_cost": {
                                "dollars_per_1000_requests_mean": 0.0126
                            },
                            "reserved_capacity_cost": {
                                "total_gpu_seconds_mean": 0.026,
                                "dollars_per_1000_requests_mean": 0.0253,
                            },
                            "transferred_bytes": 1024,
                            "peak_allocated_gpu_memory_bytes": {
                                "cuda:0": 1024,
                                "cuda:1": 2048,
                            },
                        },
                    },
                }
            ],
            "break_even": {"ridge_mapped": {"prefix_length": 2048}},
            "break_even_cost": {"ridge_mapped": {"prefix_length": 2048}},
        },
    )

    summary_out = tmp_path / "summary.json"
    markdown_out = tmp_path / "REPORT.md"
    manifest_out = tmp_path / "manifest.json"
    rc = campaign_report.main(
        [
            "--audit-json",
            str(audit),
            "--notes-json",
            str(notes),
            "--ruler-eval-json",
            str(ruler_eval),
            "--ruler-acceptance-json",
            str(ruler_acceptance),
            "--longbench-json",
            str(longbench),
            "--ttft-cost-json",
            str(ttft),
            "--summary-out",
            str(summary_out),
            "--markdown-out",
            str(markdown_out),
            "--manifest-out",
            str(manifest_out),
        ]
    )

    assert rc == 0
    summary = json.loads(summary_out.read_text(encoding="utf-8"))
    assert summary["schema_version"] == campaign_report.SCHEMA
    assert summary["conclusion"] == "pass"
    assert summary["audit"]["selected_mapper_parameters"]["rank"] == 8
    assert summary["audit"]["direct_comparison"]["variant"] == "direct"
    assert summary["ruler"]["by_task"][0]["precision"] == 1.0
    assert summary["ruler"]["by_task_length"][0]["context_length"] == 4096
    assert summary["longbench"]["disagreement_summary"]["n"] == 1
    assert (
        summary["longbench"]["paired_ci_and_improvements"]["improvement_over_direct"]
        == 0.2
    )
    assert summary["ttft_cost"]["ttft_rows"][1]["speedup_vs_target_native_p50"] == 1.67
    assert summary["ttft_cost"]["ttft_rows"][1]["saved_ms_vs_target_native_p50"] == 8
    assert summary["ttft_cost"]["cost_rows"][1]["transferred_bytes"] == 1024
    assert summary["ttft_cost"]["cost_rows"][1]["source_gpu_seconds"] == 0.004
    assert (
        summary["ttft_cost"]["cost_rows"][1]["active_dollars_per_1000_requests"]
        == 0.0126
    )
    assert "samples_ms" not in summary["ttft_cost"]["component_timings"][0]
    assert summary["ruler"]["representative_successes"][0]["case_id"] == "case-1"
    assert len(summary["provenance"]) == 6
    markdown = markdown_out.read_text(encoding="utf-8")
    assert "### Target deltas and CIs" in markdown
    assert "### TTFT p50/p95/mean, saved, and speedup" in markdown
    assert "best validation f1 under firewall" in markdown
    assert "Synthetic execution note." in markdown
    assert "## Arm definitions" in markdown
    assert "Target (8B native prefill)" in markdown
    assert "Ridge (map 4B cache)" in markdown
    assert "Source + NN" in markdown
    assert "| arm |" in markdown
    manifest = json.loads(manifest_out.read_text(encoding="utf-8"))
    assert {Path(entry["path"]).name for entry in manifest["entries"]} == {
        "summary.json",
        "REPORT.md",
    }


def test_campaign_report_absent_artifacts_are_not_invented(tmp_path: Path) -> None:
    summary_out = tmp_path / "summary.json"
    markdown_out = tmp_path / "REPORT.md"
    manifest_out = tmp_path / "manifest.json"

    campaign_report.main(
        [
            "--summary-out",
            str(summary_out),
            "--markdown-out",
            str(markdown_out),
            "--manifest-out",
            str(manifest_out),
        ]
    )

    summary = json.loads(summary_out.read_text(encoding="utf-8"))
    assert summary["conclusion"] == "inconclusive"
    assert summary["provenance"] == []
    assert summary["audit"] == {"available": False}
    assert summary["ttft_cost"] == {"available": False}
    assert "not reported" in markdown_out.read_text(encoding="utf-8")


def test_arm_display_labels_follow_learned_base_mode() -> None:
    direct_summary = {"audit": {"selected": {"base_mode": "direct"}}}
    ridge_summary = {"audit": {"selected": {"base_mode": "ridge"}}}

    assert (
        campaign_report.arm_display_labels(direct_summary)["optimized_mapped"]
        == "Source + NN"
    )
    assert (
        campaign_report.arm_display_labels(ridge_summary)["optimized_mapped"]
        == "Ridge + NN"
    )

    rows = campaign_report.public_arm_rows(
        [
            {
                "variant": "target_native",
                "answers": {"direct": "A", "mapped": "B", "optimized_mapped": "C"},
            }
        ],
        campaign_report.arm_display_labels(direct_summary),
    )
    assert rows == [
        {
            "arm": "Target (8B native prefill)",
            "answers": {
                "Direct (copy 4B cache)": "A",
                "Ridge (map 4B cache)": "B",
                "Source + NN": "C",
            },
        }
    ]
