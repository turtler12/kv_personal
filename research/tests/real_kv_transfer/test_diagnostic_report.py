from __future__ import annotations

import json

import pytest

from router.research.real_kv_transfer.diagnostic_report import (
    build_diagnostic_report,
    main,
    render_markdown,
)


def _replay(*, status: str = "complete", selected_delta: float = -0.2) -> dict:
    return {
        "schema_version": "kv-transfer-k-replay/v1",
        "status": status,
        "aggregate": {
            "schema_version": "kv-transfer-k-replay/v1",
            "baseline_k": 1,
            "primary_metric": "multistep_kl",
            "sample_count": 2,
            "candidates": [
                {
                    "k": 1,
                    "n": 2,
                    "primary_metric": "multistep_kl",
                    "primary_mean": 1.0,
                    "paired_delta_to_baseline_mean": 0.0,
                    "metrics": {"multistep_kl": {"mean": 1.0, "n": 2}},
                },
                {
                    "k": 2,
                    "n": 2,
                    "primary_metric": "multistep_kl",
                    "primary_mean": 1.0 + selected_delta,
                    "paired_delta_to_baseline_mean": selected_delta,
                    "metrics": {"multistep_kl": {"mean": 1.0 + selected_delta, "n": 2}},
                },
            ],
        },
        "selection": {"selected_k": 2},
    }


def _interventions(*, status: str = "complete", include_baseline: bool = True) -> dict:
    specs = [
        {"spec_id": "mapped", "count": 2, "mean_metrics": {"boundary_kl": 1.0}},
        {"spec_id": "single:layer0:kv", "count": 2, "mean_metrics": {"boundary_kl": 0.40}},
        {"spec_id": "bottom_up:layer1:kv", "count": 2, "mean_metrics": {"boundary_kl": 0.19}},
        {"spec_id": "bottom_up:layer2:kv", "count": 2, "mean_metrics": {"boundary_kl": 0.10}},
    ]
    if not include_baseline:
        specs = specs[1:]
    return {
        "schema_version": "kv-transfer-oracle-cache-interventions/v1",
        "status": status,
        "mapped_baseline_spec_id": "mapped" if include_baseline else "missing",
        "aggregate": {"count": 8, "specs": specs},
    }


def test_build_report_orders_stages_and_routes_localized_anchor() -> None:
    report = build_diagnostic_report(_replay(), _interventions())

    assert report["schema_version"] == "kv-transfer-diagnostic-report/v1"
    assert [stage["name"] for stage in report["stages"]] == [
        "artifact_readiness",
        "k_replay_selection",
        "oracle_intervention_localization",
        "recommended_branch",
    ]
    assert all(set(stage) == {"name", "hypothesis", "observation", "decision"} for stage in report["stages"])
    assert report["replay"]["selected_k"] == 2
    assert report["replay"]["baseline_k"] == 1
    assert report["replay"]["paired_delta_to_baseline_mean"] == pytest.approx(-0.2)
    minimal = report["interventions"]["minimal_80pct_boundary_kl_reduction"]
    assert minimal["found"] is True
    assert minimal["spec_id"] == "bottom_up:layer1:kv"
    assert minimal["oracle_replaced_layer_count"] == 2
    assert minimal["boundary_kl_reduction"] == pytest.approx(0.81)
    assert report["recommended_branch"] == "localized_target_anchor"


def test_incomplete_replay_does_not_claim_success_and_routes_selection_fix() -> None:
    report = build_diagnostic_report(_replay(status="in_progress"), _interventions(status="in_progress"))
    markdown = render_markdown(report)

    assert report["recommended_branch"] == "selection_fix"
    assert "Do not claim success" in report["stages"][0]["decision"]
    assert "Treat replay as incomplete" in report["stages"][1]["decision"]
    assert "Treat interventions as incomplete" in report["stages"][2]["decision"]
    assert "Selected k=2 is compared to baseline k=1 with paired multistep KL aggregate" in markdown


def test_missing_intervention_baseline_avoids_reduction_claim() -> None:
    report = build_diagnostic_report(_replay(), _interventions(include_baseline=False))

    assert report["interventions"]["mapped_baseline_boundary_kl"] is None
    assert report["interventions"]["minimal_80pct_boundary_kl_reduction"] is None
    assert report["recommended_branch"] == "diffuse_representation"
    assert "No explicit mapped baseline" in report["stages"][2]["decision"]


def test_complete_replay_without_interventions_can_route_diffuse_representation() -> None:
    report = build_diagnostic_report(_replay())

    assert report["interventions"] is None
    assert [stage["name"] for stage in report["stages"]] == [
        "artifact_readiness",
        "k_replay_selection",
        "recommended_branch",
    ]
    assert report["recommended_branch"] == "diffuse_representation"


def test_cli_writes_json_and_markdown(tmp_path) -> None:
    replay_path = tmp_path / "replay.json"
    intervention_path = tmp_path / "interventions.json"
    output_json = tmp_path / "report.json"
    output_markdown = tmp_path / "report.md"
    replay_path.write_text(json.dumps(_replay()), encoding="utf-8")
    intervention_path.write_text(json.dumps(_interventions()), encoding="utf-8")

    main(
        [
            "--replay-json",
            str(replay_path),
            "--intervention-json",
            str(intervention_path),
            "--output-json",
            str(output_json),
            "--output-markdown",
            str(output_markdown),
        ]
    )

    payload = json.loads(output_json.read_text(encoding="utf-8"))
    assert payload["recommended_branch"] == "localized_target_anchor"
    assert output_markdown.read_text(encoding="utf-8").startswith("# KV Transfer Diagnostic Narrative")
