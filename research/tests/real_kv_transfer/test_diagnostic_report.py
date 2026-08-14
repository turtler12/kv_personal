from __future__ import annotations

import json

import pytest

from router.research.real_kv_transfer.diagnostic_report import (
    build_diagnostic_report,
    main,
    render_markdown,
)


def _replay(*, status: str = "complete", selected_delta: float = 0.0, selected_k: int = 2) -> dict:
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
        "selection": {"selected_k": selected_k},
    }


def _interventions(*, status: str = "complete", include_baseline: bool = True, specs: list[dict] | None = None) -> dict:
    specs = specs or [
        {"spec_id": "mapped", "count": 2, "mean_metrics": {"boundary_kl": 1.0}},
        {"spec_id": "single:layer0:kv", "count": 2, "mean_metrics": {"boundary_kl": 0.19}},
        {"spec_id": "bottom_up:layer1:kv", "count": 2, "mean_metrics": {"boundary_kl": 0.19}},
        {"spec_id": "bottom_up:layer2:kv", "count": 2, "mean_metrics": {"boundary_kl": 0.10}},
    ]
    if not include_baseline:
        specs = [spec for spec in specs if spec.get("spec_id") != "mapped"]
    return {
        "schema_version": "kv-transfer-oracle-cache-interventions/v1",
        "status": status,
        "mapped_baseline_spec_id": "mapped" if include_baseline else "missing",
        "aggregate": {"count": 8, "specs": specs},
    }


def test_build_report_orders_stages_and_routes_localized_anchor_when_interventions_are_complete() -> None:
    report = build_diagnostic_report(_replay(selected_delta=0.0), _interventions())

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
    assert report["replay"]["paired_delta_to_baseline_mean"] == pytest.approx(0.0)
    minimal = report["interventions"]["minimal_80pct_boundary_kl_reduction"]
    assert minimal["found"] is True
    assert minimal["spec_id"] == "single:layer0:kv"
    assert minimal["oracle_replaced_layer_count"] == 1
    assert minimal["boundary_kl_reduction"] == pytest.approx(0.81)
    assert minimal["localized_layer_limit"] == 1
    assert minimal["within_localized_budget"] is True
    assert report["recommended_branch"] == "localized_target_anchor"


def test_selection_fix_requires_different_selected_k_and_negative_paired_delta() -> None:
    diffuse = _interventions(
        specs=[
            {"spec_id": "mapped", "mean_metrics": {"boundary_kl": 1.0}},
            {
                "spec_id": "single:layer0:kv",
                "oracle_replaced_layer_count": 1,
                "mean_metrics": {"boundary_kl": 0.5},
            },
        ]
    )
    assert (
        build_diagnostic_report(_replay(selected_delta=-0.2, selected_k=2), diffuse)[
            "recommended_branch"
        ]
        == "selection_fix"
    )
    assert (
        build_diagnostic_report(
            _replay(selected_delta=-0.2, selected_k=2), _interventions()
        )["recommended_branch"]
        == "localized_target_anchor"
    )
    assert build_diagnostic_report(_replay(selected_delta=0.1, selected_k=2), _interventions())["recommended_branch"] == "localized_target_anchor"
    assert build_diagnostic_report(_replay(selected_delta=0.0, selected_k=1), _interventions())["recommended_branch"] == "localized_target_anchor"


def test_incomplete_replay_does_not_claim_success_and_routes_undetermined() -> None:
    report = build_diagnostic_report(_replay(status="in_progress"), _interventions(status="in_progress"))
    markdown = render_markdown(report)

    assert report["recommended_branch"] == "undetermined"
    assert "Do not claim success" in report["stages"][0]["decision"]
    assert "Treat replay as incomplete" in report["stages"][1]["decision"]
    assert "conservatively" in report["stages"][2]["decision"]
    assert "Selected k=2 is compared to baseline k=1 with paired multistep KL aggregate" in markdown


def test_missing_intervention_baseline_routes_intervention_pending_without_reduction_claim() -> None:
    report = build_diagnostic_report(_replay(), _interventions(include_baseline=False))

    assert report["interventions"]["mapped_baseline_boundary_kl"] is None
    assert report["interventions"]["minimal_80pct_boundary_kl_reduction"] is None
    assert report["recommended_branch"] == "intervention_pending"
    assert "No explicit mapped baseline" in report["stages"][2]["decision"]


def test_missing_or_incomplete_interventions_route_intervention_pending() -> None:
    assert build_diagnostic_report(_replay())["recommended_branch"] == "intervention_pending"
    assert build_diagnostic_report(_replay(), _interventions(status="in_progress"))["recommended_branch"] == "intervention_pending"


def test_top_down_layer_count_unknown_unless_explicit_count_present() -> None:
    top_down_unknown = _interventions(
        specs=[
            {"spec_id": "mapped", "mean_metrics": {"boundary_kl": 1.0}},
            {"spec_id": "top_down:layer2:kv", "mean_metrics": {"boundary_kl": 0.05}},
        ]
    )
    unknown_report = build_diagnostic_report(_replay(), top_down_unknown)
    assert unknown_report["interventions"]["minimal_80pct_boundary_kl_reduction"]["found"] is False
    assert unknown_report["recommended_branch"] == "diffuse_representation"

    top_down_explicit = _interventions(
        specs=[
            {"spec_id": "mapped", "mean_metrics": {"boundary_kl": 1.0}},
            {"spec_id": "top_down:layer2:kv", "oracle_replaced_layer_count": 5, "mean_metrics": {"boundary_kl": 0.05}},
            {"spec_id": "top_down:layer0:kv", "oracle_replaced_layer_count": 12, "mean_metrics": {"boundary_kl": 0.0}},
        ]
    )
    explicit_report = build_diagnostic_report(_replay(), top_down_explicit)
    minimal = explicit_report["interventions"]["minimal_80pct_boundary_kl_reduction"]
    assert minimal["found"] is True
    assert minimal["oracle_replaced_layer_count"] == 5
    assert minimal["localized_layer_limit"] == 4
    assert minimal["within_localized_budget"] is False
    assert explicit_report["recommended_branch"] == "diffuse_representation"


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
