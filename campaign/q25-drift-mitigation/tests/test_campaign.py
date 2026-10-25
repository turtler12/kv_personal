from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
SPEC = importlib.util.spec_from_file_location("q25_drift_core", HERE / "core.py")
core = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
sys.modules[SPEC.name] = core
SPEC.loader.exec_module(core)
PLOT_SPEC = importlib.util.spec_from_file_location("q25_drift_plot", HERE / "plot_results.py")
plot_results = importlib.util.module_from_spec(PLOT_SPEC)
assert PLOT_SPEC.loader
sys.modules[PLOT_SPEC.name] = plot_results
PLOT_SPEC.loader.exec_module(plot_results)
NINE_SPEC = importlib.util.spec_from_file_location("q25_drift_nine", HERE / "build_nine_summary.py")
nine = importlib.util.module_from_spec(NINE_SPEC)
assert NINE_SPEC.loader
sys.modules[NINE_SPEC.name] = nine
NINE_SPEC.loader.exec_module(nine)
BASE = ROOT / "sweeps/1018_g2n8_3b.json"


def test_config_derivation_uses_distill_knobs_and_is_deterministic():
    from kvt.runconfig import RunConfig

    base = core.load_json(BASE)
    first = core.build_variants(base, onpolicy_frac=0.4)
    second = core.build_variants(base, onpolicy_frac=0.4)
    assert first == second
    assert first["baseline-replay"] == base
    assert first["anchor-aware"]["learned"]["anchor_tokens"] == 128
    assert first["anchor-aware"]["learned"].get("data", "corpus") == "corpus"
    rollout = first["rollout-mlp"]["learned"]
    assert rollout.get("anchor_tokens", 0) == 0
    assert rollout["adapter"] == "mlp"
    assert rollout["train_roles"] == "value"
    assert rollout["onpolicy_frac"] == 0.4
    assert rollout["loss_attn_out"] == 0.25
    assert rollout["loss_hidden"] == 0.1
    assert first["anchor-aware"]["run_hash"] != base["run_hash"]
    assert first["rollout-mlp"]["run_hash"] != first["anchor-aware"]["run_hash"]
    RunConfig.from_dict(first["anchor-aware"]).stage_configs()
    RunConfig.from_dict(first["rollout-mlp"]).stage_configs()


def test_materialize_does_not_mutate_frozen_baseline(tmp_path):
    before = BASE.read_bytes()
    core.materialize(BASE, tmp_path, onpolicy_frac=0.25)
    assert BASE.read_bytes() == before
    assert (tmp_path / "baseline-replay.json").read_bytes() == (
        json.dumps(json.loads(before), indent=2, sort_keys=True) + "\n"
    ).encode()
    assert core.validate_materialized(BASE, tmp_path) == []


def test_smoke_configs_are_bounded_real_gpu_fits():
    from kvt.runconfig import RunConfig

    smoke = core.build_smoke_variants(core.load_json(BASE))
    for candidate in smoke.values():
        learned = candidate["learned"]
        assert learned["n_train"] == 16
        assert learned["n_heldout"] == 4
        assert learned["continuation"] == 128
        assert learned["steps"] == 20
        RunConfig.from_dict(candidate).stage_configs()
    assert smoke["anchor-aware"]["learned"]["context_len"] == 2048
    assert smoke["rollout-mlp"]["learned"]["context_len"] == 12288
    assert smoke["rollout-mlp"]["learned"]["train_roles"] == "value"


def test_validation_detects_provenance_or_config_tampering(tmp_path):
    core.materialize(BASE, tmp_path)
    candidate = core.load_json(tmp_path / "anchor-aware.json")
    candidate["learned"]["anchor_tokens"] = 64
    core.atomic_json(tmp_path / "anchor-aware.json", candidate)
    assert "non-deterministic or modified config: anchor-aware.json" in core.validate_materialized(BASE, tmp_path)


def test_promotion_gates_and_staged_selection():
    passing = {"variant": "anchor-aware", "quality_ratio": 0.995, "drift_reduction": 0.2,
               "latency_overhead": 0.1, "failure_rate": 0.0}
    failing = {"variant": "rollout-mlp", "quality_ratio": 0.98, "drift_reduction": 0.3,
               "latency_overhead": 0.1, "failure_rate": 0.0}
    assert core.select_runs("smoke") == list(core.VARIANT_ORDER)
    assert core.promotion_decision(passing)["promote"] is True
    decision = core.promotion_decision(failing)
    assert decision["promote"] is False
    assert decision["checks"]["quality"] is False
    assert core.select_runs("promote", [passing, failing]) == ["baseline-replay", "anchor-aware"]


def test_refresh_policy_tiers_and_disabled_baseline():
    assert core.select_refresh(tier="low")["native_window"] == 128
    assert core.select_refresh(tier="medium")["native_window"] == 512
    assert core.select_refresh(tier="high")["native_window"] == 2048
    assert core.select_refresh({"drift_score": 0.2, "attention_divergence": 0.2,
                                "hidden_divergence": 0.2})["risk_tier"] == "low"
    assert core.select_refresh({"drift_score": 0.5, "attention_divergence": 0.5,
                                "hidden_divergence": 0.5})["risk_tier"] == "medium"
    assert core.select_refresh({"drift_score": 0.9, "attention_divergence": 0.9,
                                "hidden_divergence": 0.9})["risk_tier"] == "high"
    assert core.select_refresh(enabled=False) == {
        "policy": "disabled", "risk_tier": None, "risk_score": None, "native_window": None,
    }


def test_onpolicy_fraction_is_bounded():
    with pytest.raises(ValueError, match="onpolicy_frac"):
        core.build_variants(core.load_json(BASE), 1.1)


def test_routing_sends_short_or_contextless_requests_native():
    short = core.route_request(context_tokens=180, tier="high")
    assert short == {"route": "native-decode",
                     "reason": "context shorter than 1024 tokens", "refresh": None}
    contextless = core.route_request(context_tokens=9000, reusable_context=False, tier="high")
    assert contextless["route"] == "native-decode"
    assert contextless["reason"] == "no reusable context"
    long_request = core.route_request(context_tokens=9000, tier="high")
    assert long_request["route"] == "transfer"
    assert long_request["refresh"]["native_window"] == 2048
    degenerate = core.route_request(context_tokens=1500, tier="high")
    assert degenerate == {"route": "native-decode",
                          "reason": "refresh window covers the whole context", "refresh": None}
    assert core.refresh_policy_config()["routing"]["min_context_tokens"] == 1024
    with pytest.raises(ValueError, match="context_tokens"):
        core.route_request(context_tokens=-1)


def test_measured_smoke_summary_matches_raw_benchmark_rows():
    results = HERE / "results"
    summary = core.load_json(results / "smoke-summary.json")
    files = {
        "frozen_transfer_window128": "baseline-eval.json",
        "anchor_aware_window128": "anchor-eval.json",
        "rollout_value_only_window128": "rollout-eval.json",
        "frozen_transfer_window512": "baseline-win512-eval.json",
        "frozen_transfer_window2048": "baseline-win2048-eval.json",
    }

    def transfer_mean(path: Path) -> float:
        rows = core.load_json(path)["rows"]
        scores = []
        for row in rows:
            keys = [key for key in row if key.startswith("A->B") and not key.endswith("_ci")]
            assert len(keys) == 1
            scores.append(row[keys[0]])
        return sum(scores) / len(scores)

    for key, filename in files.items():
        assert transfer_mean(results / filename) == pytest.approx(summary["quality_means"][key])
    assert summary["decision"]["promote_anchor_aware"] is False
    assert summary["decision"]["promote_rollout_value_only_mlp"] is False
    assert summary["decision"]["promote_high_risk_window2048"] is True
    measured = plot_results.measured_means(results)
    for filename, key in {
        "baseline-eval.json": "frozen_transfer_window128",
        "anchor-eval.json": "anchor_aware_window128",
        "rollout-eval.json": "rollout_value_only_window128",
        "baseline-win512-eval.json": "frozen_transfer_window512",
        "baseline-win2048-eval.json": "frozen_transfer_window2048",
    }.items():
        assert measured[filename] == pytest.approx(summary["quality_means"][key])


def test_grouped_benchmark_profile_uses_exact_paired_rows():
    results = HERE / "results"
    profiles, sample_count = plot_results.benchmark_profiles(results)
    assert sample_count == 20
    transfer = "3B→72B transfer\n+ 2,048-token refresh"
    assert profiles == {
        "arc_challenge_abcd": {
            "3B native": 0.90, "7B native": 0.95, transfer: 0.15, "72B native": 0.95,
        },
        "quality_abcd": {
            "3B native": 0.80, "7B native": 0.60, transfer: 0.70, "72B native": 0.90,
        },
        "contractnli_abcd": {
            "3B native": 0.30, "7B native": 0.30, transfer: 0.65, "72B native": 0.90,
        },
        "longhealth_abcd": {
            "3B native": 0.75, "7B native": 0.80, transfer: 0.65, "72B native": 0.90,
        },
    }
    means = {
        series: sum(row[series] for row in profiles.values()) / len(profiles)
        for series, _color in plot_results.PROFILE_SERIES
    }
    assert means == pytest.approx({
        "3B native": 0.6875,
        "7B native": 0.6625,
        transfer: 0.5375,
        "72B native": 0.9125,
    })


def test_large_smoke_profile_uses_exact_n100_rows():
    results = HERE / "results"
    profiles, sample_count = plot_results.benchmark_profiles(
        results,
        paired_filename="baseline-win2048-eval-n100.json",
        native7_filename="native7-eval-n100.json",
        expected_examples=100,
    )
    transfer = "3B→72B transfer\n+ 2,048-token refresh"
    assert sample_count == 100
    assert profiles == {
        "arc_challenge_abcd": {
            "3B native": 0.81, "7B native": 0.91, transfer: 0.29, "72B native": 0.97,
        },
        "quality_abcd": {
            "3B native": 0.66, "7B native": 0.70, transfer: 0.75, "72B native": 0.90,
        },
        "contractnli_abcd": {
            "3B native": 0.22, "7B native": 0.27, transfer: 0.69, "72B native": 0.80,
        },
        "longhealth_abcd": {
            "3B native": 0.74, "7B native": 0.82, transfer: 0.67, "72B native": 0.88,
        },
    }
    means = {
        series: sum(row[series] for row in profiles.values()) / len(profiles)
        for series, _color in plot_results.PROFILE_SERIES
    }
    assert means == pytest.approx({
        "3B native": 0.6075,
        "7B native": 0.675,
        transfer: 0.60,
        "72B native": 0.8875,
    })


def test_large_smoke_refresh_gain_matches_raw_controls():
    results = HERE / "results"
    control = plot_results.transfer_mean(results / "baseline-win128-eval-n100.json")
    refreshed = plot_results.transfer_mean(results / "baseline-win2048-eval-n100.json")
    summary = core.load_json(results / "large-smoke-summary.json")
    assert control == pytest.approx(0.51)
    assert refreshed == pytest.approx(0.60)
    assert refreshed - control == pytest.approx(summary["refresh_effect"]["absolute"])
    assert refreshed / control - 1 == pytest.approx(summary["refresh_effect"]["relative"])


def test_nine_benchmark_summary_matches_raw_artifacts():
    results = HERE / "results"
    summary = core.load_json(results / "nine-benchmark-summary-n100.json")
    rebuilt = nine.build_summary(results, ROOT / "campaign/q25-full-benchmark/results/q25-full.json")
    assert summary == json.loads(json.dumps(rebuilt))
    means = summary["means"]
    assert means["routed_system"] == pytest.approx(0.7245862652048218)
    assert means["native_3b"] == pytest.approx(0.5767452135493373)
    assert means["native_7b"] == pytest.approx(0.6460808378334151)
    assert means["native_72b"] == pytest.approx(0.7948769977635957)
    assert means["routed_system"] > means["native_3b"]
    assert means["routed_system"] > means["native_7b"]
    assert summary["routed_vs"]["fraction_of_72b"] == pytest.approx(0.9115703023781813)
    # routing is consistent with the policy: every native-decode benchmark would be
    # routed native by context length, every transfer benchmark would be transferred
    for name, row in summary["benchmarks"].items():
        if row["route"] == "native-decode":
            assert row["routed_system"] == row["native_72b"]
        else:
            assert row["routed_system"] == row["transfer"]
    assert sorted(summary["benchmarks"]) == sorted(nine.BENCH_ORDER)


def test_nine_benchmark_routed_values_come_from_measured_rows():
    results = HERE / "results"
    summary = core.load_json(results / "nine-benchmark-summary-n100.json")
    extra = nine.paired_rows(results / "baseline-win2048-extra5-n100.json")
    assert extra["bamboo_paperqa_16k_abcd"]["transfer"] == pytest.approx(
        summary["benchmarks"]["bamboo_paperqa_16k_abcd"]["routed_system"])
    assert extra["longbench2_28k_abcd"]["transfer"] == pytest.approx(
        summary["benchmarks"]["longbench2_28k_abcd"]["routed_system"])
    assert extra["hellaswag_abcd"]["native_72b"] == pytest.approx(
        summary["benchmarks"]["hellaswag_abcd"]["routed_system"])
    zebra = nine.zebra_subset(ROOT / "campaign/q25-full-benchmark/results/q25-full.json")
    assert zebra["n"] == 100
    assert zebra["means"]["native-72b"] == pytest.approx(
        summary["benchmarks"]["zebralogic"]["routed_system"])
