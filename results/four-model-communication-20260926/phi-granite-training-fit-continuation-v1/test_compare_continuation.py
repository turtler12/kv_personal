from __future__ import annotations
import importlib.util
import sys
from pathlib import Path
import pytest

HERE = Path(__file__).parent
s = importlib.util.spec_from_file_location("cmp", HERE / "compare_continuation.py")
assert s is not None and s.loader is not None
cmp = importlib.util.module_from_spec(s)
s.loader.exec_module(cmp)


def rows(kl):
    out = {}
    for c, v in [("starting_checkpoint", 0.04), ("continued_pure_kl", kl)]:
        out[c] = [
            {
                "bucket": b,
                "arms": {
                    "mapped_correct_source": {"kl": v, "nll_delta": v},
                    **{ctl: {"kl": v + 1, "nll_delta": v + 1} for ctl in cmp.CONTROLS},
                },
            }
            for b in cmp.BUCKETS
            for _ in range(8)
        ]
    return out


def means(slope):
    values = {str(e): 0.04 + slope * (e - 113) for e in range(33, 129)}
    return {bucket: dict(values) for bucket in cmp.BUCKETS}


def test_fit_classification():
    assert (
        cmp.summarize(rows(0.019), means(-0.001))["classification"]
        == "TRAIN_FIT_REACHED_AT_CUMULATIVE_2048"
    )


def test_still_declining_classification():
    assert (
        cmp.summarize(rows(0.03), means(-0.001))["classification"]
        == "TRAIN_FIT_NOT_REACHED_STILL_DECLINING"
    )


def test_plateau_classification():
    assert (
        cmp.summarize(rows(0.03), means(-0.00001))["classification"]
        == "TRAIN_FIT_NOT_REACHED_PLATEAU_CONSISTENT"
    )


def test_opposite_bucket_trends_are_not_averaged_together():
    trends = means(-0.00001)
    trends["approximately-512"] = {
        str(e): 0.04 - 0.001 * (e - 113) for e in range(33, 129)
    }
    decision = cmp.summarize(rows(0.03), trends)
    assert decision["buckets"]["approximately-256"]["plateau_consistent"] is True
    assert decision["buckets"]["approximately-512"]["plateau_consistent"] is False
    assert decision["classification"] == "TRAIN_FIT_NOT_REACHED_STILL_DECLINING"


def test_protocol_requires_weight_sweep_false(monkeypatch, tmp_path):
    import objective_switch

    monkeypatch.setitem(sys.modules, "objective_switch", objective_switch)
    payload = {"case_ids": [str(i) for i in range(16)]}
    v = {
        "schema": "phi-granite-training-fit-continuation-protocol/v1",
        "seed": 2026100108,
        "case_count": 16,
        "updates_per_arm": 1536,
        "training_arms": ["pure_kl"],
        "evaluation_candidates": list(cmp.CANDIDATES),
        "objectives": {"pure_kl": objective_switch.specification("pure_kl")},
        "checkpoint_steps": [512, 2048],
        "endpoint_step": 2048,
        "optimizer": {
            "name": "AdamW",
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "clip_norm": 1.0,
        },
        "timeout_seconds": 4200,
        "operator_timeout_seconds": 4260,
        "stage_timeout_seconds": {"training": 3000, "evaluation": 900},
        "starting_checkpoint": cmp.START,
        "fit_criterion_per_bucket": {"maximum_mean_native_kl": 0.02},
        "quality_certified": False,
        "promotion_allowed": False,
        "training_schedule_sha256": cmp.canonical(cmp._schedule(payload)),
        "code": {"comparator": {}},
        "source_fit_protocol": {"sha256": cmp.SOURCE_FIT_PROTOCOL_SHA},
        "source_comparison": {"sha256": cmp.SOURCE_FIT_COMPARISON_SHA},
        "source_completion_observations": {"sha256": cmp.SOURCE_FIT_COMPLETION_SHA},
        "source_independent_acceptance": {"sha256": cmp.SOURCE_FIT_ACCEPTANCE_SHA},
    }
    monkeypatch.setattr(cmp, "_local_binding", lambda *_a: None)
    original_json = cmp._json
    monkeypatch.setattr(
        cmp,
        "_json",
            lambda path: {
                "schema": "phi-granite-training-fit-diagnostic-retry-v2-independent-acceptance/v1",
                "verdict": "PASS_EXECUTION_FIT_NOT_DEMONSTRATED",
                "execution_validated": True,
                "quality_certified": False,
                "qualification_allowed": False,
            "promotion_allowed": False,
        }
        if path.name == "source-independent-acceptance-v1.json"
        else original_json(path),
    )
    assert (
        cmp._protocol(v, tmp_path / "p", payload)["objectives"]["pure_kl"][
            "weight_sweep"
        ]
        is False
    )
    v["objectives"]["pure_kl"].pop("weight_sweep")
    with pytest.raises(cmp.ComparisonError, match="contract"):
        cmp._protocol(v, tmp_path / "p", payload)


def test_actual_protocol_round_trip_includes_weight_sweep() -> None:
    payload = cmp._json(HERE / "cases-v1.json")
    protocol = cmp._json(HERE / "protocol-h100-v1.json")
    parsed = cmp._protocol(protocol, HERE / "protocol-h100-v1.json", payload)
    assert parsed["objectives"]["pure_kl"]["weight_sweep"] is False
