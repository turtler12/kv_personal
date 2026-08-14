from __future__ import annotations

import json

import numpy as np
import pytest

from router.research.real_kv_transfer.cache_interventions import (
    DIAGNOSTIC_WARNING,
    SCHEMA_VERSION,
    InterventionSpec,
    aggregate_intervention_results,
    apply_intervention_spec,
    boundary_metrics,
    completed_sample_ids,
    cumulative_replacement,
    deterministic_intervention_specs,
    load_progress,
    replace_target_layer,
    run_cache_interventions,
)


def _cache(base: float, layers: int = 3):
    return tuple(
        (
            np.full((1, 1, 2, 2), base + layer, dtype=np.float32),
            np.full((1, 1, 2, 2), base + 10 + layer, dtype=np.float32),
        )
        for layer in range(layers)
    )


def test_replace_target_layer_supports_k_v_and_kv_without_mutating_other_layers():
    mapped = _cache(0)
    oracle = _cache(100)

    k_only = replace_target_layer(mapped, oracle, target_layer=1, part="k")
    assert np.array_equal(k_only[1][0], oracle[1][0])
    assert np.array_equal(k_only[1][1], mapped[1][1])
    assert np.array_equal(k_only[0][0], mapped[0][0])

    v_only = replace_target_layer(mapped, oracle, target_layer=1, part="v")
    assert np.array_equal(v_only[1][0], mapped[1][0])
    assert np.array_equal(v_only[1][1], oracle[1][1])

    both = replace_target_layer(mapped, oracle, target_layer=1, part="kv")
    assert np.array_equal(both[1][0], oracle[1][0])
    assert np.array_equal(both[1][1], oracle[1][1])


def test_cumulative_replacement_bottom_up_and_top_down_are_layer_bounded():
    mapped = _cache(0)
    oracle = _cache(100)

    bottom = cumulative_replacement(
        mapped, oracle, target_layer=1, part="kv", direction="bottom_up"
    )
    assert np.array_equal(bottom[0][0], oracle[0][0])
    assert np.array_equal(bottom[1][1], oracle[1][1])
    assert np.array_equal(bottom[2][0], mapped[2][0])

    top = cumulative_replacement(mapped, oracle, target_layer=1, part="k", direction="top_down")
    assert np.array_equal(top[0][0], mapped[0][0])
    assert np.array_equal(top[1][0], oracle[1][0])
    assert np.array_equal(top[2][0], oracle[2][0])
    assert np.array_equal(top[2][1], mapped[2][1])


def test_deterministic_specs_and_apply_intervention_spec():
    specs = deterministic_intervention_specs(2)
    assert [spec.id for spec in specs[:4]] == [
        "single:layer0:k",
        "single:layer1:k",
        "single:layer0:v",
        "single:layer1:v",
    ]
    assert len(specs) == 18
    assert deterministic_intervention_specs(2) == specs

    mapped = _cache(0, layers=2)
    oracle = _cache(100, layers=2)
    result = apply_intervention_spec(
        mapped, oracle, InterventionSpec(direction="top_down", part="v", target_layer=0)
    )
    assert np.array_equal(result[0][1], oracle[0][1])
    assert np.array_equal(result[1][1], oracle[1][1])
    assert np.array_equal(result[1][0], mapped[1][0])


def test_boundary_metrics_include_kl_top1_attention_and_optional_forced_kl():
    oracle_logits = np.array([[4.0, 1.0, -2.0]])
    candidate_logits = np.array([[3.0, 2.0, -2.0]])
    metrics = boundary_metrics(
        oracle_logits,
        candidate_logits,
        oracle_attention=[np.array([1.0, 0.0]), np.array([0.0, 1.0])],
        candidate_attention=[np.array([1.0, 0.0]), np.array([0.0, 1.0])],
        forced_multistep_kl=0.25,
    )
    assert metrics["boundary_kl"] > 0.0
    assert metrics["top1_agreement"] == 1.0
    assert metrics["attention_cosine"] == pytest.approx(1.0)
    assert metrics["oracle_forced_multistep_kl"] == 0.25


def test_boundary_attention_compares_last_prefill_token_to_boundary_decode():
    oracle_attention = [np.array([[[9.0, 9.0], [1.0, 0.0]]])]
    candidate_attention = [np.array([[[1.0, 0.0]]])]

    metrics = boundary_metrics(
        np.array([[2.0, 0.0]]),
        np.array([[2.0, 0.0]]),
        oracle_attention=oracle_attention,
        candidate_attention=candidate_attention,
    )

    assert metrics["attention_cosine"] == pytest.approx(1.0)


def test_runner_rejects_fake_forced_multistep_before_loading_models(tmp_path):
    with pytest.raises(ValueError, match="true oracle-forced diagnostic executor"):
        run_cache_interventions(
            tmp_path / "missing-config.yaml",
            tmp_path / "missing-run",
            tmp_path / "output.json",
            forced_multistep_tokens=1,
        )


def test_aggregate_ranks_by_all_diagnostic_metrics():
    rows = [
        {"spec_id": "a", "metrics": {"boundary_kl": 0.4, "top1_agreement": 0.0, "attention_cosine": 0.5, "oracle_forced_multistep_kl": 0.6}},
        {"spec_id": "a", "metrics": {"boundary_kl": 0.2, "top1_agreement": 1.0, "attention_cosine": 0.7, "oracle_forced_multistep_kl": 0.2}},
        {"spec_id": "b", "metrics": {"boundary_kl": 0.1, "top1_agreement": 1.0, "attention_cosine": 0.9, "oracle_forced_multistep_kl": 0.3}},
    ]
    aggregate = aggregate_intervention_results(rows)
    assert aggregate["count"] == 3
    assert aggregate["rankings"]["boundary_kl_lowest"][0]["spec_id"] == "b"
    assert aggregate["rankings"]["top1_agreement_highest"][0]["spec_id"] == "b"
    assert aggregate["rankings"]["attention_cosine_highest"][0]["spec_id"] == "b"
    assert aggregate["rankings"]["oracle_forced_multistep_kl_lowest"][0]["spec_id"] == "b"
    a = next(item for item in aggregate["specs"] if item["spec_id"] == "a")
    assert a["mean_metrics"]["boundary_kl"] == pytest.approx(0.3)


def test_progress_resume_helpers_and_warning(tmp_path):
    path = tmp_path / "progress.json"
    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "in_progress",
        "warning": DIAGNOSTIC_WARNING,
        "samples": [{"sample_id": "exact-1"}, {"sample_id": "hash-2"}],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_progress(path)
    assert loaded == payload
    assert completed_sample_ids(loaded) == {"exact-1", "hash-2"}
    assert "not a serving method" in DIAGNOSTIC_WARNING

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema_version": "old"}), encoding="utf-8")
    with pytest.raises(ValueError, match="incompatible"):
        load_progress(bad)
