from __future__ import annotations

import json

import numpy as np
import pytest

from router.research.real_kv_transfer.diagnostic_interventions import (
    BASELINE_SPEC_ID,
    SCHEMA_VERSION,
    DiagnosticInterventionRunner,
    aggregate_stage_a,
    completed_keys,
    load_progress,
    read_mapper_k,
    run_real_checkpoint_interventions,
    run_stage_b_forced,
    select_top_specs,
    stage_a_specs,
)


def _cache(base: float, layers: int = 2):
    return tuple(
        (
            np.full((1, 1, 2, 2), base + layer, dtype=np.float64),
            np.full((1, 1, 2, 2), base + 10 + layer, dtype=np.float64),
        )
        for layer in range(layers)
    )


def test_stage_a_spec_filtering_and_oracle_replaced_layer_counts():
    specs = stage_a_specs(3)
    assert specs[0].id == BASELINE_SPEC_ID
    assert len(specs) == 1 + 3 * 3 + 2 * 3
    assert all(not (spec.direction in {"bottom_up", "top_down"} and spec.part != "kv") for spec in specs)
    assert [spec.oracle_replaced_layers for spec in specs if spec.id.startswith("bottom_up")] == [1, 2, 3]
    assert [spec.oracle_replaced_layers for spec in specs if spec.id.startswith("top_down")] == [3, 2, 1]


def test_baseline_relative_aggregation_and_top_spec_selection():
    rows = [
        {"status": "ok", "sample_id": "s1", "spec_id": BASELINE_SPEC_ID, "oracle_replaced_layers": 0, "metrics": {"boundary_kl": 10.0, "top1_agreement": 0.0, "attention_cosine": 0.1}},
        {"status": "ok", "sample_id": "s1", "spec_id": "single:layer0:k", "oracle_replaced_layers": 1, "metrics": {"boundary_kl": 5.0, "top1_agreement": 1.0, "attention_cosine": 0.8}},
        {"status": "ok", "sample_id": "s1", "spec_id": "bottom_up:layer1:kv", "oracle_replaced_layers": 2, "metrics": {"boundary_kl": 2.0, "top1_agreement": 1.0, "attention_cosine": 0.9}},
        {"status": "ok", "sample_id": "s2", "spec_id": BASELINE_SPEC_ID, "oracle_replaced_layers": 0, "metrics": {"boundary_kl": 4.0, "top1_agreement": 0.0, "attention_cosine": 0.1}},
        {"status": "ok", "sample_id": "s2", "spec_id": "single:layer0:k", "oracle_replaced_layers": 1, "metrics": {"boundary_kl": 3.0, "top1_agreement": 1.0, "attention_cosine": 0.8}},
        {"status": "ok", "sample_id": "s2", "spec_id": "bottom_up:layer1:kv", "oracle_replaced_layers": 2, "metrics": {"boundary_kl": 1.0, "top1_agreement": 1.0, "attention_cosine": 0.9}},
    ]
    aggregate = aggregate_stage_a(rows)
    assert aggregate["baseline_samples"] == 2
    assert aggregate["rankings"]["relative_kl_reduction_highest"][0]["spec_id"] == "bottom_up:layer1:kv"
    assert select_top_specs(aggregate, top_specs=1) == ("bottom_up:layer1:kv",)
    best = aggregate["rankings"]["relative_kl_reduction_highest"][0]
    assert best["mean_metrics"]["relative_kl_reduction"] == pytest.approx((0.8 + 0.75) / 2)


def test_stage_b_true_forced_delegation_uses_callback_and_checkpoints():
    calls = []

    def forced(model, oracle_logits, oracle_cache, candidate_logits, candidate_cache, *, steps):
        calls.append((model, oracle_logits, oracle_cache, candidate_logits, candidate_cache, steps))
        return np.zeros((1, steps, 2)), np.ones((1, steps, 2)), [7] * steps

    def fidelity(ref, cand, *, checkpoints):
        return {"checkpoints": {int(step): {"mean_kl_from_oracle": float(step)} for step in checkpoints}}

    result = run_stage_b_forced(
        model="model",
        oracle_logits="oref",
        oracle_cache="ocache",
        candidate_logits="cref",
        candidate_cache="ccache",
        checkpoints=(1, 3),
        oracle_forced_fn=forced,
        fidelity_fn=fidelity,
    )
    assert calls == [("model", "oref", "ocache", "cref", "ccache", 3)]
    assert result["oracle_forced_tokens"] == [7, 7, 7]
    assert result["oracle_forced"]["checkpoints"][3]["mean_kl_from_oracle"] == 3.0


def test_validation_split_guard_rejects_final_before_heavy_loading(tmp_path):
    with pytest.raises(ValueError, match="test/final"):
        run_real_checkpoint_interventions(
            config=tmp_path / "config.yaml",
            run_dir=tmp_path,
            replay=None,
            output=tmp_path / "out.json",
            count=1,
            chunk_offset=0,
            dataset_split="final",
            mapper_k=1,
        )


def test_resume_shape_and_mapper_k_from_replay(tmp_path):
    replay = tmp_path / "replay.json"
    replay.write_text(json.dumps({"selection": {"selected_k": 4}}), encoding="utf-8")
    assert read_mapper_k(replay, None) == 4
    assert read_mapper_k(replay, 2) == 2

    progress = {
        "schema_version": SCHEMA_VERSION,
        "stage_a_rows": [{"status": "ok", "sample_id": "s", "spec_id": BASELINE_SPEC_ID}],
        "stage_b_rows": [{"status": "ok", "sample_id": "s", "spec_id": "single:layer0:k"}],
    }
    path = tmp_path / "progress.json"
    path.write_text(json.dumps(progress), encoding="utf-8")
    loaded = load_progress(path)
    assert completed_keys(loaded, "A") == {("s", BASELINE_SPEC_ID)}
    assert completed_keys(loaded, "B") == {("s", "single:layer0:k")}


def test_injected_runner_outputs_baseline_stage_a_and_stage_b_top_specs(tmp_path):
    samples = [{"tokens": [1, 2, 3], "exact_id": "s1", "token_hash": "h1"}]
    mapped = _cache(0)
    oracle = _cache(100)
    forced_calls = []

    def prepare(sample):
        return {
            "target_model": "target",
            "oracle_logits": np.array([[0.0, 2.0]]),
            "oracle_prefix_cache": oracle,
            "oracle_full_cache": oracle,
            "oracle_attentions": [np.array([[[0.0, 1.0], [1.0, 0.0]]]) for _ in range(2)],
        }

    def map_prefix(prepared):
        return mapped

    def decode(cache, prepared):
        replaced = sum(float(layer[0].mean() > 50.0) + float(layer[1].mean() > 50.0) for layer in cache)
        # More oracle replacement moves candidate closer to oracle argmax.
        return {
            "logits": np.array([[0.0, replaced / 2.0]]),
            "cache": cache,
            "attentions": [np.array([[1.0, 0.0]]) for _ in range(2)],
        }

    def forced(model, oracle_logits, oracle_cache, candidate_logits, candidate_cache, *, steps):
        forced_calls.append({"model": model, "steps": steps, "candidate_logits": candidate_logits})
        return np.zeros((1, steps, 2)), np.zeros((1, steps, 2)), [1] * steps

    def fidelity(ref, cand, *, checkpoints):
        return {"checkpoints": {int(step): {"mean_kl_from_oracle": 0.0} for step in checkpoints}}

    runner = DiagnosticInterventionRunner(
        samples=samples,
        mapper_k=2,
        prepare_fn=prepare,
        map_prefix_fn=map_prefix,
        decode_fn=decode,
        forced_fn=forced,
        fidelity_fn=fidelity,
        output=tmp_path / "diag.json",
        oracle_checkpoints=(1, 2),
        top_specs=1,
        forced_samples=1,
        resume=False,
    )
    result = runner.run()
    assert result["status"] == "complete"
    assert any(row["spec_id"] == BASELINE_SPEC_ID for row in result["stage_a_rows"])
    assert result["stage_a_aggregate"]["rankings"]["relative_kl_reduction_highest"][0]["spec_id"] != BASELINE_SPEC_ID
    assert [row["spec_id"] for row in result["stage_b_rows"]][0] == BASELINE_SPEC_ID
    assert len(result["stage_b_rows"]) == 2
    assert forced_calls and forced_calls[0]["steps"] == 2
    assert "not a serving method" in result["warning"]
