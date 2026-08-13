# pyright: reportPrivateUsage=false
"""Artifact-level tests for interruption-safe KV-transfer diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from router.research.real_kv_transfer.execution import (
    _build_similarity_diagnostics,
    _write_evaluation_progress,
)
from router.research.real_kv_transfer.layer_selection import LayerPairScore
from router.research.real_kv_transfer.pipeline import (
    RealKvTransferPipeline,
    _build_layer_diagnostics,
)


def test_layer_diagnostics_preserve_r2_relevance_ranks_and_k4_selection() -> None:
    scores: list[LayerPairScore] = []
    for target_layer in (0, 1):
        for source_layer, score in enumerate((0.2, 0.8, 0.8, 0.5, 0.1)):
            scores.append(
                LayerPairScore(
                    source_layer=source_layer,
                    target_layer=target_layer,
                    key_r2=score + 0.05,
                    value_r2=score - 0.05,
                    mean_r2=score,
                )
            )

    result = _build_layer_diagnostics(
        scores,
        k=4,
        selected_source_layers_by_target={0: (1, 2, 3, 0), 1: (1, 2, 3, 0)},
    )

    assert result["k"] == 4
    first = result["target_layers"][0]
    assert first["selected_source_layers"] == [1, 2, 3, 0]
    assert [row["source_layer"] for row in first["ranked_source_candidates"]] == [1, 2, 3, 0, 4]
    assert [row["relevance_rank"] for row in first["selected_sources"]] == [1, 2, 3, 4]
    assert first["ranked_source_candidates"][0]["key_r2"] == pytest.approx(0.85)
    assert first["ranked_source_candidates"][0]["value_r2"] == pytest.approx(0.75)
    assert first["ranked_source_candidates"][0]["relevance_score"] == pytest.approx(0.8)


def test_similarity_diagnostics_save_initial_final_and_delta_per_layer_and_sample() -> None:
    diagnostics = _build_similarity_diagnostics(
        sample_ids=[{"exact_id": "a"}, {"exact_id": "b"}, {"exact_id": "pending"}],
        next_kl={"direct": [2.0, 1.0], "mapped": [1.0, 0.5]},
        next_top1={"direct": [0.0, 1.0], "mapped": [1.0, 1.0]},
        next_top5={"direct": [0.2, 0.4], "mapped": [0.6, 0.8]},
        attention={"direct": [0.2, 0.4], "mapped": [0.5, 0.7]},
        per_layer_attention={
            "direct": [[0.1, 0.3], [0.3, 0.5]],
            "mapped": [[0.4, 0.6], [0.6, 0.8]],
        },
    )

    assert diagnostics["status"] == "in_progress"
    assert diagnostics["completed_samples"] == 2
    attention = diagnostics["aggregate"]["attention_output_cosine"]
    assert attention["initial_direct_mean"] == pytest.approx(0.3)
    assert attention["final_mapped_mean"] == pytest.approx(0.6)
    assert attention["difference_final_minus_initial"] == pytest.approx(0.3)
    kl = diagnostics["aggregate"]["next_token_kl_from_oracle"]
    assert kl["improvement"] == pytest.approx(0.75)
    assert diagnostics["per_layer_attention_output_cosine"][0][
        "difference_final_minus_initial"
    ] == pytest.approx(0.3)
    assert diagnostics["per_sample"][0]["sample_id"] == {"exact_id": "a"}


def test_positional_encoding_diagnostics_record_both_rope_configs_and_saved_stride(
    tmp_path: Path,
) -> None:
    compatibility = {
        role: {
            "transformer": {
                "rope": {
                    "rope_theta": theta,
                    "rope_scaling": None,
                    "max_position_embeddings": 40_960,
                }
            }
        }
        for role, theta in (("source", 1_000_000), ("target", 2_000_000))
    }
    (tmp_path / "compatibility_manifest.json").write_text(
        json.dumps(compatibility), encoding="utf-8"
    )
    pipeline = cast(
        Any,
        SimpleNamespace(
            run_dir=tmp_path,
            data=SimpleNamespace(calibration_sequence_length=16),
            config=SimpleNamespace(
                source=SimpleNamespace(model_id="source", revision="source-revision"),
                target=SimpleNamespace(model_id="target", revision="target-revision"),
                transfer=SimpleNamespace(capture_stride=4),
            ),
        ),
    )

    RealKvTransferPipeline._write_positional_encoding_diagnostics(pipeline)

    path = tmp_path / "positional_encoding.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["source"]["rope"]["rope_theta"] == 1_000_000
    assert payload["target"]["rope"]["rope_theta"] == 2_000_000
    assert payload["position_ids"]["calibration_saved_for_fit"] == {
        "count": 4,
        "start": 0,
        "step": 4,
        "stop_exclusive": 16,
    }
    assert "content space" in payload["transformations"]["evaluation"]
    assert path.with_name("positional_encoding.json.sha256").is_file()


def test_evaluation_progress_is_atomic_and_contains_raw_partial_observations(
    tmp_path: Path,
) -> None:
    mapper = tmp_path / "fit" / "mapper-k4.safetensors"
    pipeline = cast(
        Any,
        SimpleNamespace(run_dir=tmp_path, selected_mapper_path=lambda: mapper),
    )
    variants = ("oracle", "reinjection", "direct", "mapped")
    scalar_rows = {name: [float(index)] for index, name in enumerate(variants)}
    layer_rows = {name: [[float(index), float(index + 1)]] for index, name in enumerate(variants)}
    rollout: dict[str, list[dict[str, float | int | bool]]] = {name: [] for name in variants}

    _write_evaluation_progress(
        pipeline,
        status="in_progress",
        phase="wikitext",
        wiki_ids=[{"exact_id": "done"}, {"exact_id": "pending"}],
        nlls={name: list(values) for name, values in scalar_rows.items()},
        next_kl={name: list(values) for name, values in scalar_rows.items()},
        next_top1={name: list(values) for name, values in scalar_rows.items()},
        next_top5={name: list(values) for name, values in scalar_rows.items()},
        attention={name: list(values) for name, values in scalar_rows.items()},
        per_layer_attention=layer_rows,
        rollout=rollout,
        task_correct={"piqa": {name: [1.0] for name in variants}},
        task_details={
            "piqa": [
                {
                    "exact_id": "task-done",
                    "label": 1,
                    "variants": {"mapped": {"choice_nll": [2.0, 1.0]}},
                }
            ]
        },
        task_ids={"piqa": ["task-done", "task-pending"]},
        task_expected={"piqa": 2},
    )

    path = tmp_path / "evaluation" / "progress.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["phase"] == "wikitext"
    assert payload["wikitext"]["completed_samples"] == 1
    assert payload["wikitext"]["completed_sample_ids"] == [{"exact_id": "done"}]
    assert payload["wikitext"]["per_layer_attention_output_cosine"]["mapped"] == [[3.0, 4.0]]
    assert payload["tasks"]["piqa"]["completed_sample_ids"] == ["task-done"]
    assert payload["tasks"]["piqa"]["samples"][0]["variants"]["mapped"]["choice_nll"] == [
        2.0,
        1.0,
    ]
    assert path.with_name("progress.json.sha256").is_file()
