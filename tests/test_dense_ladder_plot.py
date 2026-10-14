from __future__ import annotations

import json
from pathlib import Path

import pytest

from research.dense_ladder import plot


def _row(
    source: str,
    target: str,
    task: str,
    item_id: str,
    mode: str,
    correct: bool,
    *,
    regime: str | None = None,
    sample: str = "sample-a",
) -> dict:
    return {
        "schema": plot.SCHEMA,
        "provenance": {
            "sample_manifest_sha": sample,
            "prompt_protocol": "plain-v1",
            "metric_protocol": "forced-choice-v1",
            "study_type": "pilot",
            "phase1_steps": 20,
            "phase2_steps": 10,
            "checkpoint_sha": "checkpoint-a",
        },
        "source_node": source,
        "target_node": target,
        "adapter_train_source": source,
        "adapter_train_target": target,
        "task": task,
        "id": item_id,
        "mode": mode,
        "regime": regime or mode,
        "correct": correct,
        "prediction": "A" if correct else "B",
        "valid": True,
        "truncated": False,
    }


def _paired_rows() -> list[dict]:
    rows = []
    # Task macro native = (1.0 + 0.5) / 2 = .75. Mapped = (.5 + .5) / 2 = .5.
    for task, native, mapped in (
        ("arc", [True, True], [True, False]),
        ("mmlu", [True, False], [False, True]),
    ):
        for index, (native_correct, mapped_correct) in enumerate(zip(native, mapped)):
            item_id = f"{task}-{index}"
            rows.append(_row("H0.6", "H1.7", task, item_id, "native", native_correct))
            rows.append(
                _row(
                    "H0.6", "H1.7", task, item_id, "mapped_unaware", mapped_correct,
                    regime="trained_pair",
                )
            )
    return rows


def test_paired_task_stratified_delta_and_ci() -> None:
    summary = plot.summarize_cohort(_paired_rows(), iterations=1000)
    cell = summary["cells"][0]
    assert cell["macro_accuracy"] == pytest.approx(0.5)
    assert cell["macro_delta_to_native"] == pytest.approx(-0.25)
    assert cell["delta_ci95_low"] <= -0.25 <= cell["delta_ci95_high"]
    assert cell["pairing_complete"] is True
    assert cell["paired_examples"] == 4


def test_missing_native_pair_is_explicitly_undefined() -> None:
    rows = _paired_rows()
    rows.pop(0)
    summary = plot.summarize_cohort(rows, iterations=100)
    cell = summary["cells"][0]
    assert cell["pairing_complete"] is False
    assert cell["macro_delta_to_native"] is None
    assert cell["delta_ci95_low"] is None


def test_normalized_recovery_is_paired_unclamped_and_handles_zero_denominator() -> None:
    rows = _paired_rows()
    for task in ("arc", "mmlu"):
        for index in range(2):
            rows.append(_row("H1.7", "H1.7", task, f"{task}-{index}", "no_source", False))
    summary = plot.summarize_cohort(rows, iterations=100)
    cell = summary["cells"][0]
    assert cell["normalized_recovery"] == pytest.approx(2 / 3)
    assert cell["recovery_pairing_complete"] is True

    native = [_row("H1.7", "H1.7", "arc", "x", "native", False)]
    no_source = [_row("H1.7", "H1.7", "arc", "x", "no_source", False)]
    mapped = [_row("H0.6", "H1.7", "arc", "x", "mapped_unaware", True,
                   regime="trained_pair")]
    recovered = plot.normalized_recovery_summary(mapped, native, no_source, iterations=10)
    assert recovered is not None
    assert recovered["normalized_recovery"] is None


def test_matrix_keeps_unmeasured_cells_nan_and_builds_artifacts(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    pytest.importorskip("numpy")
    rows = _paired_rows()
    summary = plot.summarize_cohort(rows, iterations=30)
    assert len(summary["cells"]) == 1
    output = tmp_path / "out"
    manifest = plot.build_cohort(rows, output, iterations=30)
    assert (output / "matrix-trained_pair-accuracy.png").is_file()
    assert (output / "matrix-trained_pair-accuracy.svg").is_file()
    assert (output / "cells.csv").is_file()
    assert (output / "summary.json").is_file()
    assert "matrix-zero_shot_weight_variant-accuracy.png" in manifest["artifacts"]
    assert "matrix-trained_pair-recovered-signal.svg" in manifest["artifacts"]
    # SVG visibly records that absent cells are unmeasured rather than zero.
    assert "Gray = unmeasured" in (output / "matrix-trained_pair-accuracy.svg").read_text()


def test_loader_rejects_duplicate_score_rows(tmp_path: Path) -> None:
    row = _paired_rows()[1]
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(json.dumps(value) for value in (row, row)))
    with pytest.raises(ValueError, match="duplicate score row"):
        plot.load_rows([path])


def test_in_memory_summary_rejects_duplicate_score_rows() -> None:
    row = _paired_rows()[1]
    with pytest.raises(ValueError, match="duplicate score row"):
        plot.summarize_cohort([row, row], iterations=10)


def test_loader_flattens_provenance_and_refuses_baseline_repetition(tmp_path: Path) -> None:
    row = _paired_rows()[0]
    repeated = {**row, "source_node": "H4"}
    path = tmp_path / "rows.json"
    path.write_text(json.dumps([row, repeated]))
    with pytest.raises(ValueError, match="stored once"):
        plot.load_rows([path])


def test_loader_accepts_nullable_baseline_adapter_fields_and_schema_version(tmp_path: Path) -> None:
    row = _paired_rows()[0]
    row["schema_version"] = row.pop("schema")
    for key in ("adapter_train_source", "adapter_train_target"):
        row.pop(key)
    row["provenance"].pop("checkpoint_sha")
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(row))
    loaded = plot.load_rows([path])
    assert loaded[0]["adapter_train_source"] is None
    assert loaded[0]["adapter_train_target"] is None
    assert loaded[0]["checkpoint_sha"] is None


def test_loader_accepts_flat_baseline_provenance(tmp_path: Path) -> None:
    row = _paired_rows()[0]
    provenance = row.pop("provenance")
    row.update(provenance)
    row.pop("adapter_train_source")
    row.pop("adapter_train_target")
    row.pop("checkpoint_sha")
    path = tmp_path / "flat.json"
    path.write_text(json.dumps(row))
    loaded = plot.load_rows([path])
    assert loaded[0]["adapter_train_source"] is None


def test_registry_planned_edges_report_44_without_claiming_full_matrix() -> None:
    from research.dense_ladder.registry import evaluation_edges

    summary = {
        "cells": [
            {"source_node": "H0.6", "target_node": "H1.7", "regime": "trained_pair"}
        ]
    }
    coverage = plot.completion_coverage(summary, evaluation_edges())
    assert coverage["planned"] == 44
    assert coverage["observed"] == 1
    assert len(coverage["missing"]) == 43


def test_cohorts_are_never_pooled() -> None:
    rows = _paired_rows()
    rows.append(
        _row(
            "H0.6", "H1.7", "arc", "other", "mapped_unaware", True,
            regime="trained_pair", sample="sample-b",
        )
    )
    with pytest.raises(ValueError, match="refusing to mix cohorts"):
        plot.summarize_cohort(rows, iterations=10)
