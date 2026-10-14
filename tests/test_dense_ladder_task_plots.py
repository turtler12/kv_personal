from __future__ import annotations

import json
from pathlib import Path

import pytest

from research.dense_ladder import plot, task_plots


def _rows() -> list[dict]:
    common = {
        "sample_manifest_sha": "sample",
        "prompt_protocol": "qwen3-hybrid-canonical-chat-wire-v1",
        "metric_protocol": "teacher-forced-summed-logprob-v2",
        "study_type": "pilot",
        "phase1_steps": 256,
        "phase2_steps": 32,
    }
    rows = []
    for task in task_plots.TASKS:
        for index in range(2):
            identifier = f"{task}-{index}"
            for mode, regime, correct, source in (
                ("native", "native", True, "H1.7"),
                ("mapped_unaware", "trained_pair", index == 0, "H0.6"),
            ):
                provenance = {**common, "source_node": source}
                if mode == "mapped_unaware":
                    provenance.update({
                        "adapter_train_source": "H0.6",
                        "adapter_train_target": "H1.7",
                        "checkpoint_sha": "checkpoint",
                    })
                rows.append({
                    "schema_version": plot.SCHEMA,
                    "id": identifier,
                    "task": task,
                    "target_node": "H1.7",
                    "adapter_name": None if mode == "native" else "adapter",
                    "regime": regime,
                    "mode": mode,
                    "correct": correct,
                    "prediction": "A" if correct else "B",
                    "valid": True,
                    "provenance": provenance,
                })
    return rows


def test_task_summary_has_all_planned_cells_and_exact_paired_delta() -> None:
    records = task_plots.summarize_tasks(
        [plot._merge_provenance(row) for row in _rows()]
    )
    assert len(records) == 44 * 4
    observed = [record for record in records if record["observed"]]
    assert len(observed) == 4
    assert all(record["mapped_accuracy"] == pytest.approx(0.5) for record in observed)
    assert all(record["native_accuracy"] == pytest.approx(1.0) for record in observed)
    assert all(record["delta_to_native"] == pytest.approx(-0.5) for record in observed)
    assert all(record["pairing_complete"] for record in observed)


def test_fake_fixture_renders_png_svg_and_csv(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    pytest.importorskip("numpy")
    raw = tmp_path / "rows.jsonl"
    raw.write_text("".join(json.dumps(row) + "\n" for row in _rows()))
    result = task_plots.build_task_plots([raw], tmp_path / "plots")
    assert result["planned_edges"] == 44
    assert result["observed_edges"] == 1
    assert result["paired_delta_edges"] == 1
    for name in result["artifacts"]:
        assert (tmp_path / "plots" / name).is_file()
