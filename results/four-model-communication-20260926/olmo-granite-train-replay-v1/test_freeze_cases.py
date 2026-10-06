from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
ROUTE = HERE.parent / "olmo-granite-route-v1"


def _load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "olmo_granite_train_replay_freeze", HERE / "freeze_cases.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = _load()


def _data() -> dict[str, Any]:
    return json.loads((ROUTE / "data-v1/cases-v1.json").read_text())


def _dependencies() -> dict[str, Path]:
    return {
        "training_config": ROUTE / "training-admission-retry-v1/protocol-h100-v1.json",
        "training_acceptance": ROUTE
        / "training-admission-retry-v1/training-independent-acceptance-v1.json",
        "source_physical": ROUTE / "capture-physical-closure-v1.json",
        "evaluation_comparison": ROUTE
        / "evaluation-manifest-device-retry-v1/comparison-v1.json",
        "evaluation_acceptance": ROUTE
        / "evaluation-manifest-device-retry-v1/evaluation-independent-acceptance-v1.json",
    }


def test_actual_selection_is_exact_balanced_and_step_bound() -> None:
    data = _data()
    selected = subject.select_cases(data)
    order = {row["case_id"]: row["step"] for row in data["training_order"]}

    assert selected["cases"] == 64
    assert len(set(selected["selected_ids"])) == 64
    assert selected["positions_within_each_quartile"] == list(subject.POSITIONS)
    assert selected["runtime_seed"] == 2026100222
    assert selected["records_sha256"] == subject.canonical(selected["records"])
    assert selected["dev_or_validation_cases_accessed"] is False
    assert selected["loss_or_metric_outcomes_used_for_selection"] is False
    assert all(row["original_step"] == order[row["case_id"]] for row in selected["records"])
    assert all(
        row["quartile_offset"] == (row["order_quartile"] - 1) * 256
        for row in selected["records"]
    )
    assert {
        (bucket, quartile): sum(
            row["prefix_bucket"] == bucket and row["order_quartile"] == quartile
            for row in selected["records"]
        )
        for bucket in subject.BUCKETS
        for quartile in range(1, 5)
    } == {(bucket, quartile): 8 for bucket in subject.BUCKETS for quartile in range(1, 5)}
    by_id = {row["case_id"]: row for row in selected["records"]}
    assert set(row["wrong_source_case_id"] for row in selected["records"]) == set(by_id)
    assert all(
        row["case_id"] != row["wrong_source_case_id"]
        and row["article_sha256"]
        != by_id[row["wrong_source_case_id"]]["article_sha256"]
        and row["prefix_bucket"]
        == by_id[row["wrong_source_case_id"]]["prefix_bucket"]
        for row in selected["records"]
    )


def test_selection_does_not_read_dev_or_outcomes() -> None:
    data = _data()
    expected = subject.select_cases(data)
    mutated = copy.deepcopy(data)
    mutated["validation_cases"] = [{"poison": "outcome"}]
    mutated["validation_ids"] = ["poison"]
    mutated["winner_selected"] = True
    assert subject.select_cases(mutated) == expected


def test_actual_updates_are_crosslinked_only_after_selection() -> None:
    selected = subject.select_cases(_data())
    receipt = subject.validate_updates_after_selection(
        ROUTE
        / "training-admission-retry-v1/retrieved-training-v1/run-v1/training/updates.jsonl",
        selected,
    )
    assert receipt == {
        "rows": 2048,
        "selected_rows_crosslinked": 64,
        "selection_performed_before_updates_loaded": True,
        "outcome_fields_copied": False,
    }


def test_update_outcomes_cannot_change_selection(tmp_path: Path) -> None:
    selected = subject.select_cases(_data())
    source = ROUTE / "training-admission-retry-v1/retrieved-training-v1/run-v1/training/updates.jsonl"
    changed = tmp_path / "updates.jsonl"
    with source.open() as input_stream, changed.open("w") as output_stream:
        for line in input_stream:
            row = json.loads(line)
            row["kl_native_to_mapped"] = -999.0
            row["loss"] = 999.0
            output_stream.write(json.dumps(row, sort_keys=True) + "\n")
    receipt = subject.validate_updates_after_selection(changed, selected)
    assert receipt["selected_rows_crosslinked"] == 64
    assert selected == subject.select_cases(_data())


def test_update_case_mismatch_is_rejected(tmp_path: Path) -> None:
    selected = subject.select_cases(_data())
    source = ROUTE / "training-admission-retry-v1/retrieved-training-v1/run-v1/training/updates.jsonl"
    rows = source.read_text().splitlines()
    step = selected["records"][0]["original_step"]
    row = json.loads(rows[step - 1])
    row["case_id"] = "wrong"
    rows[step - 1] = json.dumps(row)
    changed = tmp_path / "updates.jsonl"
    changed.write_text("\n".join(rows) + "\n")
    with pytest.raises(subject.FreezeError, match="selected case and update"):
        subject.validate_updates_after_selection(changed, selected)


def test_freeze_writes_only_selection_and_dependency_metadata(tmp_path: Path) -> None:
    output = tmp_path / "freeze"
    selection, dependencies = subject.freeze(
        data_path=ROUTE / "data-v1/cases-v1.json",
        updates_path=ROUTE
        / "training-admission-retry-v1/retrieved-training-v1/run-v1/training/updates.jsonl",
        dependencies=_dependencies(),
        output=output,
    )
    assert sorted(path.name for path in output.iterdir()) == [
        "dependency-bindings-v1.json",
        "selection-v1.json",
    ]
    assert dependencies["selection_sha256"] == subject.canonical(selection)
    assert set(dependencies["bindings"]) == {
        "data",
        "updates",
        "training_config",
        "training_acceptance",
        "source_physical",
        "evaluation_comparison",
        "evaluation_acceptance",
    }
    assert all(flag is False for flag in (selection[key] for key in subject.FLAGS))
