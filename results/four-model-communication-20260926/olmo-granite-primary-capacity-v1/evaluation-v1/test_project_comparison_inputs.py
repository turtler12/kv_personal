from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


projector = load("project_comparison_inputs", HERE / "project_comparison_inputs.py")
comparator = load("compare_capacity_for_projection", HERE / "compare_capacity.py")


def actual() -> tuple[
    dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, Any]
]:
    run = HERE / "retrieved-evaluation-v1/run-v1"
    result = json.loads((run / "result.json").read_text())
    rows: dict[str, list[dict[str, Any]]] = {}
    for candidate in projector.CANDIDATES:
        path = run / "evaluation" / f"{candidate}-measurements.jsonl"
        rows[candidate] = [json.loads(line) for line in path.read_text().splitlines()]
    cases = json.loads((HERE / "upload-v1/data.json").read_text())["validation_cases"]
    native = json.loads((run / "native/references.json").read_text())
    return rows, result, cases, native


def test_actual_128_rows_project_and_pass_frozen_validator_without_mutation() -> None:
    rows, result, cases, native = actual()
    before = copy.deepcopy(rows)
    projected = projector.project_comparison_inputs(rows, result, cases, native)
    comparator._reference().validate(projected, cases)
    assert rows == before
    for candidate in projector.CANDIDATES:
        for original, converted in zip(
            rows[candidate], projected[candidate], strict=True
        ):
            assert set(converted) - set(original) == projector.ADDED_KEYS
            assert {key: converted[key] for key in original} == original


def test_rejects_wrong_candidate_contract() -> None:
    rows, result, cases, native = actual()
    result["evaluations"][projector.CANDIDATES[0]]["label"] = "wrong"
    with pytest.raises(projector.ProjectionError, match="evaluation order"):
        projector.project_comparison_inputs(rows, result, cases, native)


def test_rejects_wrong_quartile_join() -> None:
    rows, result, cases, native = actual()
    cases[0]["granite_prefix_quantile_stratum"] = "q9"
    with pytest.raises(projector.ProjectionError, match="DEV metadata"):
        projector.project_comparison_inputs(rows, result, cases, native)


def test_rejects_native_binding_contradiction() -> None:
    rows, result, cases, native = actual()
    native["records"][0]["file"]["sha256"] = "f" * 64
    with pytest.raises(projector.ProjectionError, match="binding contradiction"):
        projector.project_comparison_inputs(rows, result, cases, native)


def test_rejects_duplicate_or_reordered_cases() -> None:
    rows, result, cases, native = actual()
    duplicate = copy.deepcopy(cases)
    duplicate[1]["id"] = duplicate[0]["id"]
    with pytest.raises(projector.ProjectionError, match="DEV metadata"):
        projector.project_comparison_inputs(rows, result, duplicate, native)
    reordered = copy.deepcopy(cases)
    reordered[0], reordered[1] = reordered[1], reordered[0]
    with pytest.raises(projector.ProjectionError, match="reference order"):
        projector.project_comparison_inputs(rows, result, reordered, native)
