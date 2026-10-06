from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = load("accepted_train_fit_summary", HERE / "summarize_accepted_train_fit.py")
comparison_tests = load("train_fit_comparison_fixture", HERE / "test_compare_train_fit.py")


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def fixture(tmp_path: Path) -> Path:
    root = tmp_path / "qwen-granite-1536-train-fit-v1"
    root.mkdir()
    shutil.copyfile(HERE / "compare_train_fit.py", root / "compare_train_fit.py")
    reference = (
        tmp_path
        / "qwen-granite-coverage-extension-v1/evaluation-v1/compare_extension.py"
    )
    reference.parent.mkdir(parents=True)
    shutil.copyfile(
        HERE.parent
        / "qwen-granite-coverage-extension-v1/evaluation-v1/compare_extension.py",
        reference,
    )
    route_reference = tmp_path / "olmo-granite-route-v1/compare_route.py"
    route_reference.parent.mkdir(parents=True)
    shutil.copyfile(
        HERE.parent / "olmo-granite-route-v1/compare_route.py", route_reference
    )
    rows = comparison_tests.measured()
    selection = root / "data-v1/selection-v1.json"
    write(
        selection,
        {
            "schema": "selection",
            "selected_ids": [row["case_id"] for row in rows[subject.LABELS[0]]],
            "records": [row["selection"] for row in rows[subject.LABELS[0]]],
        },
    )
    config_path = root / "protocol-gh200-v1.json"
    write(config_path, {"selection": subject.read_bound(selection)[1]})
    retrieved = root / "retrieved-train-fit-v1"
    evaluations: dict[str, Any] = {}
    files: dict[str, Any] = {}
    for label in subject.LABELS:
        path = retrieved / f"run-v1/evaluation/{label}-measurements.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows[label]))
        evaluations[label] = {
            "label": label,
            "rows": 64,
            "measurements": subject.read_bound(path)[1],
        }
        files[str(path.relative_to(retrieved))] = subject.read_bound(path)[1]
    result_path = retrieved / "run-v1/result.json"
    result = {
        "schema": "qwen-granite-1536-train-fit-result/v1",
        "classification": "TRAIN_FIT_DIAGNOSTIC_COMPLETE_UNQUALIFIED",
        "training_only": True,
        "evaluation_rows": 128,
        "training_performed": False,
        "dev_evaluation_performed": False,
        "strict_zero": True,
        "selection": subject.read_bound(selection)[1],
        "evaluations": evaluations,
        **subject.FLAGS,
    }
    write(result_path, result)
    files[str(result_path.relative_to(retrieved))] = subject.read_bound(result_path)[1]
    physical_path = root / "train-fit-physical-closure-v1.json"
    physical = {
        "schema": "qwen-granite-1536-train-fit-physical-closure/v1",
        "verdict": "PASS_TRAIN_FIT_PHYSICAL_CLOSURE",
        "config": subject.read_bound(config_path)[1],
        "result": subject.read_bound(result_path)[1],
        "prehash_metadata_validated": True,
        "source_files_statted": 64,
        "source_stat_identities": [{} for _ in range(64)],
        "historical_source_files_rehashed": 0,
        "checkpoint_files_statted": 3,
        "checkpoint_stat_identities": [{} for _ in range(3)],
        "historical_checkpoint_files_rehashed": 0,
        "new_native_reference_files_rehashed": 64,
        "native_reference_bindings": [{} for _ in range(64)],
        "native_reference_stat_identities": [{} for _ in range(64)],
        "contains_tensors": False,
        "strict_zero_cleanup": True,
        "files": files,
        **subject.FLAGS,
    }
    write(physical_path, physical)
    acceptance = {
        "schema": "qwen-granite-1536-train-fit-independent-acceptance/v1",
        "verdict": "ACCEPT_VALID_TRAIN_FIT_DIAGNOSTIC",
        "approved": True,
        "config": subject.read_bound(config_path)[1],
        "result": subject.read_bound(result_path)[1],
        "physical_closure": subject.read_bound(physical_path)[1],
        **subject.FLAGS,
    }
    write(root / "train-fit-independent-acceptance-v1.json", acceptance)
    return root


def test_accepted_summary_binds_all_inputs_and_stays_unqualified(tmp_path: Path) -> None:
    root = fixture(tmp_path)
    result = subject.summarize(root)
    assert result["classification"] == "TRAIN_FIT_DIAGNOSTIC_COMPLETE_UNQUALIFIED"
    assert result["training_only"] is True
    assert result["inputs"]["comparator"]["sha256"] == subject.COMPARATOR_SHA256
    assert result["inputs"]["postprocessor"]["sha256"] == subject.read_bound(
        HERE / "summarize_accepted_train_fit.py"
    )[1]["sha256"]
    assert set(result["inputs"]["measurements"]) == set(subject.LABELS)
    assert all(result[key] is False for key in subject.FLAGS)
    with pytest.raises(FileExistsError):
        subject.summarize(root)


@pytest.mark.parametrize(
    "mutation,match",
    [
        ("acceptance", "not independently accepted"),
        ("physical", "physical closure changed"),
        ("result", "retrieved metadata changed"),
        ("metadata", "retrieved metadata changed"),
        ("comparator", "comparator changed"),
    ],
)
def test_tampering_blocks_summary(tmp_path: Path, mutation: str, match: str) -> None:
    root = fixture(tmp_path)
    if mutation == "acceptance":
        path = root / "train-fit-independent-acceptance-v1.json"
        value = json.loads(path.read_text())
        value["verdict"] = "wrong"
        write(path, value)
    elif mutation == "physical":
        path = root / "train-fit-physical-closure-v1.json"
        value = json.loads(path.read_text())
        value["historical_source_files_rehashed"] = 1
        write(path, value)
        acceptance = root / "train-fit-independent-acceptance-v1.json"
        accepted = json.loads(acceptance.read_text())
        accepted["physical_closure"] = subject.read_bound(path)[1]
        write(acceptance, accepted)
    elif mutation == "result":
        path = root / "retrieved-train-fit-v1/run-v1/result.json"
        value = json.loads(path.read_text())
        value["dev_evaluation_performed"] = True
        write(path, value)
        physical = root / "train-fit-physical-closure-v1.json"
        closed = json.loads(physical.read_text())
        closed["result"] = subject.read_bound(path)[1]
        write(physical, closed)
        acceptance = root / "train-fit-independent-acceptance-v1.json"
        accepted = json.loads(acceptance.read_text())
        accepted["result"] = subject.read_bound(path)[1]
        accepted["physical_closure"] = subject.read_bound(physical)[1]
        write(acceptance, accepted)
    elif mutation == "metadata":
        path = root / "retrieved-train-fit-v1/run-v1/evaluation/current_endpoint_00576-measurements.jsonl"
        path.write_text(path.read_text() + "{}\n")
    else:
        (root / "compare_train_fit.py").write_text("# changed\n")
    with pytest.raises(ValueError, match=match):
        subject.summarize(root)


def test_single_read_rejects_same_size_atomic_replacement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "evidence.json"
    replacement = tmp_path / "replacement.json"
    path.write_text('{"a":1}\n')
    replacement.write_text('{"b":2}\n')
    original_read = os.read
    replaced = False

    def racing_read(descriptor: int, count: int) -> bytes:
        nonlocal replaced
        value = original_read(descriptor, count)
        if value and not replaced:
            replaced = True
            os.replace(replacement, path)
        return value

    monkeypatch.setattr(subject.os, "read", racing_read)
    with pytest.raises(ValueError, match="changed while reading"):
        subject.read_bound(path)


def test_single_read_rejects_symlink(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    target.write_text("{}\n")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="missing regular evidence"):
        subject.read_bound(link)
