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


subject = load("accepted_repeat_pass_summary", HERE / "summarize_accepted_evaluation.py")
comparison_tests = load("repeat_pass_summary_fixture", HERE / "test_compare_repeat_pass.py")


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def fixture(tmp_path: Path) -> Path:
    root = tmp_path / "evaluation-v1"
    root.mkdir()
    shutil.copyfile(HERE / "compare_repeat_pass.py", root / "compare_repeat_pass.py")
    campaign = HERE.parent.parent
    for relative in (
        "olmo-granite-cache-supervision-v1/evaluation-v1/compare_cache_supervision.py",
        "olmo-granite-route-v1/compare_route.py",
    ):
        destination = tmp_path.parent / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(campaign / relative, destination)
    rows, cases = comparison_tests.measured()
    dev_path = root / "upload-v1/fresh_dev_cases.json"
    train_path = root / "upload-v1/train_fit_selection.json"
    write(dev_path, {
        "schema": "qwen-granite-repeat-pass-fresh-dev-preparation/v1",
        "cases": cases["dev"],
        "case_ids": [case["id"] for case in cases["dev"]],
    })
    write(train_path, {
        "schema": "qwen-granite-1536-train-fit-selection/v1",
        "cases": cases["train"],
        "selected_ids": [case["id"] for case in cases["train"]],
    })
    config_path = root / "protocol-gh200-v1.json"
    write(config_path, {
        "schema": "qwen-granite-repeat-pass-evaluation-config/v1",
        "fresh_dev_cases": subject.read_bound(dev_path)[1],
        "train_fit_selection": subject.read_bound(train_path)[1],
        "comparator": subject.read_bound(root / "compare_repeat_pass.py")[1],
        "flags": subject.FLAGS,
    })
    retrieved = root / "retrieved-evaluation-v1"
    result_scopes: dict[str, dict[str, Any]] = {scope: {} for scope in subject.SCOPES}
    files: dict[str, Any] = {}
    for scope in subject.SCOPES:
        for label in subject.LABELS:
            path = retrieved / f"run-v1/evaluation/{scope}-{label}-measurements.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows[scope][label]))
            binding = subject.read_bound(path)[1]
            relative = str(path.relative_to(retrieved))
            files[relative] = binding
            result_scopes[scope][label] = {
                "scope": scope,
                "label": label,
                "rows": 64,
                "case_ids": [case["id"] for case in cases[scope]],
                "measurements": binding,
                "adapter_frozen": True,
                **subject.FLAGS,
            }
    result_path = retrieved / "run-v1/result.json"
    write(result_path, {
        "schema": "qwen-granite-repeat-pass-evaluation-result/v1",
        "config_sha256": subject.read_bound(config_path)[1]["sha256"],
        "evaluation_rows": 256,
        "training_performed": False,
        "dev_evaluation_performed": True,
        "train_evaluation_performed": True,
        "strict_zero": True,
        "rows_by_scope": result_scopes,
        "frozen_cases": cases,
        **subject.FLAGS,
    })
    files["run-v1/result.json"] = subject.read_bound(result_path)[1]
    physical_path = root / "evaluation-physical-closure-v1.json"
    write(physical_path, {
        "schema": "qwen-granite-repeat-pass-evaluation-physical-closure/v1",
        "verdict": "PASS_REPEAT_PASS_EVALUATION_PHYSICAL_CLOSURE",
        "config": subject.read_bound(config_path)[1],
        "result": subject.read_bound(result_path)[1],
        "prehash_metadata_validated": True,
        "source_files_statted": 128,
        "source_stat_identities": [{} for _ in range(128)],
        "historical_source_files_rehashed": 0,
        "historical_native_files_statted": 64,
        "historical_native_stat_identities": [{} for _ in range(64)],
        "historical_native_files_rehashed": 0,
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
    })
    write(root / "evaluation-independent-acceptance-v1.json", {
        "schema": "qwen-granite-repeat-pass-evaluation-independent-acceptance/v1",
        "verdict": "ACCEPT_VALID_REPEAT_PASS_EVALUATION_PHASE",
        "approved": True,
        "config_sha256": subject.read_bound(config_path)[1]["sha256"],
        "result": subject.read_bound(result_path)[1],
        "physical_closure": subject.read_bound(physical_path)[1],
        **subject.FLAGS,
    })
    return root


def rebind_acceptance(root: Path) -> None:
    path = root / "evaluation-independent-acceptance-v1.json"
    value = json.loads(path.read_text())
    value["physical_closure"] = subject.read_bound(root / "evaluation-physical-closure-v1.json")[1]
    write(path, value)


def test_accepted_dual_scope_summary_is_metadata_only_and_unqualified(tmp_path: Path) -> None:
    root = fixture(tmp_path)
    result = subject.summarize(root)
    assert result["classification"] == "REPEAT_PASS_RELATIVE_EVIDENCE_SUPPORTED"
    assert result["scopes"]["train"]["classification"] == "TRAIN_FIT_DIAGNOSTIC_COMPLETE_UNQUALIFIED"
    assert set(result["inputs"]["measurements"]) == {"dev", "train"}
    assert result["inputs"]["comparator"]["sha256"] == subject.COMPARATOR_SHA256
    assert all(result[key] is False for key in subject.FLAGS)
    assert not any(path.suffix == ".pt" for path in root.rglob("*"))
    with pytest.raises(FileExistsError):
        subject.summarize(root)


@pytest.mark.parametrize(
    "mutation,match",
    [
        ("missing_acceptance", "missing regular evidence"),
        ("acceptance", "not independently accepted"),
        ("physical", "physical closure changed"),
        ("result", "accepted evaluation result changed"),
        ("row", "retrieved metadata changed"),
        ("train_shape", "frozen DEV/TRAIN cohorts changed"),
        ("comparator", "comparator changed"),
        ("missing_metadata", "omits required evidence"),
    ],
)
def test_tampering_or_missing_acceptance_blocks_summary(tmp_path: Path, mutation: str, match: str) -> None:
    root = fixture(tmp_path)
    if mutation == "missing_acceptance":
        (root / "evaluation-independent-acceptance-v1.json").unlink()
    elif mutation == "acceptance":
        path = root / "evaluation-independent-acceptance-v1.json"
        value = json.loads(path.read_text())
        value["approved"] = False
        write(path, value)
    elif mutation in {"physical", "missing_metadata"}:
        path = root / "evaluation-physical-closure-v1.json"
        value = json.loads(path.read_text())
        if mutation == "physical":
            value["historical_native_files_rehashed"] = 1
        else:
            del value["files"]["run-v1/result.json"]
        write(path, value)
        rebind_acceptance(root)
    elif mutation == "result":
        path = root / "retrieved-evaluation-v1/run-v1/result.json"
        value = json.loads(path.read_text())
        value["evaluation_rows"] = 255
        write(path, value)
        physical_path = root / "evaluation-physical-closure-v1.json"
        physical = json.loads(physical_path.read_text())
        physical["result"] = subject.read_bound(path)[1]
        physical["files"]["run-v1/result.json"] = subject.read_bound(path)[1]
        write(physical_path, physical)
        acceptance = json.loads((root / "evaluation-independent-acceptance-v1.json").read_text())
        acceptance["result"] = subject.read_bound(path)[1]
        write(root / "evaluation-independent-acceptance-v1.json", acceptance)
        rebind_acceptance(root)
    elif mutation == "row":
        path = root / f"retrieved-evaluation-v1/run-v1/evaluation/dev-{subject.LABELS[0]}-measurements.jsonl"
        path.write_text(path.read_text() + "{}\n")
    elif mutation == "train_shape":
        path = root / "upload-v1/train_fit_selection.json"
        value = json.loads(path.read_text())
        value["cases"] = value["cases"][:-1]
        write(path, value)
    else:
        (root / "compare_repeat_pass.py").write_text("# changed\n")
    with pytest.raises(ValueError, match=match):
        subject.summarize(root)
    assert not (root / "comparison-v1.json").exists()


def test_inventory_and_scoring_share_one_snapshot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    root = fixture(tmp_path)
    original = subject.read_bound
    counts: dict[Path, int] = {}

    def counted(path: Path) -> Any:
        counts[path] = counts.get(path, 0) + 1
        return original(path)

    monkeypatch.setattr(subject, "read_bound", counted)
    subject.summarize(root)
    assert counts and set(counts.values()) == {1}


def test_single_read_rejects_atomic_replacement(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "evidence.json"
    replacement = tmp_path / "replacement.json"
    path.write_text('{"a":1}\n')
    replacement.write_text('{"b":2}\n')
    original = os.read
    replaced = False

    def racing_read(descriptor: int, count: int) -> bytes:
        nonlocal replaced
        value = original(descriptor, count)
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
