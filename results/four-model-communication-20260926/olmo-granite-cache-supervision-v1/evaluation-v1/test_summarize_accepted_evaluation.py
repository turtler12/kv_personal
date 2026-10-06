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


subject = load("accepted_cache_supervision_summary", HERE / "summarize_accepted_evaluation.py")
comparison_tests = load("cache_supervision_comparison_fixture", HERE / "test_compare_cache_supervision.py")


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def fixture(tmp_path: Path) -> Path:
    root = tmp_path / "evaluation-v1"
    root.mkdir()
    shutil.copyfile(HERE / "compare_cache_supervision.py", root / "compare_cache_supervision.py")
    rows, cases = comparison_tests.measurements()
    cohort = root / "upload-v1/fresh-dev-cases-v1.json"
    write(cohort, {
        "schema": "olmo-granite-cache-supervision-fresh-dev-preparation/v1",
        "cases": cases, "case_ids": [case["id"] for case in cases],
    })
    config = root / "protocol-h100-v1.json"
    write(config, {
        "schema": "olmo-granite-cache-supervision-evaluation-config/v1",
        "fresh_dev_cases": subject.read_bound(cohort)[1],
        "comparator": subject.read_bound(root / "compare_cache_supervision.py")[1],
        "flags": subject.FLAGS,
    })
    retrieved = root / "retrieved-evaluation-v1"
    evaluations: dict[str, Any] = {}
    files: dict[str, Any] = {}
    for label in subject.LABELS:
        for row in rows[label]:
            row["candidate_mapping"] = row["seeded_control_mapping"] = "primary_monotone"
        path = retrieved / f"run-v1/evaluation/{label}-measurements.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows[label]))
        evaluations[label] = {
            "label": label, "rows": 64,
            "measurements": subject.read_bound(path)[1],
        }
        files[str(path.relative_to(retrieved))] = subject.read_bound(path)[1]
    result = retrieved / "run-v1/result.json"
    write(result, {
        "schema": "olmo-granite-cache-supervision-evaluation-result/v1",
        "config_sha256": subject.read_bound(config)[1]["sha256"],
        "evaluation_rows": 128, "training_performed": False,
        "dev_evaluation_performed": True, "strict_zero": True,
        "evaluations": evaluations, **subject.FLAGS,
    })
    files["run-v1/result.json"] = subject.read_bound(result)[1]
    physical = root / "evaluation-physical-closure-v1.json"
    write(physical, {
        "schema": "olmo-granite-cache-supervision-evaluation-physical-closure/v1",
        "verdict": "PASS_CACHE_SUPERVISION_EVALUATION_PHYSICAL_CLOSURE",
        "config": subject.read_bound(config)[1], "result": subject.read_bound(result)[1],
        "prehash_metadata_validated": True,
        "source_files_statted": 64, "source_stat_identities": [{} for _ in range(64)],
        "historical_source_files_rehashed": 0,
        "checkpoint_files_statted": 3, "checkpoint_stat_identities": [{} for _ in range(3)],
        "historical_checkpoint_files_rehashed": 0,
        "new_native_reference_files_rehashed": 64,
        "native_reference_bindings": [{} for _ in range(64)],
        "native_reference_stat_identities": [{} for _ in range(64)],
        "protected_pid_preserved": 68068, "contains_tensors": False,
        "strict_zero_cleanup": True, "files": files, **subject.FLAGS,
    })
    write(root / "evaluation-independent-acceptance-v1.json", {
        "schema": "olmo-granite-cache-supervision-evaluation-independent-acceptance/v1",
        "verdict": "ACCEPT_VALID_CACHE_SUPERVISION_EVALUATION", "approved": True,
        "config_sha256": subject.read_bound(config)[1]["sha256"],
        "result": subject.read_bound(result)[1],
        "physical_closure": subject.read_bound(physical)[1], **subject.FLAGS,
    })
    return root


def rebind_acceptance(root: Path) -> None:
    path = root / "evaluation-independent-acceptance-v1.json"
    value = json.loads(path.read_text())
    value["physical_closure"] = subject.read_bound(root / "evaluation-physical-closure-v1.json")[1]
    write(path, value)


def test_accepted_summary_binds_inputs_and_stays_unqualified(tmp_path: Path) -> None:
    root = fixture(tmp_path)
    result = subject.summarize(root)
    assert result["classification"] == "CACHE_SUPERVISION_RELATIVE_EVIDENCE_ONLY"
    assert result["all_relative_gates_passed"] is True
    assert result["absolute_evidence_conjunction_passed"] is False
    assert result["inputs"]["comparator"]["sha256"] == subject.COMPARATOR_SHA256
    assert result["inputs"]["postprocessor"]["sha256"] == subject.read_bound(
        HERE / "summarize_accepted_evaluation.py"
    )[1]["sha256"]
    assert set(result["inputs"]["measurements"]) == set(subject.LABELS)
    assert all(result[key] is False for key in subject.FLAGS)
    with pytest.raises(FileExistsError):
        subject.summarize(root)


@pytest.mark.parametrize("mutation,match", [
    ("acceptance", "not independently accepted"),
    ("physical", "physical closure changed"),
    ("metadata", "retrieved metadata changed"),
    ("comparator", "comparator changed"),
    ("cohort", "frozen fresh DEV changed"),
    ("omitted_metadata", "omits required evidence"),
])
def test_tampering_blocks_summary(tmp_path: Path, mutation: str, match: str) -> None:
    root = fixture(tmp_path)
    if mutation == "acceptance":
        path = root / "evaluation-independent-acceptance-v1.json"
        value = json.loads(path.read_text())
        value["verdict"] = "wrong"
        write(path, value)
    elif mutation in {"physical", "omitted_metadata"}:
        path = root / "evaluation-physical-closure-v1.json"
        value = json.loads(path.read_text())
        if mutation == "physical":
            value["historical_source_files_rehashed"] = 1
        else:
            del value["files"]["run-v1/result.json"]
        write(path, value)
        rebind_acceptance(root)
    elif mutation == "metadata":
        path = root / f"retrieved-evaluation-v1/run-v1/evaluation/{subject.LABELS[0]}-measurements.jsonl"
        path.write_text(path.read_text() + "{}\n")
    elif mutation == "cohort":
        path = root / "upload-v1/fresh-dev-cases-v1.json"
        value = json.loads(path.read_text())
        value["cases"][0]["id"] = "changed"
        write(path, value)
    else:
        (root / "compare_cache_supervision.py").write_text("# changed\n")
    with pytest.raises(ValueError, match=match):
        subject.summarize(root)
    assert not (root / "comparison-v1.json").exists()


@pytest.mark.parametrize("name", ["../outside.json", "/outside.json", "run-v1/tensor.pt"])
def test_unsafe_inventory_paths_are_rejected(tmp_path: Path, name: str) -> None:
    root = fixture(tmp_path)
    path = root / "evaluation-physical-closure-v1.json"
    value = json.loads(path.read_text())
    value["files"][name] = {"bytes": 1, "sha256": "a" * 64}
    write(path, value)
    rebind_acceptance(root)
    with pytest.raises(ValueError, match="unsafe or nonmetadata path"):
        subject.summarize(root)


def test_inventory_and_scoring_consume_one_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = fixture(tmp_path)
    original = subject.read_bound
    counts: dict[Path, int] = {}

    def counted(path: Path) -> Any:
        counts[path] = counts.get(path, 0) + 1
        return original(path)

    monkeypatch.setattr(subject, "read_bound", counted)
    subject.summarize(root)
    assert counts and set(counts.values()) == {1}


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

