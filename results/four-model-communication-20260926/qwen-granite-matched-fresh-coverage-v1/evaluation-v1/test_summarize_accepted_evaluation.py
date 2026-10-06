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


subject = load(
    "matched_fresh_accepted_summary", HERE / "summarize_accepted_evaluation.py"
)
comparison = load(
    "matched_fresh_summary_fixture", HERE / "test_compare_matched_fresh.py"
)


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def fixture(tmp_path: Path) -> Path:
    root = tmp_path / "evaluation-v1"
    root.mkdir()
    shutil.copyfile(
        HERE / "compare_matched_fresh.py", root / "compare_matched_fresh.py"
    )
    campaign = HERE.parent.parent
    for relative in (
        "olmo-granite-cache-supervision-v1/evaluation-v1/compare_cache_supervision.py",
        "olmo-granite-route-v1/compare_route.py",
    ):
        destination = tmp_path.parent / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(campaign / relative, destination)
    rows, dev_cases, training_cases = comparison.measured()
    data_path = root / "upload-v1/data.json"
    write(
        data_path,
        {
            "schema": "qwen-granite-matched-fresh-coverage-cases/v1",
            "validation_cases": dev_cases,
            "validation_ids": [case["id"] for case in dev_cases],
            "training_cases": training_cases,
            "training_ids": [case["id"] for case in training_cases],
            **subject.FLAGS,
        },
    )
    config_path = root / "protocol-gh200-v1.json"
    write(
        config_path,
        {
            "schema": "qwen-granite-matched-fresh-coverage-evaluation-config/v1",
            "data": subject.read_bound(data_path)[1],
            "comparator": subject.read_bound(root / "compare_matched_fresh.py")[1],
            "flags": subject.FLAGS,
        },
    )
    retrieved = root / "retrieved-evaluation-v1"
    evaluations = {}
    for label in subject.LABELS:
        path = retrieved / f"run-v1/evaluation/{label}-measurements.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows[label])
        )
        before = retrieved / f"run-v1/evaluation/{label}-adapter-before.json"
        after = retrieved / f"run-v1/evaluation/{label}-adapter-after.json"
        write(before, {"adapter": label})
        write(after, {"adapter": label})
        evaluations[label] = {
            "label": label,
            "rows": 64,
            "case_ids": [case["id"] for case in dev_cases],
            "measurements": subject.read_bound(path)[1],
            "adapter_before": subject.read_bound(before)[1],
            "adapter_after": subject.read_bound(after)[1],
            "adapter_frozen": True,
            "evaluation_seconds": 1.0,
            **subject.FLAGS,
        }
    result_path = retrieved / "run-v1/result.json"
    result = {
        "schema": "qwen-granite-matched-fresh-coverage-evaluation-result/v1",
        "config_sha256": subject.read_bound(config_path)[1]["sha256"],
        "native_references": {},
        "native_references_frozen": {},
        "tensor_inventory": {},
        "checkpoint_identities": {},
        "seeded_untrained_before": {},
        "seeded_untrained_after": {},
        "seeded_untrained_frozen": True,
        "candidate_order": list(subject.LABELS),
        "native_references_frozen_before_candidates": True,
        "evaluations": evaluations,
        "resources": {},
        "model_before": {},
        "model_after": {},
        "cleanup": {},
        "strict_zero": True,
        "evaluation_rows": 128,
        "training_performed": False,
        "dev_evaluation_performed": True,
        **subject.FLAGS,
    }
    write(result_path, result)
    for name in subject.expected_files() - {
        "run-v1/result.json",
        *{f"run-v1/evaluation/{label}-measurements.jsonl" for label in subject.LABELS},
    }:
        path = retrieved / name
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("log\n" if path.suffix == ".log" else "{}\n")
    files = {
        name: subject.read_bound(retrieved / name)[1]
        for name in subject.expected_files()
    }
    physical_path = root / "evaluation-physical-closure-v1.json"
    native_bindings = [
        {"path": f"/native/{index}.pt", "bytes": index + 1, "sha256": f"{index:064x}"}
        for index in range(64)
    ]
    write(
        physical_path,
        {
            "schema": "qwen-granite-matched-fresh-coverage-evaluation-physical-closure/v1",
            "verdict": "PASS_MATCHED_FRESH_COVERAGE_EVALUATION_PHYSICAL_CLOSURE",
            "unix": 1.0,
            "config": subject.read_bound(config_path)[1],
            "result": subject.read_bound(result_path)[1],
            "work": files["run-v1/WORK-COMPLETE.json"],
            "exit": files["exit.json"],
            "installed": {"evaluate_phase.py": "a" * 64},
            "prehash_metadata_validated": True,
            "source_files_statted": 64,
            "source_stat_identities": [{} for _ in range(64)],
            "historical_source_files_rehashed": 0,
            "checkpoint_files_statted": 3,
            "checkpoint_stat_identities": [{} for _ in range(3)],
            "historical_checkpoint_files_rehashed": 0,
            "new_native_reference_files_rehashed": 64,
            "new_native_reference_bytes_rehashed": sum(
                item["bytes"] for item in native_bindings
            ),
            "native_reference_bindings": native_bindings,
            "native_reference_stat_identities": [{} for _ in range(64)],
            "task_pids_absent": [100, 101],
            "contains_tensors": False,
            "strict_zero_cleanup": True,
            "original_lock_released": True,
            "external_owner_baseline_preserved": True,
            "files": files,
            **subject.FLAGS,
        },
    )
    write(
        root / "evaluation-independent-acceptance-v1.json",
        {
            "schema": "qwen-granite-matched-fresh-coverage-evaluation-independent-acceptance/v1",
            "verdict": "ACCEPT_VALID_MATCHED_FRESH_COVERAGE_EVALUATION_PHASE",
            "approved": True,
            "config_sha256": subject.read_bound(config_path)[1]["sha256"],
            "result": subject.read_bound(result_path)[1],
            "physical_closure": subject.read_bound(physical_path)[1],
            **subject.FLAGS,
        },
    )
    return root


def rebind_acceptance(root: Path) -> None:
    path = root / "evaluation-independent-acceptance-v1.json"
    value = json.loads(path.read_bytes())
    value["physical_closure"] = subject.read_bound(
        root / "evaluation-physical-closure-v1.json"
    )[1]
    write(path, value)


def test_only_accepted_execution_is_summarized_and_remains_unqualified(
    tmp_path: Path,
) -> None:
    root = fixture(tmp_path)
    result = subject.summarize(root)
    assert result["schema"] == "qwen-granite-matched-fresh-coverage-comparison/v1"
    assert result["inputs"]["comparator"]["sha256"] == subject.COMPARATOR_SHA256
    assert set(result["inputs"]["measurements"]) == set(subject.LABELS)
    assert result["evaluation_rows"] == 128
    assert all(result[key] is False for key in subject.FLAGS)
    assert not any(path.suffix == ".pt" for path in root.rglob("*"))
    with pytest.raises(FileExistsError):
        subject.summarize(root)


@pytest.mark.parametrize(
    "mutation,match",
    [
        ("acceptance", "not independently accepted"),
        ("physical", "physical closure changed"),
        ("result", "accepted evaluation result changed"),
        ("row", "retrieved metadata changed"),
        ("data", "frozen evaluation cohort changed"),
        ("comparator", "comparator changed"),
    ],
)
def test_coherently_rebound_or_unaccepted_evidence_is_rejected(
    tmp_path: Path, mutation: str, match: str
) -> None:
    root = fixture(tmp_path)
    if mutation == "acceptance":
        path = root / "evaluation-independent-acceptance-v1.json"
        value = json.loads(path.read_bytes())
        value["approved"] = False
        write(path, value)
    elif mutation == "physical":
        path = root / "evaluation-physical-closure-v1.json"
        value = json.loads(path.read_bytes())
        value["historical_checkpoint_files_rehashed"] = 1
        write(path, value)
        rebind_acceptance(root)
    elif mutation == "result":
        path = root / "retrieved-evaluation-v1/run-v1/result.json"
        value = json.loads(path.read_bytes())
        value["evaluation_rows"] = 127
        write(path, value)
        physical_path = root / "evaluation-physical-closure-v1.json"
        physical = json.loads(physical_path.read_bytes())
        physical["result"] = subject.read_bound(path)[1]
        physical["files"]["run-v1/result.json"] = subject.read_bound(path)[1]
        write(physical_path, physical)
        acceptance = json.loads(
            (root / "evaluation-independent-acceptance-v1.json").read_bytes()
        )
        acceptance["result"] = subject.read_bound(path)[1]
        write(root / "evaluation-independent-acceptance-v1.json", acceptance)
        rebind_acceptance(root)
    elif mutation == "row":
        path = (
            root
            / f"retrieved-evaluation-v1/run-v1/evaluation/{subject.LABELS[0]}-measurements.jsonl"
        )
        path.write_text(path.read_text() + "{}\n")
    elif mutation == "data":
        path = root / "upload-v1/data.json"
        value = json.loads(path.read_bytes())
        value["training_cases"] = value["training_cases"][:-1]
        write(path, value)
    else:
        (root / "compare_matched_fresh.py").write_text("# changed\n")
    with pytest.raises(ValueError, match=match):
        subject.summarize(root)
    assert not (root / "comparison-v1.json").exists()


def test_all_inventory_and_scoring_reads_share_one_snapshot(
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


def test_single_read_rejects_replacement_and_symlink(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "evidence.json"
    replacement = tmp_path / "replacement.json"
    path.write_text('{"a":1}\n')
    replacement.write_text('{"b":2}\n')
    original = os.fstat
    replaced = False

    def racing_fstat(descriptor: int) -> os.stat_result:
        nonlocal replaced
        value = original(descriptor)
        if not replaced:
            replaced = True
            os.replace(replacement, path)
        return value

    monkeypatch.setattr(subject.os, "fstat", racing_fstat)
    with pytest.raises(ValueError, match="changed while reading"):
        subject.read_bound(path)
    target = tmp_path / "target.json"
    target.write_text("{}\n")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="missing regular evidence"):
        subject.read_bound(link)
