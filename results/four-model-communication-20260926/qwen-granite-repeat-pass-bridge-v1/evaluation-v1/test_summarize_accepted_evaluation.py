from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[4]


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = load("accepted_bridge_summary", HERE / "summarize_accepted_evaluation.py")


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def fixture(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    fake_repo = tmp_path / "repo"
    study_relative = Path(
        "results/four-model-communication-20260926/qwen-granite-repeat-pass-bridge-v1"
    )
    study = fake_repo / study_relative
    root = study / "evaluation-v1"
    root.mkdir(parents=True)
    monkeypatch.setattr(subject, "REPO", fake_repo)
    for name in (
        "PLAN.md",
        "prospective-inputs-v1.json",
        "prospective-plan-review-v1.json",
    ):
        shutil.copyfile(HERE.parent / name, study / name)
    shutil.copyfile(HERE / "compare_bridge.py", root / "compare_bridge.py")

    prospective = json.loads((study / "prospective-inputs-v1.json").read_text())
    accepted = prospective["accepted_evidence_bindings"]
    for expected in accepted.values():
        relative = Path(expected["path"])
        destination = fake_repo / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / relative, destination)

    campaign = fake_repo / "results/four-model-communication-20260926"
    for relative in (
        "qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/compare_repeat_pass.py",
        "olmo-granite-cache-supervision-v1/evaluation-v1/compare_cache_supervision.py",
        "olmo-granite-route-v1/compare_route.py",
    ):
        destination = campaign / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(
            REPO / "results/four-model-communication-20260926" / relative, destination
        )

    plan_binding = subject.read_bound(study / "PLAN.md")[1]
    inputs_binding = subject.read_bound(study / "prospective-inputs-v1.json")[1]
    review_binding = subject.read_bound(study / "prospective-plan-review-v1.json")[1]
    fresh = json.loads((fake_repo / accepted["fresh_dev_cases"]["path"]).read_text())
    cases = fresh["cases"]
    config_path = root / "protocol-gh200-v1.json"
    write(
        config_path,
        {
            "schema": "qwen-granite-repeat-pass-bridge-evaluation-config/v1",
            "plan": plan_binding,
            "plan_approval": review_binding,
            "prospective_inputs": inputs_binding,
            "fresh_dev_cases": subject.read_bound(
                fake_repo / accepted["fresh_dev_cases"]["path"]
            )[1],
            "flags": subject.FLAGS,
        },
    )
    config_binding = subject.read_bound(config_path)[1]
    retrieved = root / "retrieved-evaluation-v1"
    evaluation = retrieved / "run-v1/evaluation"
    evaluation.mkdir(parents=True)
    old_rows = fake_repo / accepted["accepted_01536_dev_rows"]["path"]
    new_path = evaluation / "dev-current_endpoint_00576-measurements.jsonl"
    shutil.copyfile(old_rows, new_path)
    new_binding = subject.read_bound(new_path)[1]

    for name in subject.RUN_FILES - {
        "run-v1/result.json",
        "run-v1/evaluation/dev-current_endpoint_00576-measurements.jsonl",
    }:
        write(retrieved / name, {"fixture": name, **subject.FLAGS})
    result_path = retrieved / "run-v1/result.json"
    write(
        result_path,
        {
            "schema": "qwen-granite-repeat-pass-bridge-evaluation-result/v1",
            "config_sha256": config_binding["sha256"],
            "cases": 64,
            "evaluation_rows": 64,
            "evaluation": {
                "current_endpoint_00576": {
                    "scope": "dev",
                    "label": "current_endpoint_00576",
                    "rows": 64,
                    "measurements": new_binding,
                    "adapter_frozen": True,
                    "case_ids": [case["id"] for case in cases],
                    **subject.FLAGS,
                }
            },
            "frozen_cases": {"dev": cases},
            "strict_zero": True,
            "training_performed": False,
            "data_selection_performed": False,
            "source_capture_performed": False,
            "native_reference_creation_performed": False,
            "dev_evaluation_performed": True,
            **subject.FLAGS,
        },
    )
    files = {
        name: subject.read_bound(retrieved / name)[1] for name in subject.RUN_FILES
    }
    physical_path = root / "evaluation-physical-closure-v1.json"
    write(
        physical_path,
        {
            "schema": "qwen-granite-repeat-pass-bridge-evaluation-physical-closure/v1",
            "verdict": "PASS_REPEAT_PASS_BRIDGE_EVALUATION_PHYSICAL_CLOSURE",
            "config": config_binding,
            "result": subject.read_bound(result_path)[1],
            "prehash_metadata_validated": True,
            "source_files_statted": 64,
            "source_stat_identities": [{} for _ in range(64)],
            "source_files_metadata_only": 64,
            "historical_source_files_rehashed": 0,
            "historical_native_files_statted": 64,
            "historical_native_stat_identities": [{} for _ in range(64)],
            "historical_native_files_rehashed": 0,
            "checkpoint_files_statted": 2,
            "checkpoint_stat_identities": [{}, {}],
            "historical_checkpoint_files_rehashed": 0,
            "new_tensor_files": 0,
            "contains_tensors": False,
            "strict_zero_cleanup": True,
            "files": files,
            **subject.FLAGS,
        },
    )
    write(
        root / "evaluation-independent-acceptance-v1.json",
        {
            "schema": "qwen-granite-repeat-pass-bridge-evaluation-independent-acceptance/v1",
            "verdict": "ACCEPT_VALID_REPEAT_PASS_BRIDGE_EVALUATION_PHASE",
            "approved": True,
            "config_sha256": config_binding["sha256"],
            "result": subject.read_bound(result_path)[1],
            "physical_closure": subject.read_bound(physical_path)[1],
            **subject.FLAGS,
        },
    )
    return root


def rebind_acceptance(root: Path) -> None:
    path = root / "evaluation-independent-acceptance-v1.json"
    value = json.loads(path.read_text())
    value["physical_closure"] = subject.read_bound(
        root / "evaluation-physical-closure-v1.json"
    )[1]
    write(path, value)


def test_accepted_bridge_summary_replays_real_comparator_and_is_metadata_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = fixture(monkeypatch, tmp_path)
    result = subject.summarize(root)
    assert result["schema"] == "qwen-granite-repeat-pass-bridge-comparison/v1"
    assert result["accepted_repeat_replayed_exactly"] is True
    assert result["trajectory"] == list(subject.LABELS)
    assert len(result["inputs"]["prospective_accepted_evidence"]) == 37
    assert set(result["inputs"]["measurements"]) == set(subject.LABELS)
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
        ("row", "retrieved bridge metadata changed"),
        ("missing_inventory", "metadata inventory changed"),
        ("prospective_binding", "prospective evidence changed"),
        ("old_summary", "prospective evidence changed"),
        ("inventory_symlink", "inventory contains symlink"),
        ("comparator", "comparator changed"),
    ],
)
def test_tamper_or_missing_acceptance_blocks_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mutation: str,
    match: str,
) -> None:
    root = fixture(monkeypatch, tmp_path)
    if mutation == "missing_acceptance":
        (root / "evaluation-independent-acceptance-v1.json").unlink()
    elif mutation == "acceptance":
        path = root / "evaluation-independent-acceptance-v1.json"
        value = json.loads(path.read_text())
        value["approved"] = False
        write(path, value)
    elif mutation in {"physical", "missing_inventory"}:
        path = root / "evaluation-physical-closure-v1.json"
        value = json.loads(path.read_text())
        if mutation == "physical":
            value["checkpoint_files_statted"] = 1
        else:
            del value["files"]["run-v1/result.json"]
        write(path, value)
        rebind_acceptance(root)
    elif mutation == "row":
        path = (
            root
            / "retrieved-evaluation-v1/run-v1/evaluation/dev-current_endpoint_00576-measurements.jsonl"
        )
        path.write_text(path.read_text() + "{}\n")
    elif mutation == "prospective_binding":
        prospective = json.loads(
            (root.parent / "prospective-inputs-v1.json").read_text()
        )
        relative = Path(
            prospective["accepted_evidence_bindings"]["accepted_01536_dev_rows"]["path"]
        )
        (subject.REPO / relative).write_text("{}\n")
    elif mutation == "old_summary":
        prospective = json.loads(
            (root.parent / "prospective-inputs-v1.json").read_text()
        )
        relative = Path(
            prospective["accepted_evidence_bindings"]["repeat_comparison"]["path"]
        )
        value = json.loads((subject.REPO / relative).read_text())
        value["classification"] = "MUTATED"
        write(subject.REPO / relative, value)
    elif mutation == "inventory_symlink":
        path = root / "retrieved-evaluation-v1/run-v1/model-before.json"
        target = root / "retrieved-evaluation-v1/run-v1/model-before-target.json"
        path.rename(target)
        path.symlink_to(target)
    else:
        (root / "compare_bridge.py").write_text("# changed\n")
    with pytest.raises(ValueError, match=match):
        subject.summarize(root)
    assert not (root / "comparison-v1.json").exists()


def test_inventory_and_scoring_share_one_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = fixture(monkeypatch, tmp_path)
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
    target = tmp_path / "target.json"
    target.write_text("{}\n")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="missing regular evidence"):
        subject.read_bound(link)
