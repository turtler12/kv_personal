from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any
import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "coverage_run_test", HERE / "run_comparison.py"
)
assert spec and spec.loader
R = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = R
spec.loader.exec_module(R)


def write(path: Path, value: Any) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
    }


def test_reference_requires_exact_fixed_thirty(tmp_path):
    cases = [{"case_id": f"dev-{i}", "native_valid": i < 30} for i in range(32)]
    reference = write(
        tmp_path / "reference.json",
        {"cases": cases, "quality_certified": False, "promotion_allowed": False},
    )
    contract = write(
        tmp_path / "contract.json",
        {"frozen_native_valid_case_ids": [f"dev-{i}" for i in range(30)]},
    )
    R._validate_reference({"decision_contract": contract, "reference_score": reference})
    value = json.loads(Path(contract["path"]).read_text())
    value["frozen_native_valid_case_ids"][-1] = "changed"
    contract = write(Path(contract["path"]), value)
    with pytest.raises(R.RunnerError, match="fixed 30-case"):
        R._validate_reference(
            {"decision_contract": contract, "reference_score": reference}
        )


def test_protocol_is_endpoint_only_and_timeout_frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "HERE", tmp_path)
    path = tmp_path / "evaluation-protocol-broad-v1.json"
    write(
        path,
        {
            "schema": "paired-source-coverage-evaluation-protocol/v1",
            "arm": "broad",
            "timeout_seconds": 8100,
            "output": "/remote/evaluate-broad-v1",
            "quality_certified": False,
            "promotion_allowed": False,
            "training_allowed": False,
        },
    )
    assert R._protocol("broad")["path"] == str(path.resolve())
    value = json.loads(path.read_text())
    value["timeout_seconds"] = 8099
    write(path, value)
    with pytest.raises(R.RunnerError, match="protocol broad changed"):
        R._protocol("broad")


def test_build_inputs_uses_two_evaluations_and_endpoint_train_roots(
    tmp_path, monkeypatch
):
    frozen = {}
    for name in R.FROZEN_FILES:
        frozen[name] = write(tmp_path / f"{name}.json", {})
    monkeypatch.setattr(R, "_validate_reference", lambda value: None)
    prepared = write(tmp_path / "prepared.json", {})
    monkeypatch.setattr(
        R, "PREPARED", (Path(prepared["path"]), prepared["sha256"], prepared["bytes"])
    )
    monkeypatch.setattr(
        R,
        "_frozen",
        lambda record: prepared
        if record in (R.PREPARED, R.CAPTURE_MANIFEST)
        else frozen[
            next(name for name, item in R.FROZEN_FILES.items() if item == record)
        ],
    )
    protocols = {}
    training_protocols = {}
    retrieved = tmp_path / "retrieved"
    for arm in R.ARMS:
        train = retrieved / f"train-{arm}-v1"
        result = write(train / "result.json", {"arm": arm})
        done = write(train / "DONE.json", {"arm": arm})
        exited = write(retrieved / f"train-{arm}-v1.exit.json", {"arm": arm})
        released = write(retrieved / f"train-{arm}-v1-release.json", {"arm": arm})
        training_protocols[arm] = write(
            tmp_path / f"training-protocol-{arm}-v1.json",
            {
                "schema": "paired-source-coverage-training-protocol/v1",
                "arm": arm,
                "updates": 116,
            },
        )
        write(train / "training.jsonl", {})
        write(train / "train-margins.jsonl", {})
        protocols[arm] = write(
            tmp_path / f"protocol-{arm}.json",
            {
                "inputs": {
                    "endpoint_result": result,
                    "endpoint_done": done,
                    "endpoint_exit": exited,
                    "endpoint_release": released,
                    "training_protocol": training_protocols[arm],
                }
            },
        )
        root = retrieved / f"evaluate-{arm}-v1"
        for name in (
            "evaluation-plan.json",
            "result.json",
            "DONE.json",
            "raw-rows.jsonl",
            "score.json",
        ):
            write(root / name, {})
        write(retrieved / f"evaluate-{arm}-v1.exit.json", {})
        write(retrieved / f"evaluate-{arm}-v1-release.json", {})
    monkeypatch.setattr(R, "_protocol", lambda arm: protocols[arm])
    monkeypatch.setattr(R, "_training_protocol", lambda arm: training_protocols[arm])
    got_frozen, evaluations, fit = R.build_inputs(retrieved)
    assert set(got_frozen) == set(R.FROZEN_FILES)
    assert set(evaluations) == {"broad", "repetition"}
    assert set(fit) == {"broad", "repetition"}
    assert Path(fit["broad"]["stage_result"]["path"]).name == "result.json"
    assert set(fit["broad"]) == {
        "stage_result",
        "stage_done",
        "stage_exit",
        "stage_release",
        "training_protocol",
        "capture_manifest",
        "training_rows",
        "margin_rows",
        "prepared",
    }


def test_build_inputs_rejects_training_lifecycle_drift(tmp_path, monkeypatch):
    frozen = {}
    for name in R.FROZEN_FILES:
        frozen[name] = write(tmp_path / f"{name}.json", {})
    monkeypatch.setattr(R, "_validate_reference", lambda value: None)
    prepared = write(tmp_path / "prepared.json", {})
    monkeypatch.setattr(
        R, "PREPARED", (Path(prepared["path"]), prepared["sha256"], prepared["bytes"])
    )
    monkeypatch.setattr(
        R,
        "_frozen",
        lambda record: prepared
        if record in (R.PREPARED, R.CAPTURE_MANIFEST)
        else frozen[
            next(name for name, item in R.FROZEN_FILES.items() if item == record)
        ],
    )
    retrieved = tmp_path / "retrieved"
    protocols = {}
    training_protocols = {}
    for arm in R.ARMS:
        train = retrieved / f"train-{arm}-v1"
        result = write(train / "result.json", {"arm": arm})
        done = write(train / "DONE.json", {"arm": arm})
        exited = write(retrieved / f"train-{arm}-v1.exit.json", {"arm": arm})
        released = write(retrieved / f"train-{arm}-v1-release.json", {"arm": arm})
        training_protocols[arm] = write(
            tmp_path / f"training-{arm}.json",
            {
                "schema": "paired-source-coverage-training-protocol/v1",
                "arm": arm,
                "updates": 116,
            },
        )
        protocols[arm] = write(
            tmp_path / f"evaluation-{arm}.json",
            {
                "inputs": {
                    "endpoint_result": result,
                    "endpoint_done": done,
                    "endpoint_exit": exited,
                    "endpoint_release": released,
                    "training_protocol": training_protocols[arm],
                }
            },
        )
        write(train / "training.jsonl", {})
        write(train / "train-margins.jsonl", {})
        evaluate = retrieved / f"evaluate-{arm}-v1"
        for name in (
            "evaluation-plan.json",
            "result.json",
            "DONE.json",
            "raw-rows.jsonl",
            "score.json",
        ):
            write(evaluate / name, {})
        write(retrieved / f"evaluate-{arm}-v1.exit.json", {})
        write(retrieved / f"evaluate-{arm}-v1-release.json", {})
    monkeypatch.setattr(R, "_protocol", lambda arm: protocols[arm])
    monkeypatch.setattr(R, "_training_protocol", lambda arm: training_protocols[arm])
    Path(retrieved / "train-broad-v1-release.json").write_text('{"drift":true}\n')
    with pytest.raises(R.RunnerError, match="lifecycle differs"):
        R.build_inputs(retrieved)


def test_missing_evaluation_evidence_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "FROZEN_FILES", {})
    monkeypatch.setattr(R, "_validate_reference", lambda value: None)
    prepared = write(tmp_path / "prepared.json", {})
    monkeypatch.setattr(
        R, "PREPARED", (Path(prepared["path"]), prepared["sha256"], prepared["bytes"])
    )
    monkeypatch.setattr(
        R,
        "_protocol",
        lambda arm: write(
            tmp_path / f"{arm}.json",
            {"inputs": {"endpoint_result": {"path": str(tmp_path / "missing")}}},
        ),
    )
    with pytest.raises(R.RunnerError, match="missing comparison input"):
        R.build_inputs(tmp_path / "retrieved")


def test_run_publishes_exclusively_and_keeps_noncertification(tmp_path, monkeypatch):
    frozen = {"scorer": {"path": "/s"}, "runtime_validate": {"path": "/v"}}
    monkeypatch.setattr(
        R,
        "build_inputs",
        lambda root: (
            frozen,
            {"broad": {}, "repetition": {}},
            {"broad": {}, "repetition": {}},
        ),
    )
    scorer = object()
    validator = object()

    class Comparator:
        @staticmethod
        def compare_arms(*args, **kwargs):
            return {
                "advance_larger_development": False,
                "quality_certified": False,
                "promotion_allowed": False,
            }

    monkeypatch.setattr(
        R,
        "_load",
        lambda name, record: Comparator
        if "compare" in name
        else (scorer if "scorer" in name else validator),
    )
    comparator = HERE / "compare_arms.py"
    monkeypatch.setattr(
        R,
        "_binding",
        lambda path, expected=None: {
            "path": str(path),
            "sha256": hashlib.sha256(comparator.read_bytes()).hexdigest(),
            "bytes": comparator.stat().st_size,
        },
    )
    output = tmp_path / "comparison.json"
    result = R.run_comparison(tmp_path, output)
    assert json.loads(output.read_text())["advance_larger_development"] is False
    assert result["quality_certified"] is False and result["promotion_allowed"] is False
    with pytest.raises(FileExistsError):
        R.run_comparison(tmp_path, output)


def test_comparator_binding_drift_is_rejected(tmp_path):
    file = tmp_path / "compare.py"
    file.write_text("before")
    record = R._binding(file)
    file.write_text("after")
    with pytest.raises(R.RunnerError, match="frozen comparison input changed"):
        R._binding(file, (record["sha256"], record["bytes"]))
