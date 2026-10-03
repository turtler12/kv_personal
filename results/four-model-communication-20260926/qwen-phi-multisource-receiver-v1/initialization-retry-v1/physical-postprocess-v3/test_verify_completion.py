from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
RETRIEVED = PARENT / "retrieved-v1/gh200/run-v1"


def load_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "multisource_receiver_physical_postprocess_v2", ROOT / "verify_completion.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


verify = load_module()


def actual_control(label: str) -> dict[str, Any]:
    path = RETRIEVED / "recipient/evaluation" / label / "default-weight-control.json"
    value = json.loads(path.read_text())
    assert isinstance(value, dict)
    return value


def test_actual_controls_follow_two_distinct_frozen_schemas() -> None:
    baseline = actual_control("primary_monotone")
    treatment = actual_control("multisource")
    assert set(baseline) == verify.BASE_CONTROL_KEYS
    assert not set(verify.FLAGS).intersection(baseline)
    verify._validate_default_control("primary_monotone", baseline)
    verify._validate_default_control("multisource", treatment)


def test_actual_complete_manifest_schema_and_all_staged_bindings() -> None:
    manifest = json.loads((PARENT / "upload-manifest-v1.json").read_text())
    remote_code = Path(manifest["remote_directory"])
    files = verify._validate_manifest(manifest, remote_code)
    assert manifest["schema"] == "multisource-receiver-upload/v1"
    assert len(files) == 46
    assert set(files) == {
        path.name for path in (PARENT / "upload-v1").iterdir() if path.is_file()
    }
    for name, binding in files.items():
        local = PARENT / "upload-v1" / name
        assert binding == {
            "path": str(remote_code / name),
            "bytes": local.stat().st_size,
            "sha256": verify.sha(local),
        }


def test_manifest_rejects_foreign_schema_even_with_rebound_files() -> None:
    manifest = json.loads((PARENT / "upload-manifest-v1.json").read_text())
    remote_code = Path(manifest["remote_directory"])
    changed = {**manifest, "schema": "selected-layer-upload/v1"}
    with pytest.raises(ValueError, match="installed manifest"):
        verify._validate_manifest(changed, remote_code)


def test_baseline_control_rejects_schema_and_value_mutations() -> None:
    baseline = actual_control("primary_monotone")
    verify._validate_default_control("primary_monotone", baseline)
    for key, value in (
        ("quality_certified", False),
        ("endpoint_parameters_copied", True),
        ("adapter_class", "MultisourcePositionAwareAdapter"),
        ("seed", 2026100207),
    ):
        changed = {**baseline, key: value}
        with pytest.raises(ValueError, match="baseline control"):
            verify._validate_default_control("primary_monotone", changed)


def test_multisource_control_still_requires_all_false_flags() -> None:
    treatment = actual_control("multisource")
    verify._validate_default_control("multisource", treatment)
    changed = {**treatment, "quality_certified": True}
    with pytest.raises(ValueError, match="publication flags"):
        verify._validate_default_control("multisource", changed)


def test_actual_terminal_metadata_closes_locally() -> None:
    parent = PARENT / "retrieved-v1/gh200"
    result = verify._terminal(parent)
    assert result["pid"] == 454141
    assert result["monitor_pid"] == 454140


def test_all_retrieved_local_evidence_schemas_match_verifier_contract() -> None:
    before = json.loads(
        (RETRIEVED / "recipient/source-files-before.json").read_text()
    )
    after = json.loads((RETRIEVED / "recipient/source-files-after.json").read_text())
    frozen = json.loads((RETRIEVED / "recipient/ENDPOINTS-FROZEN.json").read_text())
    recipient = json.loads((RETRIEVED / "recipient/result.json").read_text())
    assert before == after == recipient["source_files_after"]
    verify.exact_flags(before, "actual source inventory")
    assert len(before["case_ids"]) == len(before["files"]) == 2112
    assert [row["case_id"] for row in before["files"]] == before["case_ids"]
    verify.exact_flags(frozen, "actual endpoint freeze")
    assert frozen["endpoints"] == frozen["candidates"] == recipient["training_endpoints"]
    assert frozen["dev_evaluation_observed"] is False
    for cleanup in (
        RETRIEVED / "source/cleanup.json",
        RETRIEVED / "recipient/training/multisource/cleanup.json",
        RETRIEVED / "recipient/cleanup.json",
    ):
        verify.strict_zero(cleanup)
    for label in verify.LABELS:
        rows = verify.jsonl(
            RETRIEVED / "recipient/evaluation" / label / "measurements.jsonl"
        )
        assert len(rows) == 64
        assert all(row["candidate"] == label for row in rows)
        assert all(set(row["arms"]) == verify.ARMS for row in rows)
        assert all(row["optimizer_updates"] == 0 for row in rows)
        for row in rows:
            verify.exact_flags(row, f"actual {label} row")


def test_schema_sensitive_evidence_precedes_dev_rehash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    order: list[str] = []
    protocol = {**verify.FLAGS}
    terminal = {"recipient": {}}
    monkeypatch.setattr(
        verify, "_installed", lambda _root: order.append("installed") or {}
    )
    monkeypatch.setattr(verify, "load", lambda _path: protocol)
    monkeypatch.setattr(
        verify, "_terminal", lambda _parent: order.append("terminal") or terminal
    )
    monkeypatch.setattr(
        verify,
        "_require_owned_pids_absent",
        lambda *_args: order.append("pids"),
    )
    monkeypatch.setattr(
        verify,
        "_endpoints_controls_and_model",
        lambda *_args: order.append("endpoints") or {},
    )
    monkeypatch.setattr(
        verify, "_sources", lambda *_args: order.append("sources") or {}
    )
    evidence = verify._bound_evidence(
        tmp_path, tmp_path / "attempt-v1/gh200", tmp_path / "proc"
    )
    assert order == ["installed", "terminal", "pids", "endpoints", "sources"]
    assert evidence["protocol"] is protocol
    stages = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert stages == [
        {"physical_verifier_phase": "installed_bundle", "status": "started"},
        {"physical_verifier_phase": "installed_bundle", "status": "complete"},
        {"physical_verifier_phase": "terminal_lifecycle", "status": "started"},
        {"physical_verifier_phase": "terminal_lifecycle", "status": "complete"},
        {"physical_verifier_phase": "owned_pids_absent", "status": "started"},
        {"physical_verifier_phase": "owned_pids_absent", "status": "complete"},
        {
            "physical_verifier_phase": "endpoints_controls_and_model",
            "status": "started",
        },
        {
            "physical_verifier_phase": "endpoints_controls_and_model",
            "status": "complete",
        },
        {
            "physical_verifier_phase": "source_inventory_and_dev_rehash",
            "status": "started",
        },
        {
            "physical_verifier_phase": "source_inventory_and_dev_rehash",
            "status": "complete",
        },
    ]


def test_main_surfaces_remote_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Reply:
        returncode = 7
        stdout = "out"
        stderr = "exact remote mismatch"

    monkeypatch.setattr(verify.subprocess, "run", lambda *_a, **_k: Reply())
    monkeypatch.setattr(
        sys,
        "argv",
        ["verify_completion.py", "--output", str(tmp_path / "receipt.json")],
    )
    with pytest.raises(RuntimeError, match="exact remote mismatch"):
        verify.main()


def test_command_is_exact_gh_host_and_cpu_only() -> None:
    command = verify.command()
    assert f"ubuntu@{verify.HOST}" in command
    assert verify.HOST == "192.222.58.253"
    source = (ROOT / "verify_completion.py").read_text()
    assert "import torch" not in source
    assert "import transformers" not in source
