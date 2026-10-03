from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent


def load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "h_selected_layer_failed_run_verifier_tests", ROOT / "verify_failed_run.py"
    )
    assert spec is not None and spec.loader is not None
    value = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = value
    spec.loader.exec_module(value)
    return value


subject = load()


def evidence() -> tuple[dict[str, Any], ...]:
    flags = dict(subject.FLAGS)
    run = {"protocol_sha256": subject.PROTOCOL_SHA, "pid": 123, **flags}
    failed = {"error": "parent must be an instance of adapter_class", **flags}
    exit_record = {
        "returncode": 1,
        "timed_out": False,
        "error": None,
        "pid": 123,
        **flags,
    }
    endpoints = {label: {"arm": label} for label in subject.LABELS}
    freeze = {
        "dev_evaluation_observed": False,
        "endpoints": endpoints,
        "candidates": endpoints,
        **flags,
    }
    return run, failed, exit_record, freeze


def test_command_is_pinned_to_h100_and_never_gh() -> None:
    command = subject.command({"metadata": {}})
    assert "ubuntu@192.222.52.111" in command
    assert all("192.222.58.253" not in value for value in command)
    assert all("192.222.52.59" not in value for value in command)
    assert subject.ROOT.name in command[-1]


def test_original_success_marker_is_rejected() -> None:
    run, failed, exit_record, freeze = evidence()
    with pytest.raises(ValueError, match="exact pre-DEV failure"):
        subject._validate_failed_scope(
            run,
            failed,
            exit_record,
            freeze,
            success_marker_present=True,
            evaluation_evidence_present=False,
        )


def test_missing_endpoint_freeze_is_rejected() -> None:
    run, failed, exit_record, _freeze = evidence()
    with pytest.raises(ValueError, match="missing endpoint-freeze"):
        subject._validate_failed_scope(
            run,
            failed,
            exit_record,
            None,
            success_marker_present=False,
            evaluation_evidence_present=False,
        )


def test_exact_failed_scope_is_accepted() -> None:
    run, failed, exit_record, freeze = evidence()
    subject._validate_failed_scope(
        run,
        failed,
        exit_record,
        freeze,
        success_marker_present=False,
        evaluation_evidence_present=False,
    )


def test_physical_rehash_and_atomic_exclusive_publication(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact"
    artifact.write_bytes(b"bound")
    binding = {
        "path": str(artifact),
        "bytes": 5,
        "sha256": hashlib.sha256(b"bound").hexdigest(),
    }
    observed = subject.physical(binding, rehash=True)
    assert observed["rehashed"] is True
    receipt = tmp_path / "receipt.json"
    subject.publish(receipt, {"closed": True})
    assert json.loads(receipt.read_text()) == {"closed": True}
    with pytest.raises(FileExistsError):
        subject.publish(receipt, {"closed": False})
