from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent


def load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


original = load("train_fit_collector_failed", "collect_train_fit.py")
recovery = load("train_fit_collector_recovery", "collect_train_fit_recovery_v1.py")


def test_recovery_changes_only_native_full_purpose_in_remote_validator() -> None:
    expected = original.REMOTE_CHECK.replace(
        "frozen_native_full", "frozen_train_native_full"
    )
    assert recovery.REMOTE_CHECK == expected
    assert recovery.REMOTE_CHECK.count("frozen_train_native_full") == 1
    assert "frozen_native_full" not in recovery.REMOTE_CHECK


def test_actual_serialized_producer_proof_has_accepted_purpose() -> None:
    diagnostic = HERE / "collector-purpose-diagnostic-v1.json"
    assert recovery.sha256(diagnostic) == (
        "20ae8980c4c2d3c3a62c67301219e54be600eea8d24a6113e7dde0810e956b27"
    )
    value = json.loads(diagnostic.read_bytes())
    raw = json.dumps(value["first_record"], sort_keys=True)
    record = json.loads(raw)
    assert value["manifest_schema"] == (
        "qwen-granite-1536-train-fit-native-reference-manifest/v1"
    )
    assert value["records"] == 64
    assert record["execution_proof"]["execution_kind"] == "native_full"
    assert len(record["trace"]) == 1
    recovery.validate_native_full_purpose(record["trace"][0])
    changed = dict(record["trace"][0], purpose="frozen_native_full")
    with pytest.raises(ValueError, match="purpose changed"):
        recovery.validate_native_full_purpose(changed)


def test_recovery_binds_exact_failed_prehash_evidence_and_producer() -> None:
    error = HERE / "train-fit-collector-error-v1.json"
    producer = HERE / "train_fit_phase.py"
    assert recovery.sha256(error) == (
        "0c8a0332b350ca46be132f8beb38e54bbeed93a6cf7104ca98cb4119ca794aec"
    )
    assert recovery.sha256(producer) == (
        "697d2071e9cc79ca44632197951e65b8275d0a1ca31d82e2900dcc47e24d1d9c"
    )
    failed = json.loads(error.read_bytes())
    assert failed["collector_sha256"] == (
        "9e2ae978948547a8f5fb9847a4beb0ea03fff995be792be2804024d66b7f75ab"
    )
    assert failed["stderr_tail"].endswith(
        "RuntimeError: native full-reference proof changed\n"
    )
    assert failed["stdout_tail"] == ""
    assert all(failed[key] is False for key in recovery.FLAGS)


def test_all_other_purpose_contracts_are_preserved() -> None:
    assert "trace[0].get('purpose')!=name" in recovery.REMOTE_CHECK
    assert "prefix_trace[0].get('purpose')!='native_prefix'" in recovery.REMOTE_CHECK
    producer = (HERE / "train_fit_phase.py").read_text()
    assert producer.count('purpose="frozen_train_native_full"') == 2


def test_recovery_paths_are_additive_and_once_only() -> None:
    source = (HERE / "collect_train_fit_recovery_v1.py").read_text()
    assert 'ROOT / "train-fit-collector-error-v1.json"' in source
    assert 'ROOT / "train-fit-collector-recovery-v1-error.json"' in source
    assert 'ROOT / "retrieved-train-fit-v1"' in source
    assert 'ROOT / "train-fit-physical-closure-v1.json"' in source
    assert 'receipt["recovery_of_prehashed_failure"]' in source
    assert 'receipt["original_collector_sha256"]' in source

