from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "endpoint_recovery_validate", ROOT / "validate_evidence.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def actual() -> dict[str, Any]:
    return load().validate(ROOT.parent)


def test_actual_failure_evidence_replays_complete_training(
    actual: dict[str, Any],
) -> None:
    assert actual["failure_files_verified"] == 26
    assert actual["updates_verified_per_arm"] == 2048
    assert actual["source_records_verified"] == 2048
    assert len(actual["source_stat_identities"]) == 2048
    assert actual["optimizer_steps_verified"] == {
        "contemporaneous_primary_pure_kl": [1, 2048],
        "two_source_scalar_gate_pure_kl": [1, 2048],
    }
    assert actual["strict_zero_cleanups_verified"] == 2
    assert actual["failure"] == {
        "error_type": "PairedTrainingError",
        "error_message": "endpoint adapter structure changed",
    }


def test_actual_recovery_proof_is_alpha_only_and_explicitly_incomplete(
    actual: dict[str, Any],
) -> None:
    proof = actual["floating_manifest_recovery_proof"]
    assert isinstance(proof, dict)
    assert proof["base_floating_tensors"] == 13
    assert proof["endpoint_floating_tensors"] == 14
    assert proof["changed_base_tensors"] == 9
    assert proof["added_floating_tensors"] == [
        {"name": "alpha", "shape": [40], "dtype": "torch.float32", "count": 40}
    ]
    assert (
        proof["post_treatment_model_manifest"]
        == "unavailable_due_to_finalization_failure"
    )
    assert proof["buffer_structure_proof"] == "requires_remote_metadata_inspection"
    assert actual["last_alpha"]["norm"] > 0
    assert actual["resource_rows_verified"] == 4098
    assert actual["lifecycle"] == {
        "monitor_pid": 529411,
        "child_pid": 529412,
        "returncode": 1,
        "child_reaped": True,
        "timed_out": False,
        "signals_received": [],
        "signals_sent": [],
    }


def test_floating_manifest_rejects_wrong_alpha_contract() -> None:
    module = load()
    phase = ROOT.parent
    treatment = json.loads(
        (
            phase
            / "failure-metadata-v1/run-v1/training/two_source_scalar_gate_pure_kl/adapter-endpoint-two_source_scalar_gate_pure_kl-02048.json"
        ).read_text()
    )
    initialized = json.loads(
        (
            phase.parent.parent
            / "olmo-granite-selected-layer-comparison-v1/initialization-trace-retry-v1/retrieved-initialization-v1/run-v1/initialization/adapter-initialized-primary-monotone.json"
        ).read_text()
    )
    broken = copy.deepcopy(treatment)
    next(
        row for row in broken["adapter_manifest"]["tensors"] if row["name"] == "alpha"
    )["shape"] = [39]
    with pytest.raises(ValueError, match="alpha floating structure"):
        module._floating_manifest_proof(broken, initialized)


def test_failure_inventory_binding_tamper_rejected(tmp_path: Path) -> None:
    module = load()
    phase = ROOT.parent
    evidence = json.loads((phase / "failure-evidence-v1.json").read_text())
    copied = tmp_path / "failure-metadata-v1"
    target = copied / "run-v1/FAILED.json"
    target.parent.mkdir(parents=True)
    target.write_bytes(
        (phase / "failure-metadata-v1/run-v1/FAILED.json").read_bytes() + b" "
    )
    with pytest.raises(ValueError, match="failure file binding changed"):
        module._verify_file_inventory(
            copied, {"run-v1/FAILED.json": evidence["files"]["run-v1/FAILED.json"]}
        )
