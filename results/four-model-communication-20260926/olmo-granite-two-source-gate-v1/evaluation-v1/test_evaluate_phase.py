from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


phase = load(HERE / "evaluate_phase.py", "two_source_evaluate_phase")
compare = load(HERE / "compare_two_source_gate.py", "two_source_compare")
exact_gate = load(
    STUDY / "paired-training-v1/exact_zero_gate.py", "two_source_exact_zero_gate"
)


def bind(path: Path) -> dict[str, Any]:
    return phase.binding(path)


def stat(path: Path) -> dict[str, Any]:
    return phase.stat_identity(path)


def manifest(device: str = "cuda") -> dict[str, Any]:
    row = {
        "name": "weight",
        "shape": [1],
        "count": 1,
        "dtype": "torch.float32",
        "device": device,
        "native_sha256": "a" * 64,
        "finite": True,
    }
    core = {"tensor_count": 1, "finite": True, "tensors": [row]}
    return {**core, "manifest_sha256": phase.canonical(core)}


def endpoint_metadata(arm: str, checkpoint: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "olmo-granite-two-source-gate-paired-training-checkpoint/v1",
        "label": f"{arm}_endpoint_02048",
        "arm": arm,
        "step": 2048,
        "dimensions": dict(phase.DIMENSIONS),
        "mapping": "primary_monotone",
        "seed": phase.SEED,
        "objective": "pure_kl",
        "checkpoint": checkpoint,
        "adapter_manifest": manifest(),
        **phase.FLAGS,
    }


def test_fixed_contract_is_exact() -> None:
    assert phase.CONFIG_SCHEMA == "olmo-granite-two-source-gate-evaluation-config/v1"
    assert phase.RESULT_SCHEMA == "olmo-granite-two-source-gate-evaluation-result/v1"
    assert phase.LABELS == (
        "contemporaneous_primary_pure_kl",
        "two_source_scalar_gate_pure_kl",
    )
    assert phase.HELPER_IMPORT_ORDER[-1] == "exact_zero_gate"
    assert len(phase.HELPERS) == 11
    assert phase.TIMEOUT == 1800 and phase.INNER_TIMEOUT == 1680
    assert {
        "secondary_mapping",
        "capture_acceptance",
        "training_acceptance",
    } <= phase.TOP_KEYS
    assert "reference_evaluation_result" not in phase.TOP_KEYS


def test_paired_endpoint_metadata_is_arm_specific(tmp_path: Path) -> None:
    for arm in phase.LABELS:
        checkpoint = {"path": f"/historical/{arm}.pt", "bytes": 7, "sha256": "b" * 64}
        path = tmp_path / f"{arm}.json"
        path.write_text(json.dumps(endpoint_metadata(arm, checkpoint), sort_keys=True))
        config = {f"{arm}_checkpoint": checkpoint, f"{arm}_metadata": bind(path)}
        assert phase.validate_paired_endpoint_metadata(config, arm)["arm"] == arm
        value = json.loads(path.read_text())
        value["objective"] = "kl_cache"
        path.write_text(json.dumps(value, sort_keys=True))
        config[f"{arm}_metadata"] = bind(path)
        with pytest.raises(phase.EvaluationPhaseError, match="endpoint metadata"):
            phase.validate_paired_endpoint_metadata(config, arm)


def test_actual_failed_phase_endpoint_metadata_matches_evaluation_contract() -> None:
    root = STUDY / "paired-training-v1/failure-metadata-v1/run-v1/training"
    for arm, expected_tensors in zip(phase.LABELS, (13, 14), strict=True):
        path = root / arm / f"adapter-endpoint-{arm}-02048.json"
        value = json.loads(path.read_text())
        config = {
            f"{arm}_checkpoint": value["checkpoint"],
            f"{arm}_metadata": bind(path),
        }
        assert phase.validate_paired_endpoint_metadata(config, arm)["label"] == (
            f"{arm}_endpoint_02048"
        )
        assert value["adapter_manifest"]["tensor_count"] == expected_tensors
        assert len(value["adapter_manifest"]["tensors"]) == expected_tensors


def test_recovery_contract_preserves_failed_phase_truth(tmp_path: Path) -> None:
    original_config = "49fe33b8314f3b9f5eea1878af8ed9587f415f7ac3c39363e7d591c2ec25a2eb"
    scope = "endpoints_for_predeclared_evaluation"
    evidence = {"path": "/metadata/evidence.json", "bytes": 7, "sha256": "a" * 64}
    endpoints = {
        arm: {
            "checkpoint": {"path": f"/remote/{arm}.pt", "bytes": 7, "sha256": "b" * 64},
            "metadata": {"path": f"/remote/{arm}.json", "bytes": 7, "sha256": "c" * 64},
            "stat_identity": {
                "path": f"/remote/{arm}.pt",
                "bytes": 7,
                "device": 1,
                "inode": index + 1,
                "mtime_ns": 1,
            },
        }
        for index, arm in enumerate(phase.LABELS)
    }
    result = {
        "schema": "olmo-granite-two-source-gate-saved-endpoint-recovery-result/v1",
        "config_sha256": original_config,
        "original_phase_returncode": 1,
        "original_phase_accepted": False,
        "endpoint_integrity_verified": True,
        "training_updates_verified": True,
        "post_treatment_model_manifest_available": False,
        "recovery_scope": scope,
        "arm_order": list(phase.LABELS),
        "updates_per_arm": 2048,
        "total_updates": 4096,
        "endpoints": endpoints,
        "original_failure": evidence,
        "metadata_validation": evidence,
        "inspection": evidence,
        "source_files_statted": 2048,
        "historical_tensor_hashes": 0,
        "new_endpoint_collector_hashes": 2,
        "strict_zero_cleanups": 2,
        **phase.FLAGS,
    }
    result_path = tmp_path / "result.json"
    result_path.write_text(json.dumps(result, sort_keys=True))
    result_binding = bind(result_path)
    physical = {
        "schema": "olmo-granite-two-source-gate-saved-endpoint-recovery-physical/v1",
        "result": result_binding,
        "inspection": evidence,
        "request": evidence,
        "source_stats_sha256": "d" * 64,
        "historical_checkpoint_stats": {},
        "endpoints": {arm: row["checkpoint"] for arm, row in endpoints.items()},
        "endpoint_stats": {arm: row["stat_identity"] for arm, row in endpoints.items()},
        "source_files_statted": 2048,
        "historical_tensor_hashes": 0,
        "new_endpoint_collector_hashes": 2,
        "strict_zero_cleanups": 2,
        "task_pids_absent": [529411, 529412],
        "original_lock_released": True,
        "protected_pid_present": 68068,
        "inspection_process_reaped": True,
        **phase.FLAGS,
    }
    physical_path = tmp_path / "physical.json"
    physical_path.write_text(json.dumps(physical, sort_keys=True))
    physical_binding = bind(physical_path)
    acceptance = {
        "schema": "olmo-granite-two-source-gate-saved-endpoint-recovery-acceptance/v1",
        "verdict": "ACCEPT_SAVED_PAIRED_ENDPOINTS_FOR_PREDECLARED_EVALUATION",
        "approved": True,
        "config_sha256": original_config,
        "result": result_binding,
        "physical_closure": physical_binding,
        "recovery_scope": scope,
        "original_phase_accepted": False,
        "post_treatment_model_manifest_available": False,
        **phase.FLAGS,
    }
    acceptance_path = tmp_path / "acceptance.json"
    acceptance_path.write_text(json.dumps(acceptance, sort_keys=True))
    config = {
        "training_acceptance": bind(acceptance_path),
        "training_result": result_binding,
        "training_physical_closure": physical_binding,
    }
    assert phase.validate_recovery_contract(config) == (acceptance, result, physical)
    acceptance["original_phase_accepted"] = True
    acceptance_path.write_text(json.dumps(acceptance, sort_keys=True))
    config["training_acceptance"] = bind(acceptance_path)
    with pytest.raises(phase.EvaluationPhaseError, match="endpoint recovery"):
        phase.validate_recovery_contract(config)


def test_gate_wrapper_uses_exact_source_indices_and_alpha() -> None:
    class Base(torch.nn.Module):
        def __init__(self, **dimensions: Any) -> None:
            super().__init__()
            self.dimensions = dimensions
            self.register_buffer("selected", torch.arange(40, dtype=torch.int64) % 32)

    gated = phase.gated_adapter_class(Base, torch, exact_gate)(**phase.DIMENSIONS)
    secondary = [((value + 1) % 31) + 1 for value in gated.selected.tolist()]
    gated.install_gate(secondary)
    source = torch.arange(32 * 2 * 8192, dtype=torch.float32).reshape(32, 2, 8192)
    output = gated.features(source)
    expected = torch.cat((source[gated.selected], source[:1].expand(40, -1, -1)), -1)
    assert torch.equal(output, expected)
    assert list(dict(gated.named_parameters())) == ["alpha"]
    assert "secondary_selected" in dict(gated.named_buffers())
    gated.alpha.data.fill_(1.0)
    assert torch.equal(
        gated.features(source)[..., :8192], source[gated.secondary_selected]
    )


def test_same_fd_tensor_load_detects_atomic_replacement(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"old1")
    expected = stat(path)

    class Torch:
        @staticmethod
        def load(stream: Any, **_kwargs: Any) -> dict[str, Any]:
            assert stream.read() == b"old1"
            replacement = tmp_path / "replacement.pt"
            replacement.write_bytes(b"new1")
            os.replace(replacement, path)
            return {"state_dict": {}}

    with pytest.raises(phase.EvaluationPhaseError, match="changed during load"):
        phase.load_torch_same_fd(path, expected, Torch)


def test_same_fd_tensor_load_returns_mapping(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"payload")

    class Torch:
        @staticmethod
        def load(stream: Any, **_kwargs: Any) -> dict[str, Any]:
            assert stream.read() == b"payload"
            return {"state_dict": {}}

    assert phase.load_torch_same_fd(path, stat(path), Torch) == {"state_dict": {}}


def test_verified_helper_executes_snapshotted_bytes(tmp_path: Path) -> None:
    helper = tmp_path / "helper.py"
    helper.write_text("VALUE = 1\n")
    path, raw = phase.checked_snapshot(bind(helper))
    replacement = tmp_path / "replacement.py"
    replacement.write_text("VALUE = 2\n")
    os.replace(replacement, helper)
    module = phase.load_module("snapshotted_helper_test", path, raw)
    assert module.VALUE == 1


def raw_measurement(target_ids: list[int]) -> dict[str, Any]:
    suffix = {
        "execution_kind": "cached_suffix",
        "scored_tokens": 64,
        "input_tokens": 64,
        "prefix_tokens": 8,
        "target_ids": target_ids,
        "target_ids_sha256": phase.canonical([target_ids]),
    }
    arms = {}
    for name in compare.ARMS:
        arms[name] = {
            "metrics": {"kl_native_to_arm": 0.0, "nll_delta": 0.0},
            "suffix_proof": suffix,
        }
    arms["native_cached"]["parity"] = {
        "passed": True,
        "kl": 0.0,
        "nll_delta": 0.0,
        "argmax_matches": 64,
    }
    return {
        "case_id": "case",
        "article_sha256": "a" * 64,
        "arms": arms,
    }


def test_normalized_row_matches_frozen_comparator_contract() -> None:
    target_ids = list(range(64))
    row = phase.normalized_row(raw_measurement(target_ids), "approximately-256")
    row.update(
        candidate=phase.LABELS[0],
        granite_prefix_quantile_stratum="q1",
        native_reference={"path": "/native.pt", "bytes": 7, "sha256": "b" * 64},
    )
    expected = {
        "case_id": "case",
        "article_sha256": "a" * 64,
        "bucket": "approximately-256",
        "quartile": "q1",
        "target_ids_sha256": phase.canonical(target_ids),
    }
    assert compare._validate_row(row, expected, phase.LABELS[0]) == (7, "b" * 64)


def test_native_budget_and_historical_policy_are_fixed() -> None:
    source = (HERE / "evaluate_phase.py").read_text()
    assert '"native_reference_bytes_maximum": 1 << 30' in source
    assert '"metadata_bytes_maximum": 256 << 20' in source
    assert "load_torch_same_fd" in source
    assert 'capture_physical.get("historical_files_rehashed") != 0' in source
    assert "torch.load(checkpoint_path" not in source
    assert "ACCEPT_VALID_FIXED_PAIRED_TRAINING_PHASE" not in source
    assert "ACCEPT_SAVED_PAIRED_ENDPOINTS_FOR_PREDECLARED_EVALUATION" in source
    assert 'training.get("original_phase_accepted") is not False' in source
    assert (
        'training.get("post_treatment_model_manifest_available") is not False' in source
    )


def test_cpu_receipt_is_exact(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text("{}")
    monkeypatch.setattr(phase, "validate_config", lambda *_args: {})
    monkeypatch.setattr(
        phase,
        "load_helpers",
        lambda _config: {name: object() for name in phase.HELPERS},
    )

    class Cuda:
        @staticmethod
        def is_initialized() -> bool:
            return False

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=Cuda()))
    receipt = phase.validate_only(config_path, hashlib.sha256(b"{}").hexdigest())
    assert receipt == {
        "schema": "olmo-granite-two-source-gate-evaluation-cpu-validation/v1",
        "config_sha256": hashlib.sha256(b"{}").hexdigest(),
        "cpu_validation_passed": True,
        "evaluation_cases_verified": 64,
        "source_files_statted": 64,
        "tensor_values_loaded": 0,
        "imported_helpers": sorted(phase.HELPERS),
        "torch_imported": True,
        "cuda_initialized": False,
        **phase.FLAGS,
    }


def test_source_schema_and_five_arm_names_are_frozen() -> None:
    source = (HERE / "evaluate_phase.py").read_text()
    assert "olmo-granite-two-source-gate-source-capture/v1" in source
    assert "within_bucket_wrong_source" in source
    assert "physical_source_zero" in source
    assert "seeded_untrained" in source
    assert "case-{label}-{index + 1}" in source
