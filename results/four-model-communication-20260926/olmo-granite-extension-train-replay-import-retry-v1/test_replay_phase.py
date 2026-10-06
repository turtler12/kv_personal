from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parent


def load_driver():
    path = ROOT / "replay_phase.py"
    spec = importlib.util.spec_from_file_location("extension_replay_driver_tested", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def binding(driver, path: Path) -> dict[str, object]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": driver.sha256(path)}


def test_native_reference_reuse_checks_full_frozen_evidence(tmp_path: Path) -> None:
    driver = load_driver()
    target_ids = list(range(64))
    trace = [{"purpose": "frozen_native_full"}]
    proof = {"execution_kind": "native_full"}
    payload_path = tmp_path / "00.pt"
    torch.save(
        {
            "schema": "olmo-granite-train-replay-native-reference/v1",
            "case_id": "case-0",
            "article_sha256": "a" * 64,
            "logits": torch.zeros((1, 64, 49159), dtype=torch.float32),
            "target_ids": target_ids,
            "trace": trace,
            "execution_proof": proof,
        },
        payload_path,
    )
    row = {
        "case_id": "case-0",
        "file": binding(driver, payload_path),
        "target_ids_sha256": driver.prior_canonical(target_ids),
        "trace": trace,
        "execution_proof": proof,
        "shape": [1, 64, 49159],
        "dtype": "torch.float32",
    }
    values = {
        "manifest": {"records": [row]},
        "native_stats": [driver.stat_identity(payload_path)],
        "inputs": {"dev": [{"id": "case-0", "article_sha256": "a" * 64}]},
    }
    observed = driver.load_references(values, torch)
    assert list(observed) == ["case-0"]
    changed = json.loads(json.dumps(values))
    changed["manifest"]["records"][0]["trace"] = [{"purpose": "changed"}]
    with pytest.raises(driver.ReplayError, match="payload"):
        driver.load_references(changed, torch)


def test_historical_identity_receipt_rejects_same_size_replacement(tmp_path: Path) -> None:
    driver = load_driver()
    path = tmp_path / "source.pt"
    path.write_bytes(b"abcd")
    anchor = driver.stat_identity(path)
    assert driver.snapshot_identities([anchor]) == [anchor]
    replacement = tmp_path / "replacement.pt"
    replacement.write_bytes(b"wxyz")
    replacement.replace(path)
    with pytest.raises(driver.ReplayError, match="identity"):
        driver.snapshot_identities([anchor])


def test_result_contract_is_train_only_and_zero_new_tensors() -> None:
    source = (ROOT / "replay_phase.py").read_text()
    assert '"evaluations": {"extended_endpoint": result}' in source
    assert '"new_tensor_files": 0' in source
    assert '"historical_files_rehashed": 0' in source
    assert '"dev_evaluation_performed": False' in source
    assert '"training_performed": False' in source
    assert "torch.optim" not in source


def test_validate_only_imports_helpers_from_validated_base_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    driver = load_driver()
    studies = ROOT.parent
    wrapper = json.loads(
        (studies / "olmo-granite-extension-train-replay-v1/protocol-h100-v1.json").read_text()
    )
    prior_wrapper = json.loads(
        (studies / "olmo-granite-train-replay-v1/protocol-h100-v1.json").read_text()
    )
    base = json.loads(
        (
            studies
            / "olmo-granite-route-v1/evaluation-manifest-device-retry-v1/protocol-h100-v1.json"
        ).read_text()
    )
    assert "helpers" not in wrapper
    assert "helpers" not in prior_wrapper
    assert set(base["helpers"]) == {
        "continuation_scoring",
            "fit_probe",
            "mesh_adapter",
            "mesh_architectures",
        "mesh_rendering",
        "resource_guard",
        "roster_runtime",
        "selected_layer_training",
        "transfer_controls",
        "transfer_runtime",
    }
    config_path = tmp_path / "protocol-h100-v1.json"
    config_path.write_text(json.dumps(wrapper))
    observed: list[object] = []

    class Base:
        @staticmethod
        def load_helpers(config: object) -> dict[str, object]:
            observed.append(config)
            assert config is base
            return {name: object() for name in reversed(tuple(base["helpers"]))}

    monkeypatch.setattr(
        driver,
        "validate_config",
        lambda *_args: {"base": Base(), "base_config": base},
    )
    receipt = driver.validate_only(config_path, "a" * 64)
    assert observed == [base]
    assert receipt["imported_helpers"] == sorted(base["helpers"])
    assert receipt["cpu_validation_passed"] is True
    assert receipt["cuda_initialized"] is False


def test_execute_uses_the_same_validated_base_config_for_helpers() -> None:
    source = (ROOT / "replay_phase.py").read_text()
    assert 'base = v["base"]' in source
    assert 'base_config = v["base_config"]' in source
    assert "mods = base.load_helpers(base_config)" in source
    assert "guard.resources(dict(base_config), admission=True)" in source
    assert "prior.check(base_config[\"manifest\"])" in source
    assert "prior.evaluate_candidate(" in source
    assert "base_config," in source
