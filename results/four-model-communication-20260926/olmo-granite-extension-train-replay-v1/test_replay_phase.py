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
