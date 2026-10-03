from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import time

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("audit_driver_tested", HERE / "audit_driver.py")
assert SPEC is not None and SPEC.loader is not None
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_built_protocol_is_no_update_train_only_and_fully_bound() -> None:
    protocol = json.loads((HERE / "protocol-gh200-v1.json").read_text())
    assert protocol["schema"] == driver.SCHEMA
    assert protocol["case_count"] == protocol["train_cases"] == 32
    assert protocol["dev_cases"] == protocol["updates"] == 0
    assert protocol["training_authorized"] is False
    assert protocol["optimizer_authorized"] is False
    assert protocol["stage_timeout_seconds"] == {"source": 600, "recipient": 1200}
    assert protocol["timeout_seconds"] == 1800
    assert protocol["checkpoint_labels"] == ["parent", "endpoint"]
    assert protocol["checkpoints"]["parent"]["sha256"] == driver.PARENT_SHA
    assert protocol["checkpoints"]["endpoint"]["sha256"] == driver.ENDPOINT_SHA
    assert protocol["decision_rules"] == {
        "analytic_equal_ce_kl_optimum_mean_kl_gate": 0.02,
        "required_buckets": ["approximately-256", "approximately-512"],
        "classification_if_both_bucket_means_strictly_above_gate":
            "EQUAL_WEIGHT_OUTPUT_TARGET_MISMATCH",
        "classification_otherwise":
            "OUTPUT_TARGET_MISMATCH_INCONCLUSIVE_AT_THIS_COHORT",
    }
    review = HERE / "upload-v1/GRADIENT-AUDIT-DESIGN-REVIEW.md"
    assert protocol["design_review"]["sha256"] == _sha(review)
    assert set(protocol["code"]) == set(driver.CODE_FILES)
    for key, name in driver.CODE_FILES.items():
        local = HERE / "upload-v1" / name
        assert protocol["code"][key]["bytes"] == local.stat().st_size
        assert protocol["code"][key]["sha256"] == _sha(local)


def test_built_protocol_binds_valid_negative_scale_result() -> None:
    protocol = json.loads((HERE / "protocol-gh200-v1.json").read_text())
    local = HERE / "upload-v1/scale-comparison-v1.json"
    scale = json.loads(local.read_text())
    assert protocol["scale_comparison"]["sha256"] == _sha(local)
    assert scale["decision"]["classification"] == "2048_UNIQUE_SCHEDULE_NOT_SUPPORTED"
    assert scale["quality_certified"] is False


def test_upload_manifest_excludes_model_and_cache_tensors() -> None:
    manifest = json.loads((HERE / "upload-manifest-v1.json").read_text())
    assert manifest["no_model_or_cache_tensor_upload"] is True
    names = {Path(row["path"]).name for row in manifest["files"]}
    assert not any(name.endswith((".pt", ".pth", ".safetensors", ".bin")) for name in names)
    assert {"cases-v1.json", "protocol-gh200-v1.json", "gradient_core.py",
            "compare_audit.py", "scale-comparison-v1.json"} <= names


def test_stage_deadline_is_enforced_and_restores_alarm_handler() -> None:
    previous = signal.getsignal(signal.SIGALRM)
    with pytest.raises(driver.StageTimeoutError, match="source stage exceeded"):
        with driver.stage_deadline(1, "source"):
            time.sleep(1.1)
    assert signal.getsignal(signal.SIGALRM) == previous
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


def test_final_source_file_rehash_is_persisted_and_rejects_mutation(tmp_path: Path) -> None:
    source = tmp_path / "capture.pt"
    source.write_bytes(b"frozen-capture")
    record = {"path": str(source), "bytes": source.stat().st_size, "sha256": _sha(source)}
    captures = {"case-1": {"file": record}}
    payload = {"case_ids": ["case-1"]}
    destination = tmp_path / "source-files-after.json"
    result = driver.verify_source_files(captures, payload, destination)
    assert result["rows"] == 1
    assert json.loads(destination.read_text()) == {
        "case_ids": ["case-1"], "files": {"case-1": record},
        "source_files_unchanged": True,
    }
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="file binding changed"):
        driver.verify_source_files(captures, payload, tmp_path / "should-not-exist.json")
