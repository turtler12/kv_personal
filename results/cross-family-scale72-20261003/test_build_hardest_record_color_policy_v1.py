"""Policy freezing preserves reviewed evidence without accessing private inputs."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).with_name("build_hardest_record_color_policy_v1.py")


def module() -> Any:
    spec = importlib.util.spec_from_file_location("hardest_color_policy_tested", SCRIPT)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_actual_metadata_policy_preserves_science_and_private_boundary(monkeypatch):
    value = module()
    original = value.digest

    def allowed(path):
        assert path.name not in value.PRIVATE_ARTIFACT_NAMES | {"train.json", "dev.json", "final.json"}
        assert path.suffix not in {".pt", ".safetensors"}
        return original(path)

    monkeypatch.setattr(value, "digest", allowed)
    policy = value.build_policy()
    trainer = value._trainer(SCRIPT.parent)
    assert policy["candidate"] == "hardest-record-color-v1"
    assert policy["selected_step"] == 1024
    assert policy["selected_checkpoint_sha256"] == trainer.PARENT_CHECKPOINT_SHA256
    assert policy["updates"] == 128
    assert policy["augmentation"]["seed"] == 202610052
    assert policy["objective"]["contexts_per_update"] == 4
    assert policy["objective"]["equal_context_weight"] == 0.25
    assert policy["record_order_audit_sha256"] == value.STRICT_AUDIT_SHA256
    assert policy["alignment_identifiability_result_sha256"] == value.DIAGNOSTIC_SHA256
    assert policy["record_order_schedule_sha256"] == policy["lower_lr_schedule_sha256"]
    assert set(policy) == trainer.REQUIRED_POLICY_KEYS
    assert len(trainer.EVIDENCE_POLICY_PATHS) == 53


@pytest.mark.parametrize("name", ["record-order-policy-v1.json", "independent-development-validation.json", "RESULT.json"])
def test_changed_completed_evidence_refused(monkeypatch, name):
    value = module()
    original = value.digest
    monkeypatch.setattr(value, "digest", lambda path: "0" * 64 if path.name == name else original(path))
    with pytest.raises(ValueError, match="predecessor or diagnostic evidence differs"):
        value.build_policy()


def test_new_unbound_evidence_cannot_use_an_invented_hash(monkeypatch):
    value = module()
    trainer = value._trainer(SCRIPT.parent)
    trainer.EVIDENCE_POLICY_PATHS = {**trainer.EVIDENCE_POLICY_PATHS, "unknown_sha256": "unrecorded/private.json"}
    monkeypatch.setattr(value, "_trainer", lambda _: trainer)
    with pytest.raises(ValueError, match="missing audited evidence hash"):
        value.build_policy()


def test_private_candidate_payload_is_never_read_even_when_present(monkeypatch):
    value = module()
    trainer = value._trainer(SCRIPT.parent)
    field = "neighbor_margin_schedule_sha256"
    relative = "fixture/prepare/hardest-color-negatives.json"
    trainer.EVIDENCE_POLICY_PATHS = {**trainer.EVIDENCE_POLICY_PATHS, field: relative}
    monkeypatch.setattr(value, "_trainer", lambda _: trainer)
    original_is_file, original_digest = Path.is_file, value.digest
    monkeypatch.setattr(Path, "is_file", lambda path: True if path.name == "hardest-color-negatives.json" else original_is_file(path))

    def no_private_read(path):
        assert path.name != "hardest-color-negatives.json"
        return original_digest(path)

    monkeypatch.setattr(value, "digest", no_private_read)
    policy = value.build_policy()
    assert policy[field] == policy["lower_lr_schedule_sha256"]


def test_existing_policy_is_never_overwritten(tmp_path, monkeypatch):
    value = module()
    destination = tmp_path / "hardest-record-color-policy-v1.json"
    destination.write_text("preserved\n")
    monkeypatch.setattr(value, "HERE", tmp_path)
    monkeypatch.setattr(value, "build_policy", lambda: {})
    with pytest.raises(FileExistsError):
        value.main()
    assert destination.read_text() == "preserved\n"
