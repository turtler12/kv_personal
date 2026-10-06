"""Local policy freezing never reads a private schedule, dataset, or checkpoint."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("build_record_order_policy_v1.py")


def module() -> Any:
    spec = importlib.util.spec_from_file_location("record_order_policy_builder_tested", SCRIPT)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_build_uses_actual_completed_metadata_without_private_data(monkeypatch):
    value = module()
    trainer = value._trainer(SCRIPT.parent)
    original_sha = trainer.sha

    def allowed_hash(path):
        assert path.name not in {"schedule.json", "train.json", "dev.json", "final.json"}
        assert path.suffix != ".pt" and "checkpoints" not in path.parts
        return original_sha(path)

    monkeypatch.setattr(trainer, "sha", allowed_hash)
    monkeypatch.setattr(value, "_trainer", lambda _: trainer)
    policy = value.build_policy()
    assert policy["candidate"] == "record-order-v1"
    assert policy["selected_step"] == 1024
    assert policy["selected_checkpoint_sha256"] == trainer.PARENT_CHECKPOINT_SHA256
    assert policy["augmentation"]["seed"] == 202610052
    assert policy["objective"]["equal_context_weight"] == 0.25
    assert policy["objective"]["contexts_per_update"] == 4
    assert not any("attention" in key for key in policy["objective"])
    assert policy["attention_audit_sha256"] == value.ATTENTION_AUDIT_SHA256
    assert len(trainer.EVIDENCE_POLICY_PATHS) == 45
    assert set(policy) == trainer.REQUIRED_POLICY_KEYS
    assert policy["plan_sha256"] == policy["rationale_sha256"]
    assert policy["neighbor_margin_schedule_sha256"] == policy["lower_lr_schedule_sha256"]


def test_builder_rejects_changed_attention_audit(monkeypatch):
    value = module()
    trainer = value._trainer(SCRIPT.parent)
    original_sha = trainer.sha
    audit_path = SCRIPT.parent / "remote-evidence/attention-response-evaluation-v1/independent-development-validation.json"
    monkeypatch.setattr(trainer, "sha", lambda path: "0" * 64 if path == audit_path else original_sha(path))
    monkeypatch.setattr(value, "_trainer", lambda _: trainer)
    with pytest.raises(ValueError, match="canonical attention rejection"):
        value.build_policy()


def test_builder_rejects_changed_private_schedule_hash_receipt(monkeypatch):
    value = module()
    original_read = Path.read_text
    path = SCRIPT.parent / "remote-evidence/neighbor-margin-v1/prepare/DONE.json"

    def changed(self, *args, **kwargs):
        raw = original_read(self, *args, **kwargs)
        if self == path:
            record = json.loads(raw)
            record["schedule_sha256"] = "0" * 64
            return json.dumps(record)
        return raw

    monkeypatch.setattr(Path, "read_text", changed)
    with pytest.raises(ValueError, match="schedule hash receipt differs"):
        value.build_policy()


def test_main_preserves_existing_policy(tmp_path, monkeypatch):
    value = module()
    target = tmp_path / "record-order-policy-v1.json"
    target.write_text("immutable prior policy\n")
    monkeypatch.setattr(value, "HERE", tmp_path)
    monkeypatch.setattr(value, "build_policy", lambda: {"synthetic": "write-exclusivity-only"})
    with pytest.raises(FileExistsError):
        value.main()
    assert target.read_text() == "immutable prior policy\n"
