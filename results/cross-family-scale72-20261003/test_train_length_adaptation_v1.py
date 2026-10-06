from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("train_length_adaptation_v1.py")


def module() -> Any:
    spec = importlib.util.spec_from_file_location("train_length_adaptation_v1_tested", SCRIPT)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


class Tokenizer:
    def encode(self, value: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        return list(range(len(value.split())))


def fake_length_builder(cases, tokenizer, *, lengths, count_per_length):
    assert len(cases) == count_per_length == len(lengths) == 1
    base, length = cases[0], lengths[0]
    return [{
        **base, "id": f"{base['id']}-t{length}", "bucket": length,
        "target_prefix_tokens": length, "nominal_length": length,
    }]


def policy_fixture(tmp_path: Path) -> tuple[Any, Path, Path]:
    value = module()
    root = tmp_path
    paths = value._paths(root)
    for name in value.PRODUCTION_MODULES:
        source = root / "src-v10" / value.PRODUCTION_PACKAGE
        source.mkdir(parents=True, exist_ok=True)
        (source / name).write_text(name + "\n")
    write(paths["config"], {
        "source": "/models/llama", "target": "/models/qwen", "rank": 64,
        "ridge": 0.001, "lr": 7.5e-6, "mse_weight": 0.05,
    })
    write(paths["selection"], {
        "step": 1024, "checkpoint_sha256": value.PARENT_CHECKPOINT_SHA256,
        "checkpoint": str(root / "campaign-v11/train/checkpoints/step-01024.pt"),
    })
    write(paths["rejected"], {"accepted": False, "final_has_not_run": True})
    train_rows = [{"id": "frozen"}]
    write(paths["train"], train_rows)
    write(paths["parent_train"], train_rows)
    write(paths["adoption"], {
        "campaign": "campaign-v13",
        "inherited_artifacts": {"data/train.json": value.sha(paths["train"])},
    })
    write(paths["adoption_proof"], {"campaign": "campaign-v13"})
    write(paths["audit"], {
        "protocol_valid": True, "scientific_acceptance_passed": False,
        "verdict": "REJECTED.json", "checkpoint_sha256": value.PARENT_CHECKPOINT_SHA256,
    })
    policy_path = root / "length-adaptation-src-v1/policy.json"
    policy = {
        "schema_version": value.POLICY_SCHEMA, "candidate": "length-adaptation-v1",
        "scientific_change":
        "128 residual-only updates balanced across 1K,2K,4K,8K training contexts",
        "adaptive_candidate": True, "causal_length_claim": False,
        "parent_campaign": "campaign-v13", "parent_audit_sha256": value.sha(paths["audit"]),
        "parent_selection_sha256": value.sha(paths["selection"]),
        "parent_config_sha256": value.sha(paths["config"]),
        "parent_adoption_sha256": value.sha(paths["adoption"]),
        "parent_adoption_proof_sha256": value.sha(paths["adoption_proof"]),
        "selected_step": 1024, "selected_checkpoint_sha256": value.PARENT_CHECKPOINT_SHA256,
        "source_version": "length-adaptation-src-v1",
        "candidate_script_sha256": value.sha(SCRIPT),
        "production_source_version": "src-v10",
        "production_source_sha256": {
            name: value.sha(root / "src-v10" / value.PRODUCTION_PACKAGE / name)
            for name in value.PRODUCTION_MODULES
        },
        "seed": 17, "lengths": list(value.LENGTHS),
        "cases_per_length": value.CASES_PER_LENGTH, "updates": value.UPDATES,
        "checkpoint_steps": list(value.CHECKPOINT_STEPS),
        "training_policy": value.TRAINING_POLICY, "optimizer": value.OPTIMIZER_POLICY,
        "objective": value.OBJECTIVE_POLICY,
        "training_data_policy": {
            "identity_source": "campaign-v10/data/train.json",
            "unique_frozen_train_identities": 128,
            "one_original_and_derived_counterfactual_per_update": True,
            "length_builder": "cross_family_speed_experiments.build_length_diagnostics",
            "counterfactual_builder": "cross_family_scale72._counterfactual_training_case",
            "development_or_final_text_used": False, "captures_persisted": False,
        },
    }
    write(policy_path, policy)
    return value, root, policy_path


def test_schedule_is_seeded_balanced_and_uses_each_identity_once():
    value = module()
    cases = [{
        "id": f"case-{index}", "base_id": f"base-{index}",
        "prefix": f"fact {index}", "wrong_prefix": f"wrong {index}",
        "answer": "a", "wrong_answer": "b",
    } for index in range(128)]
    first = value.build_schedule(cases, Tokenizer(), 91, fake_length_builder)
    second = value.build_schedule(cases, Tokenizer(), 91, fake_length_builder)
    reordered = value.build_schedule(
        cases, Tokenizer(), 91, fake_length_builder, order_seed=999,
    )
    assert first == second
    assert {item["base_id"]: item["assigned_length"] for item in first} == {
        item["base_id"]: item["assigned_length"] for item in reordered
    }
    assert [item["base_id"] for item in first] != [item["base_id"] for item in reordered]
    assert len({item["base_id"] for item in first}) == 128
    assert Counter(item["assigned_length"] for item in first) == Counter({
        1024: 32, 2048: 32, 4096: 32, 8192: 32,
    })


def test_schedule_rejects_identity_reuse():
    value = module()
    cases = [{"id": str(index), "base_id": "same", "prefix": "x"} for index in range(128)]
    with pytest.raises(ValueError, match="128 frozen training identities"):
        value.build_schedule(cases, Tokenizer(), 1, fake_length_builder)


def test_policy_binds_rejected_parent_and_source(tmp_path):
    value, root, policy_path = policy_fixture(tmp_path)
    policy, config = value.validate_policy(root, policy_path)
    assert policy["causal_length_claim"] is False
    assert config["target"] == "/models/qwen"


def test_policy_rejects_parent_audit_tamper(tmp_path):
    value, root, policy_path = policy_fixture(tmp_path)
    audit = value._paths(root)["audit"]
    write(audit, {"protocol_valid": False})
    with pytest.raises(ValueError, match="parent binding differs"):
        value.validate_policy(root, policy_path)


def test_policy_rejects_inherited_train_byte_tamper(tmp_path):
    value, root, policy_path = policy_fixture(tmp_path)
    write(value._paths(root)["parent_train"], [{"id": "changed"}])
    with pytest.raises(ValueError, match="parent V13 rejection/selection differs"):
        value.validate_policy(root, policy_path)


def test_state_report_detects_frozen_change_and_residual_change():
    torch = pytest.importorskip("torch")
    value = module()

    class Mapper:
        def __init__(self):
            self.state = {
                name: torch.tensor([float(index)])
                for index, name in enumerate(
                    ("weight", "bias", "selected", "x_mean", "x_scale", "y_mean", "y_scale",
                     "down", "up"))
            }

        def state_dict(self):
            return self.state

    mapper = Mapper()
    frozen_names = ("weight", "bias", "selected", "x_mean", "x_scale", "y_mean", "y_scale")
    frozen = {name: value._tensor_hash(mapper.state[name]) for name in frozen_names}
    before = value._state_report(mapper, frozen)
    mapper.state["up"] += 1
    after_residual = value._state_report(mapper, frozen)
    mapper.state["weight"] += 1
    after_frozen = value._state_report(mapper, frozen)
    assert before["frozen_state_bit_identical"] is True
    assert before["trainable_state_sha256"] != after_residual["trainable_state_sha256"]
    assert after_residual["frozen_state_bit_identical"] is True
    assert after_frozen["frozen_state_bit_identical"] is False


def test_prepare_refuses_existing_output_before_importing_models(tmp_path, monkeypatch):
    value = module()
    output = tmp_path / "length-adaptation-v1"
    output.mkdir()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(FileExistsError, match="already exists"):
        value.prepare(tmp_path, output, tmp_path / "missing-policy.json")


def test_cli_rejects_unexpected_paths(tmp_path):
    value = module()
    with pytest.raises(ValueError, match="unexpected length-adaptation"):
        value.main([
            "--root", str(tmp_path), "--output", str(tmp_path / "wrong"),
            "--policy", str(tmp_path / "wrong.json"), "--stage", "prepare",
        ])
