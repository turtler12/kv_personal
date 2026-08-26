"""Contract tests for the frozen Qwen3 32B -> 8B source-adapter v3 campaign."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).parents[3]
PROTOCOL = ROOT / "configs/kv-transfer/qwen3-32b-to-8b-source-adapter-v3-protocol.json"
WINDOWS = ROOT / "configs/kv-transfer/qwen3-32b-to-8b-source-adapter-v3-windows.json"
VALIDATOR = ROOT / "research/kv-transfer/validate_source_adapter_v3.py"
RUNNER = ROOT / "research/kv-transfer/run_qwen3_32b_to_8b_source_adapter_v3.sh"


def load_validator() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "validate_source_adapter_v3", VALIDATOR
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_static_protocol_is_frozen_disjoint_staged_and_budgeted() -> None:
    module = load_validator()
    protocol = load(PROTOCOL)
    windows = load(WINDOWS)

    result = module.validate_static(protocol, windows)

    assert result["valid"] is True
    assert protocol["automatic_launch"] is False
    assert protocol["search_space"]["full_factorial_forbidden"] is True
    assert protocol["search_space"]["key_value_rank_pairs"] == [
        [4, 4],
        [4, 16],
        [4, 64],
    ]
    assert [item["id"] for item in protocol["fixed_baselines"]] == [
        "native8",
        "ridge",
        "current_mapped_only_residual",
        "native32",
    ]
    assert sum(protocol["budget"]["stage_wall_clock_hours"].values()) == 24


def test_architecture_plan_has_four_explicit_supported_recipes_and_asymmetric_fields() -> (
    None
):
    module = load_validator()
    protocol = load(PROTOCOL)

    plan = module.materialize_plan(protocol, "architecture", None)

    assert [arm["candidate_id"] for arm in plan["arms"]] == [
        "mapped_only_residual_control",
        "mapper_source_conditioned_residual",
        "mapper_source_gated_residual",
        "mapper_source_gated_value64",
    ]
    assert {arm["configuration"]["residual_kind"] for arm in plan["arms"]} == {
        "mlp",
        "gated",
    }
    assert all(arm["configuration"]["key_rank"] == 4 for arm in plan["arms"])
    assert [arm["configuration"]["value_rank"] for arm in plan["arms"]] == [
        16,
        16,
        16,
        64,
    ]


def test_rank_round_expands_promoted_parents_into_asymmetric_kv_pairs() -> None:
    module = load_validator()
    protocol = load(PROTOCOL)
    parent_plan = module.materialize_plan(protocol, "architecture", None)
    parents = {
        "round": "architecture",
        "promoted": parent_plan["arms"][:2],
    }

    plan = module.materialize_plan(protocol, "rank", parents)

    assert len(plan["arms"]) == 6
    assert {
        (arm["configuration"]["key_rank"], arm["configuration"]["value_rank"])
        for arm in plan["arms"]
    } == {(4, 4), (4, 16), (4, 64)}


def test_manifest_verifier_rejects_prior_token_leakage(tmp_path: Path) -> None:
    module = load_validator()
    windows = load(WINDOWS)
    hashes = [f"{index:064x}" for index in range(64)]
    generated = {
        "sample_offset": 30000,
        "train": hashes[:48],
        "validation": hashes[48:],
    }
    generated_path = tmp_path / "generated.json"
    generated_path.write_text(json.dumps(generated), encoding="utf-8")
    clean_path = tmp_path / "clean.json"
    clean_path.write_text(json.dumps({"train": ["f" * 64]}), encoding="utf-8")

    result = module.verify_sample_manifest(
        windows=windows,
        window_id="architecture_train_validation",
        generated_path=generated_path,
        prior_paths=[clean_path],
        frozen_path=None,
    )
    assert result["valid"] is True

    leaked_path = tmp_path / "leaked.json"
    leaked_path.write_text(json.dumps({"validation": [hashes[0]]}), encoding="utf-8")
    with pytest.raises(module.ContractError, match="token overlap"):
        module.verify_sample_manifest(
            windows=windows,
            window_id="architecture_train_validation",
            generated_path=generated_path,
            prior_paths=[leaked_path],
            frozen_path=None,
        )


def test_runner_requires_explicit_execution_and_passes_key_value_ranks() -> None:
    shell = RUNNER.read_text(encoding="utf-8")

    assert "require_execute" in shell
    assert 'There is deliberately no implicit "all" command' in shell
    assert '--key-rank "$key_rank" --value-rank "$value_rank"' in shell
    assert "V3_CODE_SNAPSHOT_SHA256" in shell
    assert "run_qwen3_32b_to_8b_source_adapter_v3.sh run-round ROUND --execute" in shell
