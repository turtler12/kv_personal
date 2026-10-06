from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "validate_training_v7_under_test", HERE / "validate_training_v7.py"
)
assert spec and spec.loader
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def campaign(tmp_path: Path, name: str = "campaign-v11") -> Path:
    root = tmp_path / name
    root.mkdir()
    write_json(root / "iteration.json", {"schema_version": "scale72-residual-two-pass/v1"})
    write_json(root / "config.json", {"steps": 1024})
    return root


def test_two_pass_geometry_is_exact() -> None:
    geometry = training._training_geometry(
        {"schema_version": "scale72-residual-two-pass/v1"}
    )
    assert geometry == {
        "updates": 1024,
        "event_count": 2049,
        "visits_per_case": 2,
        "coverage_questions": 32,
        "coverage_context_questions": 16,
        "checkpoint_steps": list(range(0, 1025, 128)),
    }
    assert training._training_geometry({"schema_version": "scale72-residual-only/v1"})[
        "checkpoint_steps"
    ] == [0, 128, 256, 384, 512]


def test_two_pass_prelaunch_uses_v11_top_level_bindings(tmp_path: Path) -> None:
    root = campaign(tmp_path)
    prelaunch = {
        "campaign": "campaign-v11",
        "validation_passed": True,
        "iteration_sha256": training.sha(root / "iteration.json"),
        "config_sha256": training.sha(root / "config.json"),
    }
    training._require_prelaunch_bindings(
        prelaunch, {"schema_version": "scale72-residual-two-pass/v1"}, root
    )


@pytest.mark.parametrize("field", ["iteration_sha256", "config_sha256"])
def test_two_pass_prelaunch_rejects_hash_tamper(tmp_path: Path, field: str) -> None:
    root = campaign(tmp_path)
    prelaunch = {
        "campaign": "campaign-v11",
        "validation_passed": True,
        "iteration_sha256": training.sha(root / "iteration.json"),
        "config_sha256": training.sha(root / "config.json"),
    }
    prelaunch[field] = "0" * 64
    with pytest.raises(AssertionError):
        training._require_prelaunch_bindings(
            prelaunch, {"schema_version": "scale72-residual-two-pass/v1"}, root
        )


def test_legacy_prelaunch_contract_remains_nested(tmp_path: Path) -> None:
    root = campaign(tmp_path, "campaign-v9")
    prelaunch = {
        "validation_passed": True,
        "artifact_sha256": {
            "iteration": training.sha(root / "iteration.json"),
            "config": training.sha(root / "config.json"),
        },
    }
    training._require_prelaunch_bindings(
        prelaunch, {"schema_version": "scale72-rank128/v1"}, root
    )


def test_validator_routes_to_v11_strict_and_v6_smoke() -> None:
    assert training.VALIDATE_RESULTS_PATH.name == "validate_results_v11.py"
    assert training.SMOKE_PATH.name == "validate_smoke_v6.py"
    assert training.strict.TWO_PASS_SCHEMA == "scale72-residual-two-pass/v1"
