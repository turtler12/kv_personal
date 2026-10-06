from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


training = load_module('validate_training_v6_under_test', HERE / 'validate_training_v6.py')
selection = load_module('validate_selection_v4_under_test', HERE / 'validate_selection_v4.py')


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + '\n')


def campaign(tmp_path: Path) -> Path:
    root = tmp_path / 'campaign-v10'
    root.mkdir()
    write_json(root / 'iteration.json', {'schema_version': 'scale72-residual-only/v1'})
    write_json(root / 'config.json', {'rank': 64})
    return root


def test_residual_only_prelaunch_uses_top_level_hashes(tmp_path: Path) -> None:
    root = campaign(tmp_path)
    prelaunch = {
        'campaign': 'campaign-v10',
        'validation_passed': True,
        'iteration_sha256': training.sha(root / 'iteration.json'),
        'config_sha256': training.sha(root / 'config.json'),
    }

    training._require_prelaunch_bindings(
        prelaunch, {'schema_version': 'scale72-residual-only/v1'}, root
    )


@pytest.mark.parametrize('field', ['iteration_sha256', 'config_sha256'])
def test_residual_only_prelaunch_rejects_hash_tamper(tmp_path: Path, field: str) -> None:
    root = campaign(tmp_path)
    prelaunch = {
        'campaign': 'campaign-v10',
        'validation_passed': True,
        'iteration_sha256': training.sha(root / 'iteration.json'),
        'config_sha256': training.sha(root / 'config.json'),
    }
    prelaunch[field] = '0' * 64

    with pytest.raises(AssertionError):
        training._require_prelaunch_bindings(
            prelaunch, {'schema_version': 'scale72-residual-only/v1'}, root
        )


def test_legacy_prelaunch_contract_is_unchanged(tmp_path: Path) -> None:
    root = campaign(tmp_path)
    prelaunch = {
        'validation_passed': True,
        'artifact_sha256': {
            'iteration': training.sha(root / 'iteration.json'),
            'config': training.sha(root / 'config.json'),
        },
    }

    training._require_prelaunch_bindings(
        prelaunch, {'schema_version': 'scale72-rank128/v1'}, root
    )


def test_selection_v4_uses_v10_strict_contract() -> None:
    assert selection.STRICT_PATH.name == 'validate_results_v10.py'
    assert selection.strict.RESIDUAL_ONLY_POLICY['mode'] == 'residual-only'
