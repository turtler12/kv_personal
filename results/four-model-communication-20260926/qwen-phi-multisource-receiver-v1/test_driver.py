from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
import types
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent
SUPPORT = ROOT.parent / 'qwen-phi-selected-layer-comparison-v1/candidate-v5/upload-v1'
sys.path.append(str(SUPPORT))
spec = importlib.util.spec_from_file_location('multisource_driver_tests', ROOT / 'pilot_driver.py')
assert spec and spec.loader
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def bind(path: Path, value: Any) -> dict[str, Any]:
    path.write_text(json.dumps(value))
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': driver.sha(path)}


def test_freeze_precedes_every_dev_and_reference_never_trained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trained, evaluated, cleaned = [], [], []
    model = {'finite': True, 'manifest_sha256': 'native'}
    protocol = {'stage_timeout_seconds': {'training': 300, 'evaluation': 300},
                'baseline_reference': {
                    'endpoint': bind(tmp_path / 'baseline.json', {'checkpoint': 'old'}),
                    'initialization_report': bind(tmp_path / 'init.json', {'seed': 2026100112})}}
    base = types.ModuleType('base_driver')
    base.cleanup = lambda _t, _r, p: cleaned.append(p)  # type: ignore[attr-defined]
    base.frozen_after = lambda *_a: None  # type: ignore[attr-defined]
    roster = types.ModuleType('roster_runtime')
    roster.parameter_manifest = lambda *_a: model  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, 'base_driver', base)
    monkeypatch.setitem(sys.modules, 'roster_runtime', roster)
    monkeypatch.setitem(sys.modules, 'mesh_rendering', types.ModuleType('mesh_rendering'))
    monkeypatch.setattr(driver, 'capture_inventory', lambda *_a: {'unchanged': True})
    monkeypatch.setattr(driver, 'native_model_manifest', lambda _p: model)
    monkeypatch.setattr(driver.selected_training, 'build_fp16_runtime', lambda *_a, **_k: types.SimpleNamespace(model=object()))

    def train(*args: Any) -> tuple[dict, dict]:
        trained.append(args[5])
        assert not (tmp_path / 'recipient/ENDPOINTS-FROZEN.json').exists()
        return {'checkpoint': 'new'}, {'seed': 2026100112}

    def evaluate(*args: Any) -> dict:
        frozen = json.loads((tmp_path / 'recipient/ENDPOINTS-FROZEN.json').read_text())
        assert frozen['dev_evaluation_observed'] is False
        assert set(frozen['endpoints']) == {'primary_monotone', 'multisource'}
        evaluated.append(args[5])
        return {'rows': 64}

    monkeypatch.setattr(driver, '_execute_training_arm', train)
    monkeypatch.setattr(driver, 'evaluate', evaluate)
    driver.run_recipient(protocol, {'cases': [{'id': 'case'}]}, {}, {}, tmp_path, object(), object(), lambda *_a: None)
    assert trained == ['multisource']
    assert evaluated == ['primary_monotone', 'multisource']
    assert len(cleaned) == 2
    result = json.loads((tmp_path / 'recipient/result.json').read_text())
    assert result['training_arms'] == 1 and result['baseline_training_reused'] is True
    assert all(result[key] is False for key in driver.FLAGS)


def test_baseline_pins_fail_before_untrusted_reference_read(tmp_path: Path) -> None:
    fake = bind(tmp_path / 'fake.json', {})
    with pytest.raises(ValueError, match='accepted binding'):
        driver.validate_baseline({'baseline_reference': {k: fake for k in driver.BASELINE_KEYS}}, {})


def test_initializer_rejects_untreated_drift_and_accepts_declared_difference(tmp_path: Path) -> None:
    prior = SUPPORT.parent / 'retrieved-v1/gh200/run-v1/recipient/training/primary_monotone'
    report = json.loads((prior / 'initialization-report.json').read_text())
    original_rows = [json.loads(x) for x in (prior / 'initialization-layers.jsonl').read_text().splitlines()]
    baseline = {k: bind(tmp_path / (k + '.json'), v) for k, v in {'initialization_report': report}.items()}
    path = tmp_path / 'rows.jsonl'
    path.write_text('\n'.join(json.dumps(x) for x in original_rows))
    baseline['initialization_layers'] = {'path': str(path), 'bytes': path.stat().st_size, 'sha256': driver.sha(path)}
    sink = {k: copy.deepcopy(report[k]) for k in ['pre_initialize_parameters', 'post_initialize_parameters']}
    sink['pre_initialize_parameters'].append({'name': 'companion_encoder'})
    sink['post_initialize_parameters'].append({'name': 'companion_encoder'})
    rows = copy.deepcopy(original_rows)
    rows[3]['coefficient_float32_sha256'] = 'treatment'
    driver.validate_initialization_isolation({'baseline_reference': baseline}, rows, sink)
    rows[0]['coefficient_float32_sha256'] = 'changed'
    with pytest.raises(ValueError, match='untreated initializer'):
        driver.validate_initialization_isolation({'baseline_reference': baseline}, rows, sink)


def test_cleanup_runs_and_preserves_primary_if_receipt_write_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cleanup = []
    base = types.SimpleNamespace(cleanup=lambda *_a: cleanup.append(True))
    monkeypatch.setattr(driver, 'write', lambda *_a: (_ for _ in ()).throw(OSError('full')))
    primary = RuntimeError('training failed')
    with pytest.raises(RuntimeError, match='training failed') as caught:
        driver._cleanup_runtime(base, object(), object(), tmp_path, primary, 'trace')
    assert cleanup == [True]
    assert isinstance(caught.value.__cause__, OSError)
