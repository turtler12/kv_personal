from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import types
from typing import Any

import pytest
import torch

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
        assert set(frozen['endpoints']) == {'multisource_baseline', 'supervised_reduced_rank'}
        evaluated.append(args[5])
        return {'rows': 64}

    monkeypatch.setattr(driver, '_execute_training_arm', train)
    monkeypatch.setattr(driver, 'evaluate', evaluate)
    driver.run_recipient(protocol, {'cases': [{'id': 'case'}]}, {}, {}, tmp_path, object(), object(), lambda *_a: None)
    assert trained == ['supervised_reduced_rank']
    assert evaluated == ['multisource_baseline', 'supervised_reduced_rank']
    assert len(cleaned) == 2
    result = json.loads((tmp_path / 'recipient/result.json').read_text())
    assert result['training_arms'] == 1 and result['baseline_training_reused'] is True
    assert all(result[key] is False for key in driver.FLAGS)


def test_baseline_pins_fail_before_untrusted_reference_read(tmp_path: Path) -> None:
    fake = bind(tmp_path / 'fake.json', {})
    with pytest.raises(ValueError, match='accepted binding'):
        driver.validate_baseline({'baseline_reference': {k: fake for k in driver.BASELINE_KEYS}}, {})


@pytest.mark.parametrize('changed', ['companion_mean', 'companion_scale'])
def test_base_normalization_rejects_each_companion_buffer_mutation(
    tmp_path: Path, changed: str
) -> None:
    names = ('x_mean', 'x_scale', 'y_mean', 'y_scale', 'companion_mean', 'companion_scale')
    expected = [
        {'name': name, 'sha256': name + '-accepted', 'finite': True}
        for name in names
    ]
    report = {'adapter_manifest': {'tensors': expected}}
    protocol = {
        'baseline_reference': {
            'initialization_report': bind(tmp_path / 'accepted-init.json', report),
        }
    }
    actual = [dict(row) for row in expected]
    next(row for row in actual if row['name'] == changed)['sha256'] = 'mutated'
    with pytest.raises(ValueError, match=changed):
        driver.validate_base_normalization(protocol, {'tensors': actual})


def test_initializer_allows_only_supervised_factor_parameters(tmp_path: Path) -> None:
    pre = [
        {'name': name, 'sha256': name + '-before'}
        for name in ('encoder', 'decoder', 'companion_encoder', 'bias', 'residual_up')
    ]
    baseline = {
        'initialization_report': bind(
            tmp_path / 'initialization_report.json',
            {'pre_initialize_parameters': pre},
        )
    }
    post = [
        {**row, 'sha256': row['name'] + '-after'}
        if row['name'] in {'encoder', 'decoder', 'companion_encoder'} else dict(row)
        for row in pre
    ]
    rows = [
        {
            'layer': layer, 'rows': 6491, 'finite': True,
            'supervised_factors': True, 'rank': 256,
            'diagnostics': {'factors_finite': True},
        }
        for layer in range(32)
    ]
    sink = {'pre_initialize_parameters': pre, 'post_initialize_parameters': post}
    driver.validate_initialization_isolation({'baseline_reference': baseline}, rows, sink)
    sink['post_initialize_parameters'][-1]['sha256'] = 'forbidden-change'
    with pytest.raises(ValueError, match='undeclared parameter'):
        driver.validate_initialization_isolation({'baseline_reference': baseline}, rows, sink)


def test_supervised_initializer_installs_only_factor_blocks_and_normalization() -> None:
    class Adapter(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dimensions = {
                'source_width': 2, 'target_width': 3, 'rank': 2,
                'target_layers': 2,
            }
            self.encoder = torch.nn.Parameter(torch.zeros(2, 4, 2))
            self.companion_encoder = torch.nn.Parameter(torch.zeros(1, 2, 2))
            self.decoder = torch.nn.Parameter(torch.zeros(2, 2, 3))
            self.bias = torch.nn.Parameter(torch.full((2, 3), 7.0))
            self.register_buffer('x_mean', torch.zeros(2, 1, 4))
            self.register_buffer('x_scale', torch.ones(2, 1, 4))
            self.register_buffer('y_mean', torch.zeros(2, 1, 3))
            self.register_buffer('y_scale', torch.ones(2, 1, 3))
            self.register_buffer('companion_mean', torch.zeros(1, 1, 2))
            self.register_buffer('companion_scale', torch.ones(1, 1, 2))

    def layer_tensors(_captures: Any, layer: int, _maximum: int):
        offset = float(layer * 10)
        x = torch.arange(24, dtype=torch.float32).reshape(6, 4) + offset
        y = torch.arange(18, dtype=torch.float32).reshape(6, 3) - offset
        companion = torch.arange(12, dtype=torch.float32).reshape(6, 2)
        return x, companion if layer == 1 else None, y

    calls = []

    def fit(x: torch.Tensor, y: torch.Tensor, **kwargs: Any):
        calls.append((x.clone(), y.clone(), dict(kwargs)))
        width, rank = x.shape[1], kwargs['rank']
        return types.SimpleNamespace(
            encoder=torch.full((width, rank), float(len(calls))),
            decoder=torch.full((rank, y.shape[1]), float(10 + len(calls))),
            diagnostics={'factors_finite': True},
        )

    adapter = Adapter()
    bias_before = adapter.bias.detach().clone()
    rows = driver.initialize_supervised_adapter(
        adapter,
        object(),
        multi=types.SimpleNamespace(
            _layer_training_tensors=layer_tensors,
            TREATED=(1,), PRIMARY=(0, 1), DEPTH=(0, 2),
        ),
        supervised=types.SimpleNamespace(fit_supervised_reduced_rank_ridge=fit),
        torch=torch,
        persist=lambda row: None,
    )
    assert [row['input_width'] for row in rows] == [4, 6]
    assert torch.equal(adapter.encoder[0], torch.ones(4, 2))
    assert torch.equal(adapter.encoder[1], torch.full((4, 2), 2.0))
    assert torch.equal(adapter.companion_encoder[0], torch.full((2, 2), 2.0))
    assert torch.equal(adapter.decoder[0], torch.full((2, 3), 11.0))
    assert torch.equal(adapter.decoder[1], torch.full((2, 3), 12.0))
    assert torch.equal(adapter.bias, bias_before)
    assert all(call[2] == {'rank': 2, 'ridge_fraction': .01, 'chunk_rows': 128}
               for call in calls)
    assert all(abs(float(call[0].mean())) < 1e-6 for call in calls)


def test_cleanup_runs_and_preserves_primary_if_receipt_write_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cleanup = []
    base = types.SimpleNamespace(cleanup=lambda *_a: cleanup.append(True))
    monkeypatch.setattr(driver, 'write', lambda *_a: (_ for _ in ()).throw(OSError('full')))
    primary = RuntimeError('training failed')
    with pytest.raises(RuntimeError, match='training failed') as caught:
        driver._cleanup_runtime(base, object(), object(), tmp_path, primary, 'trace')
    assert cleanup == [True]
    assert isinstance(caught.value.__cause__, OSError)
