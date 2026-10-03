"""Keep training deployment isolated and closed until capture is accepted."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STUDY = Path(__file__).resolve().parent
builder = load('training_builder_test', STUDY / 'build_training_bundle.py')
operator = load('training_operator_test', STUDY / 'operate_training.py')


def test_no_capture_acceptance_means_no_training_artifacts(tmp_path, monkeypatch) -> None:
    capture = STUDY / 'protocol-h100-v1.json'
    # Real frozen config; deliberately no independent capture acceptance.
    (tmp_path / capture.name).write_bytes(capture.read_bytes())
    output = tmp_path / 'training-v1'
    output.mkdir()
    monkeypatch.setattr(builder, 'STUDY', tmp_path)
    monkeypatch.setattr(builder, 'ROOT', output)
    with pytest.raises(FileNotFoundError, match='capture-independent-acceptance-v1.json'):
        builder.build()
    assert list(output.iterdir()) == []


def test_transport_uses_isolated_training_directory() -> None:
    transport = operator.transport()
    assert transport.ROOT == STUDY / 'training-v1'
    assert transport.REMOTE_ROOT == PurePosixPath('/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/training-v1')
    assert str(transport.REMOTE_CODE).endswith('/training-v1/code-v1')


@pytest.mark.parametrize('missing', [False, True])
def test_preflight_requires_real_training_helpers(missing: bool) -> None:
    helpers = ['continuation_scoring', 'mesh_architectures', 'mesh_rendering',
               'resource_guard', 'roster_runtime', 'transfer_runtime', 'mesh_adapter',
               'selected_layer_training', 'objective_switch', 'train_core', 'fit_probe']
    receipt = {'config_sha256': 'config', 'cpu_validation_passed': True,
               'torch_imported': True, 'cuda_initialized': False,
               'imported_helpers': sorted(helpers[:-1] if missing else helpers)}
    versions = {'torch': '2.7.0', 'transformers': '4.57.3', 'tokenizers': '0.22.2',
                'jinja2': '3.1.6', 'MarkupSafe': '2.0.1'}
    transport = SimpleNamespace(
        REMOTE_PYTHON='/approved/runtime/bin/python',
        _remote_command=lambda *_a, **_k: SimpleNamespace(stdout=json.dumps(receipt)),
        _remote_python=lambda *_a, **_k: SimpleNamespace(stdout=json.dumps(versions)),
    )
    if missing:
        with pytest.raises(ValueError, match='preflight failed'):
            operator.cpu_preflight(transport, PurePosixPath('/approved/config.json'), 'config')
    else:
        result = operator.cpu_preflight(transport, PurePosixPath('/approved/config.json'), 'config')
        assert result['cuda_initialized'] is False
