"""Evaluation must reuse accepted endpoints and remain isolated from training."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest

STUDY = Path(__file__).resolve().parent


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = load('evaluation_builder_test', STUDY / 'build_evaluation_bundle.py')
operator = load('evaluation_operator_test', STUDY / 'operate_evaluation.py')


def test_missing_training_acceptance_creates_no_evaluation_artifacts(tmp_path, monkeypatch):
    training = tmp_path / 'training-v1'
    output = tmp_path / 'evaluation-v1'
    training.mkdir()
    output.mkdir()
    monkeypatch.setattr(builder, 'TRAIN', training)
    monkeypatch.setattr(builder, 'ROOT', output)
    with pytest.raises(FileNotFoundError, match='training-independent-acceptance-v1.json'):
        builder.build()
    assert list(output.iterdir()) == []


def test_transport_uses_isolated_evaluation_directory():
    transport = operator.transport()
    assert transport.ROOT == STUDY / 'evaluation-v1'
    assert transport.REMOTE_ROOT == PurePosixPath('/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/evaluation-v1')
    assert str(transport.REMOTE_CODE).endswith('/evaluation-v1/code-v1')


@pytest.mark.parametrize('missing', [False, True])
def test_preflight_requires_real_evaluation_helpers(missing):
    helpers = ['resource_guard', 'roster_runtime', 'mesh_architectures', 'mesh_rendering',
               'continuation_scoring', 'mesh_adapter', 'transfer_controls', 'transfer_runtime',
               'selected_layer_training', 'fit_probe']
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
        assert operator.cpu_preflight(transport, PurePosixPath('/approved/config.json'), 'config')['cuda_initialized'] is False


def accepted_training():
    flags = copy.deepcopy(builder.FLAGS)
    result_binding = {'path': '/local/result.json', 'bytes': 123, 'sha256': 'r' * 64}
    physical_binding = {'path': '/local/physical.json', 'bytes': 456, 'sha256': 'p' * 64}
    acceptance = {'schema': 'olmo-granite-route-training-independent-acceptance/v1',
                  'verdict': 'ACCEPT_VALID_ROUTE_TRAINING_PHASE', 'approved': True,
                  'config_sha256': 'config', 'result': result_binding,
                  'physical_closure': physical_binding, **flags}
    config = {'training': {'updates': 2048, 'epochs': 1, 'cases': 2048,
                           'objective': 'pure_kl', 'scored_tokens': 64}}
    result = {'schema': 'olmo-granite-route-training-result/v1', 'config_sha256': 'config',
              'updates': 2048, 'evaluation_performed': False, 'training_performed': True,
              'endpoint_frozen': {'path': '/remote/freeze.json'}, **flags}
    physical = {'schema': 'olmo-granite-route-training-physical-closure/v1',
                'verdict': 'PASS_ROUTE_TRAINING_PHYSICAL_CLOSURE',
                'config': {'sha256': 'config'}, 'result': result_binding,
                'prehash_metadata_validated': True, 'new_endpoint_files_rehashed': 1,
                'source_files_statted': 2048, 'strict_zero_cleanup': True, **flags}
    return [acceptance, config, 'config', result, result_binding, physical, physical_binding]


def test_accepted_fixed_training_can_advance_to_builder():
    builder.validate_training_acceptance(*accepted_training())


@pytest.mark.parametrize(('index', 'key', 'value'), [
    (0, 'approved', False), (0, 'config_sha256', 'different'),
    (3, 'updates', 64), (3, 'evaluation_performed', True),
    (3, 'endpoint_frozen', None), (3, 'quality_certified', True),
    (5, 'new_endpoint_files_rehashed', 0), (5, 'source_files_statted', 64),
    (5, 'strict_zero_cleanup', False),
])
def test_incomplete_or_changed_training_cannot_advance(index, key, value):
    args = accepted_training()
    args[index][key] = value
    with pytest.raises(ValueError):
        builder.validate_training_acceptance(*args)
