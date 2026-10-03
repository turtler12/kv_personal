from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('tested_roster_driver', HERE / 'roster_driver.py')
assert SPEC and SPEC.loader
D = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(D)


def protocol_fixture(tmp_path, monkeypatch):
    generic = tmp_path / 'file.json'
    generic.write_text('{}')
    prepare = tmp_path / 'prepare.py'
    prepare.write_text('def validate_payload(payload):\n    assert payload == {}\n')
    code = {key: D.binding(generic) for key in D.CODE_KEYS}
    code['driver'] = D.binding(HERE / 'roster_driver.py')
    code['prepare'] = D.binding(prepare)
    worker = D.WORKERS['gh200']
    protocol = {
        'schema': D.SCHEMA, 'worker_id': 'gh200', 'assigned_aliases': worker['aliases'],
        'models': ['granite', 'olmo2', 'phi3', 'qwen3'], 'seed': 2026093003,
        'checkpoint_load_dtype': 'float16', 'execution_dtype': 'float32', 'attention': 'eager',
        'maximum_prefix_tokens': 1536, 'maximum_total_tokens': 2048,
        'quality_certified': False, 'promotion_allowed': False, 'training_authorized': False,
        'runtime_versions': D.VERSIONS, 'output_root': str(D.ROOT / 'gh200'),
        'timeout_seconds': {'parity': 600, 'evaluation': 1800},
        'cuda': {'device': 'cuda:0', 'gpu_uuid': worker['uuid'],
                 'protected_pid': worker['protected_pid'], **D.LIMITS},
        'phases': {
            'parity': {'aliases': ['phi3'], 'cases': 4, 'directions': 8, 'maximum_forwards': 72},
            'evaluation': {'aliases': ['granite', 'olmo2', 'phi3', 'qwen3'],
                           'cases': 64, 'directions': 128, 'maximum_forwards': 1152},
        },
        'parity_gate': {'maximum_abs_nll_delta': 0.001, 'exact_generated_ids': True,
                        'exact_termination': True, 'exact_teacher_argmax': True},
        'lock': {'path': '/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock',
                 'device': 64769, 'inode': 19190451},
        'code': code, 'manifest': D.binding(generic), 'data': D.binding(generic),
        'plan': D.binding(generic), 'parity_comparator': D.binding(generic),
    }
    path = tmp_path / 'protocol.json'
    path.write_text(json.dumps(protocol))
    monkeypatch.setattr(D.importlib.metadata, 'version', lambda name: D.VERSIONS[name])
    return protocol, path


@pytest.mark.parametrize('key,value', [
    ('assigned_aliases', ['granite']), ('worker_id', 'unapproved'),
    ('execution_dtype', 'bfloat16'), ('training_authorized', True),
    ('quality_certified', True), ('maximum_prefix_tokens', 4096),
])
def test_host_scope_and_scientific_contract_are_closed(tmp_path, monkeypatch, key, value):
    protocol, path = protocol_fixture(tmp_path, monkeypatch)
    assert D.validate(path)[0] == protocol
    protocol[key] = value
    path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match='contract changed'):
        D.validate(path)


def test_runtime_version_drift_blocks_before_gpu(tmp_path, monkeypatch):
    _protocol, path = protocol_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(D.importlib.metadata, 'version', lambda _name: 'different')
    with pytest.raises(ValueError, match='package versions differ'):
        D.validate(path)


def test_cross_host_receipt_cannot_replace_local_parity_evidence(tmp_path, monkeypatch):
    protocol, path = protocol_fixture(tmp_path, monkeypatch)
    protocol['output_root'] = str(tmp_path)
    phase = tmp_path / 'parity-v1'
    (phase / 'phi3').mkdir(parents=True)
    result = phase / 'result.json'
    result.write_text('{}')
    measurements = phase / 'phi3/measurements.jsonl'
    measurements.write_text('{}\n')
    gate = {
        'schema': 'native-roster-cross-host-parity/v1', 'passed': True,
        'quality_certified': False, 'promotion_allowed': False, 'training_performed': False,
        'protocol_sha256s': [D.sha(path), 'other_protocol'],
        'manifest_sha256': protocol['manifest']['sha256'],
        'comparator_sha256': protocol['parity_comparator']['sha256'],
        'checks': {key: True for key in D.PARITY_CHECKS}, 'failed_checks': [],
        'details': {'all_checks_passed': True},
        'data_sha256': protocol['data']['sha256'], 'criteria': protocol['parity_gate'],
        'hosts': {'gh200': {'result_sha256': D.sha(result),
                            'measurements_sha256': D.sha(measurements), 'returncode': 0},
                  'h100': {}},
    }
    for host in gate['hosts'].values():
        host.update(returncode=0, strict_zero_cleanup=True, directions=8,
                    model_identity='phi@frozen', parameter_manifest_sha256='parameters')
    review = tmp_path / 'review.json'
    review.write_text(json.dumps({'protocol_sha256s': gate['protocol_sha256s']}))
    gate_path = tmp_path / 'gate.json'
    gate_path.write_text(json.dumps(gate))
    assert D.verify_parity(protocol, path, gate_path, review) == gate
    for key, replacement in (
        ('checks', {'complete_inventory': True}),
        ('failed_checks', ['identical_parameter_manifest']),
        ('promotion_allowed', True),
        ('comparator_sha256', 'unreviewed'),
        ('protocol_sha256s', [D.sha(path), 'unreviewed_protocol']),
    ):
        changed = {**gate, key: replacement}
        gate_path.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match='parity gate failed'):
            D.verify_parity(protocol, path, gate_path, review)
    other_hash = gate['hosts']['h100']['parameter_manifest_sha256']
    gate['hosts']['h100']['parameter_manifest_sha256'] = 'other_weights'
    gate_path.write_text(json.dumps(gate))
    with pytest.raises(ValueError, match='lineage or lifecycle'):
        D.verify_parity(protocol, path, gate_path, review)
    gate['hosts']['h100']['parameter_manifest_sha256'] = other_hash
    gate_path.write_text(json.dumps(gate))
    measurements.write_text('{"changed":true}\n')
    with pytest.raises(ValueError, match='local parity evidence'):
        D.verify_parity(protocol, path, gate_path, review)
    gate['passed'] = False
    gate_path.write_text(json.dumps(gate))
    with pytest.raises(ValueError, match='parity gate failed'):
        D.verify_parity(protocol, path, gate_path, review)


def test_resource_guard_preserves_unrelated_jobs_and_memory_reserve(tmp_path, monkeypatch):
    protocol, _path = protocol_fixture(tmp_path, monkeypatch)
    uuid = protocol['cuda']['gpu_uuid']
    apps = f'{uuid}, 25085, 25260\n{uuid}, {os.getpid()}, 1000\n'

    def query(command, **_kwargs):
        return f'{uuid}, 70000, 97871\n' if '--query-gpu' in command[1] else apps

    monkeypatch.setattr(D.subprocess, 'check_output', query)
    monkeypatch.setattr(D.shutil, 'disk_usage', lambda _root: SimpleNamespace(free=100 << 30))
    monkeypatch.setattr(D, 'host_memory', lambda: {'available_bytes': 128 << 30,
                                                  'process_rss_bytes': 1 << 30})
    assert D.resources(protocol, admission=True)['own_bytes'] == 1000 << 20
    apps += f'{uuid}, 999999, 10\n'
    with pytest.raises(ValueError, match='unexpected GPU job'):
        D.resources(protocol, admission=True)
    apps = f'{uuid}, {os.getpid()}, 60000\n'
    with pytest.raises(ValueError, match='memory ceiling'):
        D.resources(protocol, admission=False)
    monkeypatch.setattr(D, 'host_memory', lambda: {'available_bytes': 128 << 30,
                                                  'process_rss_bytes': 65 << 30})
    with pytest.raises(ValueError, match='RSS ceiling'):
        D.resources(protocol, admission=False)
    monkeypatch.setattr(D, 'host_memory', lambda: {'available_bytes': 32 << 30,
                                                  'process_rss_bytes': 1 << 30})
    with pytest.raises(ValueError, match='host memory admission'):
        D.resources(protocol, admission=True)


def test_parity_barrier_precedes_model_load(tmp_path, monkeypatch):
    protocol, path = protocol_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(D, 'validate', lambda *_args: (protocol, {}))
    monkeypatch.setattr(D.sys, 'argv', ['driver', '--protocol', str(path), '--review', str(path),
                                      '--phase', 'evaluation'])
    with pytest.raises(SystemExit):
        D.main()
