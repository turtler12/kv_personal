from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import weakref

import pytest


HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = load('native_driver_tested', HERE / 'native_driver.py')
REPAIR = load('native_driver_cleanup_tested', HERE.parent / 'learned-source-layer-routing-v1/routing_driver.py')


def binding(path):
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': D.sha(path)}


def test_physical_bindings_reject_changes_and_symlinks(tmp_path):
    path = tmp_path / 'data.json'
    path.write_text('{}')
    record = binding(path)
    assert D.check(record) == path
    path.write_text('[]')
    with pytest.raises(ValueError, match='binding changed'):
        D.check(record)
    link = tmp_path / 'link.json'
    link.symlink_to(path)
    with pytest.raises(ValueError, match='binding changed'):
        D.check({**binding(path), 'path': str(link)})


def make_protocol(tmp_path):
    generic = tmp_path / 'generic.json'
    generic.write_text('{}')
    prepare = tmp_path / 'prepare.py'
    prepare.write_text('def validate_payload(payload):\n    assert payload == {}\n')
    code = {name: binding(generic) for name in D.CODE_KEYS}
    code['study_driver'] = binding(HERE / 'native_driver.py')
    code['prepare'] = binding(prepare)
    protocol = {
        'schema': D.SCHEMA, 'output': str(D.ROOT / 'run-v1'),
        'seed': 2026093002, 'timeout_seconds': 1800,
        'case_count': 72, 'direction_count': 144, 'maximum_forwards': 1296,
        'quality_certified': False, 'promotion_allowed': False,
        'training_allowed': False, 'resource_limits': D.LIMITS,
        'code': code, 'inputs': {'calibration': binding(generic), 'plan': binding(generic)},
        'base': {name: binding(generic) for name in ('plan', 'driver', 'review')},
    }
    path = tmp_path / 'protocol.json'
    path.write_text(json.dumps(protocol))
    return protocol, path


@pytest.mark.parametrize('field,value', [
    ('training_allowed', True), ('quality_certified', True), ('promotion_allowed', True),
    ('direction_count', 142), ('maximum_forwards', 1300), ('timeout_seconds', 3600),
])
def test_calibration_cannot_expand_into_training_or_change_inventory(tmp_path, field, value):
    protocol, path = make_protocol(tmp_path)
    assert D.validate(path)[0] == protocol
    protocol[field] = value
    path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match='scope changed'):
        D.validate(path)


def test_review_must_bind_exact_native_protocol(tmp_path):
    _protocol, path = make_protocol(tmp_path)
    review = tmp_path / 'review.json'
    value = {'verdict': 'APPROVE_NATIVE_CALIBRATION_EXECUTION',
             'protocol_sha256': D.sha(path), 'quality_certified': False}
    review.write_text(json.dumps(value))
    D.validate(path, review)
    value['verdict'] = 'APPROVE_TRAINING_EXECUTION'
    review.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='review changed'):
        D.validate(path, review)


def test_exception_frames_release_before_final_cleanup(tmp_path, monkeypatch):
    protocol, path = make_protocol(tmp_path)
    output = tmp_path / 'run-v1'
    protocol['output'] = str(output)
    monkeypatch.setattr(D, 'ROOT', tmp_path)
    monkeypatch.setattr(D, 'validate', lambda *_args: (protocol, {}, object()))
    monkeypatch.setattr(D, 'check', lambda record: Path(record['path']))
    monkeypatch.setattr(D, 'active_plan', lambda *_args: {})
    monkeypatch.setattr(D.shutil, 'disk_usage', lambda _path: SimpleNamespace(free=1 << 40))
    lock = SimpleNamespace(close=lambda: None)
    original = SimpleNamespace(_acquire_lock=lambda _plan: lock)
    refs = []

    class Allocation:
        pass

    def fail(*_args):
        allocation = Allocation()
        refs.append(weakref.ref(allocation))
        raise ValueError('native measurement failed')

    def cleanup(*_args, **_kwargs):
        assert refs[0]() is None
        return {'allocated_after_cublas_clear': 0, 'reserved_after_cleanup': 0}

    device = SimpleNamespace(admission=lambda *_args, **_kwargs: {}, cleanup=cleanup)
    context = SimpleNamespace(context=lambda _protocol: (None, {}, original, device))
    repair = SimpleNamespace(validate_runtime_stage_binding=lambda *_args: None,
                             clear_exception_frames=REPAIR.clear_exception_frames)
    monkeypatch.setattr(D, 'load', lambda name, _path: context if name == 'native_base_context' else repair)
    monkeypatch.setattr(D, 'execute', fail)
    monkeypatch.setattr(sys, 'argv', ['native_driver', '--protocol', str(path), '--review', str(path)])
    with pytest.raises(ValueError, match='native measurement failed'):
        D.main()
    failure = json.loads((output / 'FAILED.json').read_text())
    assert failure['type'] == 'ValueError'
    assert 'in fail' in failure['primary_traceback']
    assert failure['cleanup_failure'] is None
    assert not (output / 'DONE.json').exists()


def test_active_plan_is_native_only_and_canonical(tmp_path):
    protocol, path = make_protocol(tmp_path)
    base = {'bindings': {}, 'training_allowed': True, 'plan_sha256': 'old'}
    active = D.active_plan(protocol, base, path)
    assert base['training_allowed'] is True and base['bindings'] == {}
    assert active['training_allowed'] is False and active['native_calibration_only'] is True
    claimed = active.pop('plan_sha256')
    assert D.canonical(active) == claimed
