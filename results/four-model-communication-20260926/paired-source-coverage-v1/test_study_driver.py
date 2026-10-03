from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

HERE = Path(__file__).parent


def load_driver():
    spec = importlib.util.spec_from_file_location('test_pair_study', HERE / 'study_driver.py')
    assert spec is not None and spec.loader is not None
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_execute_uses_bound_pair_modules_and_active_training_protocol(tmp_path, monkeypatch):
    driver = load_driver()
    observed = {}
    prepare = SimpleNamespace(validate_prepared=lambda *a, **k: {'prepared_sha256': 'prepared'})
    pair_train, pair_capture, cache = object(), object(), object()

    def stage(output, plan, core, device, pilot, prepared, manifest, checkpoint, arm):
        observed.update(plan=plan, core=core, checkpoint=checkpoint, arm=arm)
        return {'quality_certified': False}

    def load(name, _path):
        value = {'pair_prepare': prepare, 'pair_train': pair_train, 'pair_capture': pair_capture,
                 'pair_training_stage': SimpleNamespace(run_training_stage=stage)}.get(name, object())
        monkeypatch.setitem(sys.modules, name, value)
        return value

    monkeypatch.setattr(driver, 'load', load)
    monkeypatch.setattr(driver, 'check', lambda value: Path(value['path']))
    monkeypatch.setitem(sys.modules, 'runtime_cache', cache)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(set_num_threads=lambda n: None, manual_seed=lambda n: None))
    parent = {'path': '/parent.pt', 'sha256': 'parent', 'bytes': 123}
    protocol = {'path': '/new-training-protocol.json', 'sha256': 'new-training', 'bytes': 456}
    p = {'arm': 'broad', 'protocol_sha256': 'new-training', 'protocol_binding': protocol,
         'code': {name: {'path': name} for name in
                  ('pair_prepare', 'pair_capture', 'pair_train', 'pair_training_stage', 'pilot_runtime')},
         'inputs': {'parent_checkpoint': parent, 'prepared': {'path': '/prepared'},
                    'capture_manifest': {'path': '/manifest'}}}
    old = {'plan_sha256': 'old', 'bindings': {'protocol': {'path': '/old-protocol'},
                                           'runtime_stages.py': {'path': '/stages.py'}}}
    original = SimpleNamespace(load_frozen_core=lambda _: {'mesh_campaign': 'campaign'},
                               load_bound_helpers=lambda _: {})
    boundary = SimpleNamespace(write=lambda path, value: path.write_text(json.dumps(value)))
    device = SimpleNamespace(configure_torch=lambda _: None)
    driver.execute(p, old, original, device, boundary, tmp_path)
    assert observed['core']['pair_train'] is pair_train
    assert observed['core']['pair_capture'] is pair_capture
    assert observed['core']['runtime_cache'] is cache
    assert observed['plan']['bindings']['protocol'] == protocol
    assert observed['plan']['bindings']['checkpoint'] == parent
    assert observed['plan']['paired_source_training']['updates'] == 116
    assert old['bindings']['protocol']['path'] == '/old-protocol'
    body = {key: value for key, value in observed['plan'].items() if key != 'plan_sha256'}
    assert observed['plan']['plan_sha256'] == hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def test_live_source_process_prevents_training(monkeypatch):
    driver = load_driver()
    monkeypatch.setattr(driver.os, 'kill', lambda pid, signal: None)
    with pytest.raises(ValueError, match='still active'):
        driver.dead(100)
    with pytest.raises(ValueError, match='invalid'):
        driver.dead(1)
