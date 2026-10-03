from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture
def driver():
    return module('test_pair_capture_driver', HERE / 'capture_driver.py')


def test_import_does_not_import_torch_or_initialize_gpu():
    code = ('import runpy,sys; runpy.run_path(' + repr(str(HERE / 'capture_driver.py'))
            + '); assert "torch" not in sys.modules')
    subprocess.run([sys.executable, '-c', code], check=True)


def test_binding_detects_tampering_and_size_changes(tmp_path, driver):
    path = tmp_path / 'input'
    path.write_bytes(b'abc')
    binding = {'path': str(path), 'sha256': driver.sha(path), 'bytes': 3}
    assert driver.check(binding) == path
    with pytest.raises(ValueError, match='size changed'):
        driver.check({**binding, 'bytes': 4})
    path.write_bytes(b'abd')
    with pytest.raises(ValueError, match='input changed'):
        driver.check(binding)


def test_scope_and_review_fail_closed(tmp_path, driver, monkeypatch):
    record = {'path': str(HERE / 'capture_driver.py'), 'sha256': 'x', 'bytes': 1}
    prepared = tmp_path / 'prepared.json'
    prepared.write_text(json.dumps({'bindings': {name: record for name in ('pair_prepare', 'pair_capture')}}))
    p = {'schema': driver.SCHEMA, 'quality_certified': False, 'training_allowed': False,
         'capture_count': 32, 'case_count': 16, 'output': str(driver.ROOT / 'capture-v1'),
         'timeout_seconds': 1200, 'code': {name: record for name in
         ('capture_driver', 'pair_prepare', 'pair_capture', 'launch')},
         'inputs': {'prepared': {'path': str(prepared)}},
         'base': {'plan': {'sha256': '094a4a5d36037afbabcef4d821f6899c39dde99da5943c3ee66cfd576c19fdda'}},
         'prepared_bindings': {name: record for name in ('pair_prepare', 'pair_capture')}}
    path = tmp_path / 'protocol.json'
    path.write_text(json.dumps(p))
    monkeypatch.setattr(driver, 'check', lambda value: Path(value.get('path', '.')))
    assert driver.validate(path) == p
    review = tmp_path / 'review.json'
    review.write_text(json.dumps({'verdict': 'APPROVE_CAPTURE_EXECUTION',
        'protocol_sha256': driver.sha(path), 'quality_certified': False}))
    assert driver.validate(path, review) == p
    p['training_allowed'] = True
    path.write_text(json.dumps(p))
    with pytest.raises(ValueError, match='scope changed'):
        driver.validate(path, review)


def test_evidence_cannot_replace_existing_file(tmp_path, driver):
    path = tmp_path / 'DONE.json'
    driver.write(path, {'a': 1})
    with pytest.raises(FileExistsError):
        driver.write(path, {'a': 2})
    assert json.loads(path.read_text()) == {'a': 1}


def test_timeout_signals_only_owned_session(monkeypatch):
    launcher = module('test_pair_launcher', HERE / 'launch.py')
    signals = []
    monkeypatch.setattr(launcher.os, 'killpg', lambda pid, sig: signals.append((pid, sig)))

    class Process:
        pid = 1234
        waits = 0

        def poll(self):
            return None

        def wait(self, timeout):
            self.waits += 1
            if self.waits == 1:
                raise subprocess.TimeoutExpired('owned', timeout)
            return -9

    process = Process()
    launcher.terminate(process)
    assert signals == [(1234, launcher.signal.SIGTERM), (1234, launcher.signal.SIGKILL)]
    assert process.waits == 2


def test_nonzero_child_is_monitor_failure(tmp_path, monkeypatch):
    launcher = module('test_pair_launcher_exit', HERE / 'launch.py')
    protocol = tmp_path / 'protocol.json'
    output = tmp_path / 'capture-v1'
    protocol.write_text(json.dumps({'code': {
        'launch': {'sha256': launcher.sha(HERE / 'launch.py')},
        'capture_driver': {'path': 'bound-driver.py'}},
        'output': str(output), 'timeout_seconds': 1200}))
    review = tmp_path / 'review.json'
    review.write_text(json.dumps({'protocol_sha256': launcher.sha(protocol),
                                 'verdict': 'APPROVE_CAPTURE_EXECUTION'}))
    monkeypatch.setattr(sys, 'argv', ['launch.py', '--monitor', '--protocol', str(protocol),
        '--review', str(review), '--protocol-sha256', launcher.sha(protocol),
        '--review-sha256', launcher.sha(review)])

    class Process:
        pid = 1234
        returncode = 3

        def wait(self, timeout):
            return 3

        def poll(self):
            return 3

    monkeypatch.setattr(launcher.subprocess, 'Popen', lambda *args, **kwargs: Process())
    with pytest.raises(subprocess.CalledProcessError):
        launcher.main()
    exited = json.loads(output.with_suffix('.exit.json').read_text())
    assert exited['returncode'] == 3
    assert exited['error']['type'] == 'CalledProcessError'
    assert exited['driver_running'] is False
