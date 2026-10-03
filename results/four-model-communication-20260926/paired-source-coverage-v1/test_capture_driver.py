from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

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
    selection_body = {'schema': 'paired-source-coverage-selection/v1',
                      'broad_case_ids': ['broad'], 'repetition_case_ids': ['broad']}
    selection_value = {**selection_body, 'selection_sha256': driver.canonical_sha(selection_body)}
    schedules_body = {'schema': 'paired-source-coverage-schedules/v1',
                      'broad': ['broad'], 'repetition': ['broad']}
    schedules_value = {**schedules_body, 'schedules_sha256': driver.canonical_sha(schedules_body)}
    selection = tmp_path / 'selection.json'
    schedules = tmp_path / 'schedules.json'
    selection.write_text(json.dumps(selection_value))
    schedules.write_text(json.dumps(schedules_value))
    prepared = tmp_path / 'prepared.json'
    prepared_body = {'schema': 'paired-source-coverage-prepared/v1',
        'bindings': {name: record for name in ('pair_prepare', 'pair_capture')},
        'selection': {'broad_case_ids': ['broad'], 'repetition_case_ids': ['broad']},
        'schedules': {'broad': ['broad'], 'repetition': ['broad']}}
    prepared.write_text(json.dumps({**prepared_body,
        'prepared_sha256': driver.canonical_sha(prepared_body)}))
    p = {'schema': driver.SCHEMA, 'quality_certified': False, 'training_allowed': False,
         'capture_count': 58, 'case_count': 29, 'raw_content_bytes': 8_977_121_280,
         'capture_storage_budget': driver.CAPTURE_STORAGE_BUDGET,
         'output': str(driver.ROOT / 'capture-v1'),
         'timeout_seconds': 1800, 'code': {name: record for name in
         ('capture_driver', 'pair_prepare', 'pair_capture', 'launch')},
         'inputs': {'prepared': {'path': str(prepared)},
                    'selection': {'path': str(selection)}, 'schedules': {'path': str(schedules)}},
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


def test_capture_storage_admission_exact_boundary_and_insufficient_free(
        tmp_path, driver, monkeypatch):
    required = driver.CAPTURE_STORAGE_BUDGET['phase_peak_bytes']
    protocol = {'capture_storage_budget': dict(driver.CAPTURE_STORAGE_BUDGET)}
    monkeypatch.setattr(driver.shutil, 'disk_usage', lambda _path: SimpleNamespace(free=required))
    admitted = driver.storage_admission(protocol, tmp_path / 'capture-v1')
    assert admitted == {
        'disk_free_bytes': required,
        'required_free_bytes': required,
        'budget': driver.CAPTURE_STORAGE_BUDGET,
        'serialization_metadata_journal_reserve_measured': False,
    }
    monkeypatch.setattr(driver.shutil, 'disk_usage', lambda _path: SimpleNamespace(free=required - 1))
    with pytest.raises(RuntimeError, match=f'free={required - 1} required={required}'):
        driver.storage_admission(protocol, tmp_path / 'capture-v1')


def test_capture_storage_budget_rejects_component_or_total_drift(tmp_path, driver):
    changed = dict(driver.CAPTURE_STORAGE_BUDGET)
    changed['serialization_metadata_journal_reserve_bytes'] += 1
    with pytest.raises(ValueError, match='budget changed'):
        driver.storage_admission({'capture_storage_budget': changed}, tmp_path / 'capture-v1')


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
        'output': str(output), 'timeout_seconds': 1800}))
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
