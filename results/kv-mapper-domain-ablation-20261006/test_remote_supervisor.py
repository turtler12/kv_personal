"""Exercise real child lifecycle with fake hardware discovery."""
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    path = Path(__file__).with_name('remote_supervisor.py')
    spec = importlib.util.spec_from_file_location('domain_supervisor', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path / 'remote'
    (root / 'repo').mkdir(parents=True)
    (root / '.venv/bin').mkdir(parents=True)
    (root / '.venv/bin/python').symlink_to(sys.executable)
    locks = tmp_path / 'locks'
    locks.mkdir()
    module.ROOT = root
    module.LOCK_ROOT = locks
    monkeypatch.setattr(module.subprocess, 'check_output', lambda command, **kw:
        '' if '--query-compute-apps=gpu_uuid,pid' in command else '0, NVIDIA H100, 0\n1, NVIDIA H100, 0\n')
    return module, root, locks


def configure(module, root, monkeypatch, commands):
    queue = root / 'queue.json'
    raw = json.dumps({'id': 'test', 'commands': commands}).encode()
    queue.write_bytes(raw)
    monkeypatch.setattr(sys, 'argv', ['supervisor', '--queue', str(queue), '--sha256', hashlib.sha256(raw).hexdigest()])


def test_success_retains_exit_evidence(runtime, monkeypatch):
    module, root, _ = runtime
    configure(module, root, monkeypatch, [{'argv': [str(root / '.venv/bin/python'), '-c', 'print("ran")']}])
    module.main()
    assert json.loads((root / 'jobs/test/status.json').read_text())['phase'] == 'complete'
    assert (root / 'jobs/test/00.log').read_text().strip() == 'ran'


def test_failure_stops_remaining_queue(runtime, monkeypatch):
    module, root, _ = runtime
    python = str(root / '.venv/bin/python')
    configure(module, root, monkeypatch, [{'argv': [python, '-c', 'raise SystemExit(7)']}, {'argv': [python, '-c', 'print("should not run")']}])
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 7
    assert not (root / 'jobs/test/01.log').exists()


def test_timeout_terminates_child_and_records_failure(runtime, monkeypatch):
    module, root, _ = runtime
    configure(module, root, monkeypatch, [{'argv': [str(root / '.venv/bin/python'), '-c', 'import time;time.sleep(120)'], 'timeout_seconds': 0.1}])
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 124
    receipt = json.loads((root / 'jobs/test/00.exit.json').read_text())
    assert receipt['timed_out'] and receipt['exit_code'] == 124


def test_busy_lease_does_not_consume_run_id(runtime, monkeypatch):
    module, root, locks = runtime
    configure(module, root, monkeypatch, [{'argv': [str(root / '.venv/bin/python'), '-c', 'print(1)']}])
    with (locks / 'onetriangle-gpu-0.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            module.main()
    assert not (root / 'jobs/test').exists()
