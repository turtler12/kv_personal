"""Failure-path checks for immutable source deployment and the shared lock."""
from __future__ import annotations

import base64
import fcntl
import importlib.util
import json
import os
from pathlib import Path

import pytest


def load(name):
    path = Path(__file__).with_name(name + '.py')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def operations(tmp_path, monkeypatch):
    module = load('operate_context_extension_v1')
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    return module


def test_source_payload_is_exact_and_changed_file_refuses(operations, tmp_path, monkeypatch):
    m = operations
    monkeypatch.setattr(m, 'HERE', tmp_path)
    for name in m.FILES:
        (tmp_path / name).write_text('pass\n')
    manifest = tmp_path / 'deployment-manifest-context-extension-v1.json'
    manifest.write_text(json.dumps({'version': m.SOURCE,
                                  'files': {name: m.sha(tmp_path / name) for name in m.FILES}}))
    monkeypatch.setattr(m, 'MANIFEST_SHA256', m.sha(manifest))
    payload = m.build_payload('deploy')
    assert set(payload['files']) == m.FILES
    assert all(base64.b64decode(raw) == b'pass\n' for raw in payload['files'].values())
    (tmp_path / next(iter(m.FILES))).write_text('raise RuntimeError\n')
    with pytest.raises(ValueError, match='local source changed'):
        m.build_payload('launch')


def test_unresolved_manifest_fails_closed(operations, monkeypatch):
    monkeypatch.setattr(operations, 'MANIFEST_SHA256', None)
    with pytest.raises(RuntimeError, match='manifest pin unresolved'):
        operations.build_payload('launch')


def test_no_symlink_or_parent_escape(operations, tmp_path):
    outside = tmp_path.parent / (tmp_path.name + '-outside')
    outside.mkdir()
    (tmp_path / 'alias').symlink_to(outside, target_is_directory=True)
    for name in ('../other', '/etc/passwd', 'alias/secret.json'):
        with pytest.raises(ValueError, match='unsafe'):
            operations.safe(name)


def test_write_new_preserves_existing_receipt(operations, tmp_path):
    path = tmp_path / 'receipt.json'
    operations.write_new(path, {'old': True})
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        operations.write_new(path, {'old': False})
    assert path.read_bytes() == before


def test_retrieval_allows_exact_outputs_but_refuses_private_inputs():
    m = load('retrieve_context_extension_v1')
    m.safe_projection({'generated_ids': [12, 23], 'gold': 'blue',
                       'case_projection': [{'source_token_hash': 'a' * 64}]})
    for value in ({'nested': [{'prefix': 'private context'}]}, {'input_ids': [1]},
                  {'answer': '<|im_start|>user'}):
        with pytest.raises(ValueError, match='private'):
            m.safe_projection(value)
    assert len(m.ALLOWLIST) == len(set(m.ALLOWLIST))
    assert not any(name.endswith('cases.json') or name.endswith('.log') for name in m.ALLOWLIST)


def test_rendered_remote_contains_only_operation(operations, monkeypatch):
    monkeypatch.setattr(operations, 'MANIFEST_SHA256', 'a' * 64)
    script = operations.render_remote({'phase': 'launch'})
    compile(script, 'test', 'exec')
    assert 'ssh_transport' not in script
    assert "'CUDA_VISIBLE_DEVICES': '0,1,2,3'" in script
    assert 'start_new_session=True, pass_fds=(lock.fileno(),)' in script


def test_supervisor_lock_rejects_unheld_descriptor(tmp_path, monkeypatch):
    m = load('supervise_context_extension_v1')
    lock_path = tmp_path / 'h100-campaign.lock'
    lock_path.touch()
    original_fstat = os.fstat
    original_stat = Path.stat
    inode = lock_path.stat().st_ino

    class LockStat:
        st_dev = lock_path.stat().st_dev
        st_ino = 26062851

    monkeypatch.setattr(m, 'ROOT', tmp_path)
    monkeypatch.setattr(m, 'sha', lambda p: m.MACHINE_SHA)
    monkeypatch.setattr(os, 'fstat', lambda fd: LockStat() if original_fstat(fd).st_ino == inode
                        else original_fstat(fd))
    monkeypatch.setattr(Path, 'stat', lambda p, **kw: LockStat() if p == lock_path
                        else original_stat(p, **kw))
    with lock_path.open('a+') as held:
        monkeypatch.setenv(m.LOCK_ENV, str(held.fileno()))
        with pytest.raises(RuntimeError, match='not held'):
            m.verify_lock()
        fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert m.verify_lock() == held.fileno()
