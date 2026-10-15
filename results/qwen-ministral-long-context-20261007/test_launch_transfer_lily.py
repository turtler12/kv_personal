import fcntl
import json
import os
import subprocess
import sys
from unittest.mock import Mock

import pytest

import launch_transfer_lily as launcher


def test_remote_programs_and_worker_bootstrap_compile(tmp_path):
    for program in launcher.remote_sources():
        compile(program, '<remote>', 'exec')
    command = launcher.worker_command(tmp_path, tmp_path / 'attempt')
    compile(command[3], '<worker>', 'exec')
    assert command[4:] == ['native-smoke', '--root', str(tmp_path), '--output',
                           str(tmp_path / 'attempt/result'), '--seed', '20261016',
                           '--chunk-size', '512']
    assert launcher.SOURCE in command[3]


def test_gpu_admission_refuses_busy_or_changed_devices():
    inventory = '\n'.join(f'{i}, {uuid}' for i, uuid in enumerate(launcher.UUIDS))
    query = Mock(side_effect=[inventory, launcher.UUIDS[0] + ', 12345'])
    with pytest.raises(RuntimeError, match='compute processes'):
        launcher.verify_empty_gpus(query)
    with pytest.raises(RuntimeError, match='identity mismatch'):
        launcher.verify_empty_gpus(Mock(return_value='0, unrelated'))
    assert launcher.verify_empty_gpus(Mock(side_effect=[inventory, '']))['compute_processes'] == []


def test_held_lock_refuses_and_closes_partial_acquisition(tmp_path):
    paths = [tmp_path / str(index) for index in range(4)]
    for path in paths:
        path.touch()
    held = os.open(paths[2], os.O_RDWR)
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        with pytest.raises(BlockingIOError):
            launcher.acquire_locks(paths)
        earlier = launcher.acquire_locks(paths[:2])
        for fd in earlier:
            os.close(fd)
    finally:
        os.close(held)


def test_missing_or_symlink_lock_is_not_created(tmp_path):
    with pytest.raises(FileNotFoundError):
        launcher.acquire_locks([tmp_path / 'missing'])
    assert not (tmp_path / 'missing').exists()
    (tmp_path / 'real').touch()
    (tmp_path / 'link').symlink_to(tmp_path / 'real')
    with pytest.raises(OSError):
        launcher.acquire_locks([tmp_path / 'link'])


def test_deployment_manifest_mismatch_refuses_before_gpu(tmp_path, monkeypatch):
    bundle = tmp_path / 'src-v004'
    bundle.mkdir()
    (bundle / 'deployment.json').write_text(json.dumps({'version': 'src-v004', 'files': {}}))
    (tmp_path / 'src-v004-lily-deployment-receipt.json').write_text('{}')
    gpu = Mock()
    monkeypatch.setattr(launcher, 'verify_empty_gpus', gpu)
    with pytest.raises(RuntimeError, match='manifest'):
        launcher.admit(tmp_path, 'native-v004-lily-test', '')
    gpu.assert_not_called()
    status = json.loads((tmp_path / 'runs/native-v004-lily-test/launch-receipt.json').read_text())
    assert status['stage'] == 'admission-failed'
    assert 'manifest' in status['error']


def test_busy_gpu_admission_preserves_failure_and_releases_locks(tmp_path, monkeypatch):
    lock = tmp_path / 'test.lock'
    lock.touch()
    acquired = launcher.acquire_locks([lock])
    monkeypatch.setattr(launcher, 'verify_deployment', lambda root: None)
    monkeypatch.setattr(launcher, 'acquire_locks', lambda paths: acquired)
    monkeypatch.setattr(launcher, 'verify_empty_gpus', Mock(side_effect=RuntimeError('busy')))
    popen = Mock()
    monkeypatch.setattr(launcher.subprocess, 'Popen', popen)
    with pytest.raises(RuntimeError, match='busy'):
        launcher.admit(tmp_path, 'native-v004-lily-test', '')
    popen.assert_not_called()
    with pytest.raises(OSError):
        os.fstat(acquired[0])


def test_parent_close_keeps_inherited_lock_held(tmp_path):
    lock = tmp_path / 'test.lock'
    lock.touch()
    descriptors = launcher.acquire_locks([lock])
    worker = subprocess.Popen([sys.executable, '-c',
                               "import sys; print('ready',flush=True); sys.stdin.read()"],
                              pass_fds=tuple(descriptors), stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True)
    try:
        assert worker.stdout.readline().strip() == 'ready'
        os.close(descriptors[0])
        with pytest.raises(BlockingIOError):
            launcher.acquire_locks([lock])
    finally:
        worker.communicate(timeout=5)
    released = launcher.acquire_locks([lock])
    os.close(released[0])


def test_supervisor_passes_all_locks_to_worker_and_retains_exit_code(tmp_path, monkeypatch):
    paths = [tmp_path / str(i) for i in range(4)]
    for path in paths:
        path.touch()
    descriptors = launcher.acquire_locks(paths)
    worker = Mock(pid=77)
    worker.wait.return_value = 9
    popen = Mock(return_value=worker)
    monkeypatch.setattr(launcher.subprocess, 'Popen', popen)
    launcher.supervise(tmp_path, tmp_path, descriptors, ['python', 'worker'])
    assert popen.call_args.kwargs['pass_fds'] == tuple(descriptors)
    assert popen.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'] == '0,1'
    status = json.loads((tmp_path / 'supervisor-status.json').read_text())
    assert status['stage'] == 'failed'
    assert status['returncode'] == 9
    for fd in descriptors:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_existing_intent_blocks_ssh(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, '__file__', str(tmp_path / 'launcher.py'))
    (tmp_path / 'launch-transfer-lily-intent.json').write_text('{}')
    run = Mock()
    monkeypatch.setattr(launcher.subprocess, 'run', run)
    with pytest.raises(FileExistsError):
        launcher.main()
    run.assert_not_called()


def test_admission_passes_four_locks_to_detached_supervisor(tmp_path, monkeypatch):
    paths = [tmp_path / str(i) for i in range(4)]
    for path in paths:
        path.touch()
    descriptors = launcher.acquire_locks(paths)
    monkeypatch.setattr(launcher, 'verify_deployment', lambda root: None)
    monkeypatch.setattr(launcher, 'acquire_locks', lambda paths: descriptors)
    monkeypatch.setattr(launcher, 'verify_empty_gpus', lambda: {'compute_processes': []})
    popen = Mock(return_value=Mock(pid=88))
    monkeypatch.setattr(launcher.subprocess, 'Popen', popen)
    receipt = launcher.admit(tmp_path, 'native-v004-lily-test', 'supervisor')
    assert popen.call_args.kwargs['start_new_session'] is True
    assert popen.call_args.kwargs['pass_fds'] == tuple(descriptors)
    assert receipt['stage'] == 'supervisor-started'
    assert receipt['supervisor_pid'] == 88
    assert receipt['worker_command'][-4:] == ['--seed', '20261016', '--chunk-size', '512']
    assert not (tmp_path / 'runs/native-v004-lily-test/result').exists()
    for fd in descriptors:
        with pytest.raises(OSError):
            os.fstat(fd)
