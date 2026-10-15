import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location('gradient_operator', HERE / 'operate_gradient_lily.py')
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)
base = op.import_file(HERE.parent / 'launch_transfer_lily.py', 'original_admission')


def test_original_lock_exclusion_and_release(tmp_path):
    paths = [tmp_path / str(i) for i in range(4)]
    for path in paths:
        path.touch()
    fds = base.acquire_locks(paths)
    try:
        with pytest.raises(BlockingIOError):
            base.acquire_locks(paths)
    finally:
        for fd in fds:
            os.close(fd)
    reclaimed = base.acquire_locks(paths)
    for fd in reclaimed:
        os.close(fd)


def test_original_partial_lock_failure_releases_earlier_locks(tmp_path):
    first, missing = tmp_path / 'first', tmp_path / 'missing'
    first.touch()
    with pytest.raises(FileNotFoundError):
        base.acquire_locks([first, missing])
    fd = base.acquire_locks([first])[0]
    os.close(fd)


def test_original_lock_symlink_rejected(tmp_path):
    target, link = tmp_path / 'target', tmp_path / 'link'
    target.touch()
    link.symlink_to(target)
    with pytest.raises(OSError):
        base.acquire_locks([link])


def test_exact_gpu_identity_and_empty_process_admission():
    listing = '\n'.join(f'{i}, {uuid}' for i, uuid in enumerate(base.UUIDS))
    assert base.verify_empty_gpus(lambda cmd, text: listing if '--query-gpu=index,uuid' in cmd else '')['compute_processes'] == []
    with pytest.raises(RuntimeError, match='identity'):
        base.verify_empty_gpus(lambda cmd, text: '0, other')
    with pytest.raises(RuntimeError, match='compute processes'):
        base.verify_empty_gpus(lambda cmd, text: listing if '--query-gpu=index,uuid' in cmd else base.UUIDS[0] + ', 123')


def test_hard_timeout_only_kills_worker_group_and_releases_locks(tmp_path):
    lock = tmp_path / 'lock'
    lock.touch()
    fds = base.acquire_locks([lock])
    other = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(15)'], start_new_session=True)
    directory = tmp_path / 'attempt'
    directory.mkdir()
    observed_locked = []
    def rss_reader(_pid):
        try:
            spare = base.acquire_locks([lock])
        except BlockingIOError:
            observed_locked.append(True)
        else:
            for fd in spare:
                os.close(fd)
            pytest.fail('supervisor dropped lock while worker alive')
        return 0
    try:
        state = op.supervise(directory, fds, [sys.executable, '-c', 'import time;time.sleep(15)'],
                             'gpu', seconds=.2, poll=.02, rss_reader=rss_reader)
        assert state['stage'] == 'failed' and state['reason'] == 'hard-wall-timeout'
        assert state['returncode'] < 0 and observed_locked
        assert other.poll() is None
        assert json.loads((directory / 'supervisor-status.json').read_text())['reason'] == 'hard-wall-timeout'
        reclaimed = base.acquire_locks([lock])
        for fd in reclaimed:
            os.close(fd)
    finally:
        other.kill()
        other.wait()


def test_external_rss_limit_preserves_partial_logs(tmp_path):
    state = op.supervise(tmp_path, [], [sys.executable, '-u', '-c', 'import time;print("partial",flush=True);time.sleep(15)'],
                         'gpu', seconds=2, rss_limit=10, poll=.02,
                         rss_reader=lambda pid: (time.sleep(.08) or 11))
    assert state['reason'] == 'worker-group-rss-limit'
    assert 'partial' in (tmp_path / 'worker.log').read_text()


def test_clean_completion_receipt(tmp_path):
    state = op.supervise(tmp_path, [], [sys.executable, '-c', 'print("ok")'],
                         'cpu-preflight', seconds=2, poll=.01, rss_reader=lambda pid: 0)
    assert state['stage'] == 'completed' and state['returncode'] == 0


def test_proc_group_rss_excludes_unrelated_processes(tmp_path):
    for pid, group, rss in [(1, 11, 2), (2, 11, 3), (3, 99, 100)]:
        folder = tmp_path / str(pid)
        folder.mkdir()
        fields = ['S', '0', str(group)] + ['0'] * 18 + [str(rss)]
        (folder / 'stat').write_text(f'{pid} (name with spaces) ' + ' '.join(fields))
    assert op.group_rss(11, tmp_path) == 5 * os.sysconf('SC_PAGE_SIZE')


def test_mem_available_fail_closed(tmp_path):
    path = tmp_path / 'meminfo'
    path.write_text('MemAvailable: 50331648 kB\n')
    assert op.mem_available(path) == op.MIN_AVAILABLE
    path.write_text('MemFree: 100 kB\n')
    with pytest.raises(RuntimeError):
        op.mem_available(path)


def test_package_is_immutable_allowlist_and_core_unchanged(tmp_path):
    archive = tmp_path / 'bundle.tar'
    receipt = op.package(HERE, archive)
    assert receipt['manifest']['files'].keys() == op.PAYLOAD_NAMES
    for name, expected in op.CORE.items():
        assert receipt['manifest']['files'][name] == expected
    with pytest.raises(FileExistsError):
        op.package(HERE, archive)
    with pytest.raises(ValueError, match='archive hash'):
        op.install(archive, '0' * 64, op.ROOT + '/' + op.VERSION)


def fake_admission(monkeypatch, tmp_path, available, occupied=False):
    monkeypatch.setattr(op, 'ROOT', str(tmp_path))
    (tmp_path / 'runs').mkdir()
    binding = tmp_path / 'bindings.json'
    binding.write_text('{}')
    monkeypatch.setattr(op, 'verify_deployment', lambda *_: {})
    monkeypatch.setattr(op, 'validate_cpu_receipt', lambda *_: binding)
    locks = []
    def acquire(_paths):
        lock = tmp_path / 'actual-lock'
        lock.touch(exist_ok=True)
        fd = base.acquire_locks([lock])[0]
        locks.append(fd)
        return [fd]
    def gpu_check():
        if occupied:
            raise RuntimeError('occupied')
        return {}
    monkeypatch.setattr(op, 'helper_namespace', lambda _: ({'acquire_locks': acquire, 'verify_empty_gpus': gpu_check}, {}))
    monkeypatch.setattr(op, 'mem_available', lambda: available)
    return binding, locks


@pytest.mark.parametrize('occupied, available, message', [(False, op.MIN_AVAILABLE - 1, '48GiB'), (True, op.MIN_AVAILABLE, 'occupied')])
def test_admission_rejection_releases_locks_and_preserves_failure(monkeypatch, tmp_path, occupied, available, message):
    binding, locks = fake_admission(monkeypatch, tmp_path, available, occupied)
    attempt = 'mapper-gradient-v001-lily-gpu-test'
    with pytest.raises(RuntimeError, match=message):
        op.admit('bundle', 'sha', 'gpu', binding, op.sha_file(binding), attempt, 'cpu')
    assert json.loads((tmp_path / 'runs' / attempt / 'launch-receipt.json').read_text())['stage'] == 'admission-failed'
    for fd in locks:
        with pytest.raises(OSError):
            os.fstat(fd)
    with pytest.raises(FileExistsError):
        op.admit('bundle', 'sha', 'gpu', binding, op.sha_file(binding), attempt, 'cpu')
    # A different attempt is blocked by the preserved mode intent too.
    with pytest.raises(FileExistsError):
        op.admit('bundle', 'sha', 'gpu', binding, op.sha_file(binding), attempt + '2', 'cpu')
