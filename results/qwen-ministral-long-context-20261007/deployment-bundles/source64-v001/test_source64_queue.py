"""Safety checks for source feasibility admission; no GPUs or SSH."""
import fcntl
import hashlib
import json

import pytest

import source64_queue as queue


def setup_root(tmp_path):
    root = tmp_path / 'campaign'
    bundle = root / 'source64-v001'
    bundle.mkdir(parents=True)
    for name in queue.RUNTIME_FILES:
        (bundle / name).write_text('# test source\n')
    files = {name: hashlib.sha256((bundle / name).read_bytes()).hexdigest()
             for name in queue.RUNTIME_FILES}
    (bundle / 'deployment.json').write_text(json.dumps(dict(files=files)))
    (root / 'bootstrap.json').write_text('{"status":"complete"}')
    python = root / 'runtime/bin/python'
    python.parent.mkdir(parents=True)
    python.write_text('python')
    shared = tmp_path / 'shared.lock'
    shared.touch()
    for index in range(8):
        (tmp_path / f'onetriangle-gpu-{index}.lock').touch()
    return root, bundle, shared


def gpu_output(busy=''):
    def output(command, text):
        if '--query-gpu=index,uuid' in command:
            return '\n'.join(f'{i}, GPU-{i}' for i in range(8))
        return busy
    return output


class Child:
    pid = 123
    def __init__(self, code=0):
        self.code = code
        self.returncode = None
    def wait(self):
        self.returncode = self.code
        return self.code
    def poll(self):
        return self.returncode


def test_sequences_budgets_on_gpu0_under_existing_lock(tmp_path):
    root, bundle, shared = setup_root(tmp_path)
    inode = shared.stat().st_ino
    calls = []
    def launch(command, **kwargs):
        with shared.open('r+') as other:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        calls.append((command, kwargs))
        return Child()
    result = queue.run_queue(root, bundle.name, 'test', shared_lock=shared,
                             gpu_lock_directory=tmp_path,
                             popen_factory=launch,
                             check_output=gpu_output('GPU-7, 999, protected'))
    assert result['stage'] == 'complete'
    assert result['transfer_validated'] is False
    assert [cmd[cmd.index('--budgets') + 1] for cmd, _ in calls] == ['32768', '65536']
    assert all(kwargs['env']['CUDA_VISIBLE_DEVICES'] == 'GPU-0' for _, kwargs in calls)
    assert shared.stat().st_ino == inode
    with shared.open('r+') as unlocked:
        fcntl.flock(unlocked, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_held_shared_lock_never_launches(tmp_path):
    root, bundle, shared = setup_root(tmp_path)
    class StopWaiting(Exception):
        pass
    def stop(_seconds):
        raise StopWaiting()
    with shared.open('r+') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        with pytest.raises(StopWaiting):
            queue.run_queue(root, bundle.name, 'waiting', shared_lock=shared,
                            gpu_lock_directory=tmp_path,
                            popen_factory=lambda *a, **k: pytest.fail('GPU launched while lock held'),
                            sleep=stop)


def test_busy_authorized_gpu_releases_shared_lock_before_wait(tmp_path):
    root, bundle, shared = setup_root(tmp_path)
    count = []
    def wait(_seconds):
        with shared.open('r+') as other:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        count.append(1)
    def output(command, text):
        busy = '\n'.join(f'GPU-{i}, {987 + i}, foreign' for i in range(8)) if not count else ''
        return gpu_output(busy)(command, text)
    result = queue.run_queue(root, bundle.name, 'busy', shared_lock=shared,
                             gpu_lock_directory=tmp_path,
                             popen_factory=lambda *a, **k: Child(), check_output=output, sleep=wait)
    assert result['stage'] == 'complete' and len(count) == 1


def test_failure_preserves_output_and_stops_next_budget(tmp_path):
    root, bundle, shared = setup_root(tmp_path)
    calls = []
    def launch(*args, **kwargs):
        calls.append(args)
        return Child(7)
    with pytest.raises(RuntimeError, match='failed with code 7'):
        queue.run_queue(root, bundle.name, 'failed', shared_lock=shared,
                        gpu_lock_directory=tmp_path,
                        popen_factory=launch, check_output=gpu_output())
    assert len(calls) == 1
    attempt = root / 'runs/failed'
    assert (attempt / 'budget-32768.log').exists()
    assert json.loads((attempt / 'budget-32768-exit.json').read_text())['returncode'] == 7


def test_uses_gpu4_when_first_four_have_jobs_and_holds_device_reservation(tmp_path):
    root, bundle, shared = setup_root(tmp_path)
    busy = '\n'.join(f'GPU-{i}, {987 + i}, foreign' for i in range(4))
    def launch(command, **kwargs):
        assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == 'GPU-4'
        with (tmp_path / 'onetriangle-gpu-4.lock').open('r+') as other:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return Child()
    result = queue.run_queue(root, bundle.name, 'gpu4', shared_lock=shared,
                             gpu_lock_directory=tmp_path, check_output=gpu_output(busy),
                             popen_factory=launch)
    assert result['gpu_devices'] == [4]
    with (tmp_path / 'onetriangle-gpu-4.lock').open('r+') as released:
        fcntl.flock(released, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_reserved_device_without_compute_process_is_not_available(tmp_path):
    root, bundle, shared = setup_root(tmp_path)
    with (tmp_path / 'onetriangle-gpu-0.lock').open('r+') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        result = queue.run_queue(root, bundle.name, 'gpu1', shared_lock=shared,
                                 gpu_lock_directory=tmp_path, check_output=gpu_output(),
                                 popen_factory=lambda *a, **k: Child())
    assert result['gpu_devices'] == [1]


def test_process_arriving_during_admission_is_preserved(tmp_path):
    _, _, _shared = setup_root(tmp_path)
    queries = []
    def output(command, text):
        if '--query-compute-apps=gpu_uuid,pid,process_name' in command:
            queries.append(1)
        return gpu_output('GPU-0, 987, arriving' if len(queries) >= 2 else '')(command, text)
    index, uuid, reservation, _ = queue.acquire_idle_gpu(output, tmp_path)
    try:
        assert (index, uuid) == (1, 'GPU-1')
        with (tmp_path / 'onetriangle-gpu-0.lock').open('r+') as released:
            fcntl.flock(released, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        reservation.close()


def test_changed_source_rejected(tmp_path):
    root, bundle, shared = setup_root(tmp_path)
    (bundle / 'data.py').write_text('changed')
    with pytest.raises(ValueError, match='changed source'):
        queue.run_queue(root, bundle.name, 'changed', shared_lock=shared)
    assert not (root / 'runs/changed').exists()


def test_missing_shared_lock_not_created(tmp_path):
    root, bundle, _ = setup_root(tmp_path)
    shared = tmp_path / 'absent.lock'
    with pytest.raises(FileNotFoundError):
        queue.run_queue(root, bundle.name, 'no-lock', shared_lock=shared)
    assert not shared.exists()


def test_duplicate_attempt_rejected(tmp_path):
    root, bundle, shared = setup_root(tmp_path)
    (root / 'runs/duplicate').mkdir(parents=True)
    with pytest.raises(FileExistsError):
        queue.run_queue(root, bundle.name, 'duplicate', shared_lock=shared)
