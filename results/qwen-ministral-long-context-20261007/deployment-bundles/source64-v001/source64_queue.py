"""Queue the bounded Qwen source diagnostic without preempting any GPU job."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import traceback

SHARED_LOCK = Path('/home/ubuntu/cross-family-scale72-20261003/h100-campaign.lock')
GPU_LOCK_DIRECTORY = Path('/tmp')
RUNTIME_FILES = ('source64_feasibility.py', 'source64_queue.py', 'modeling.py',
                 'data.py', 'chat_protocol.py', 'tokenization.py')


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def verify_bundle(bundle):
    bundle = Path(bundle)
    if bundle.is_symlink() or not bundle.is_dir():
        raise ValueError('source bundle must be a non-symlink directory')
    manifest = json.loads((bundle / 'deployment.json').read_text())
    files = manifest['files']
    if not isinstance(files, dict) or not set(RUNTIME_FILES) <= files.keys():
        raise ValueError('source manifest does not bind all runtime files')
    for name, expected in files.items():
        if Path(name).name != name or name in {'.', '..'}:
            raise ValueError('unsafe manifest filename')
        path = bundle / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'unsafe or missing source file: {name}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'changed source file: {name}')
    return manifest


def gpu_inventory(check_output=subprocess.check_output):
    rows = check_output(['nvidia-smi', '--query-gpu=index,uuid',
                         '--format=csv,noheader'], text=True).splitlines()
    known = {}
    for row in rows:
        index, uuid = [part.strip() for part in row.split(',')]
        known[int(index)] = uuid
    if not known:
        raise RuntimeError('no physical GPUs reported')
    selected = {uuid: index for index, uuid in known.items()}
    rows = check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name',
                         '--format=csv,noheader'], text=True).splitlines()
    busy = []
    for row in rows:
        if not row.strip():
            continue
        parts = [part.strip() for part in row.split(',', 2)]
        if len(parts) != 3:
            raise RuntimeError('malformed nvidia-smi process row')
        uuid, pid, name = parts
        if uuid not in selected:
            raise RuntimeError('compute process has an unknown GPU UUID')
        busy.append(dict(gpu=selected[uuid], pid=int(pid), name=name))
    return known, busy


def acquire_idle_gpu(check_output, lock_directory):
    known, busy = gpu_inventory(check_output)
    occupied = {row['gpu'] for row in busy}
    for index in sorted(known):
        if index in occupied:
            continue
        # These are the host's existing per-device reservation locks. Never
        # replace them or treat an absent lock as permission to start.
        reservation = (Path(lock_directory) / f'onetriangle-gpu-{index}.lock').open('r+')
        try:
            fcntl.flock(reservation, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            reservation.close()
            continue
        try:
            checked, current = gpu_inventory(check_output)
            if checked.get(index) != known[index] or any(row['gpu'] == index for row in current):
                reservation.close()
                continue
        except BaseException:
            reservation.close()
            raise
        return index, known[index], reservation, busy
    return None, None, None, busy


def run_queue(root, bundle_name, attempt_name, *, shared_lock=SHARED_LOCK,
              gpu_lock_directory=GPU_LOCK_DIRECTORY,
              popen_factory=subprocess.Popen, check_output=subprocess.check_output,
              sleep=time.sleep, poll_seconds=30):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError('root must be an existing non-symlink campaign directory')
    root = root.resolve()
    if not re.fullmatch(r'source64-v\d{3}', bundle_name):
        raise ValueError('invalid bundle name')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}', attempt_name):
        raise ValueError('invalid unique attempt name')
    if json.loads((root / 'bootstrap.json').read_text()).get('status') != 'complete':
        raise RuntimeError('campaign runtime is not ready')
    python = root / 'runtime/bin/python'
    if not python.is_file():
        raise RuntimeError('campaign Python is missing')
    bundle = root / bundle_name
    manifest = verify_bundle(bundle)
    attempt = root / 'runs' / attempt_name
    if attempt.parent.is_symlink():
        raise ValueError('runs directory cannot be a symlink')
    attempt.mkdir(parents=True, exist_ok=False)
    child = None
    selected_gpu = None
    selected_uuid = None
    reservation = None

    def status(stage, **fields):
        value = dict(stage=stage, time=time.time(), supervisor_pid=os.getpid(),
                     bundle=bundle_name, attempt=str(attempt),
                     gpu_devices=[] if selected_gpu is None else [selected_gpu],
                     gpu_uuid=selected_uuid, admission_policy='any_unoccupied_reserved_gpu',
                     preserve_all_existing_processes=True, development_only=True,
                     transfer_validated=False, **fields)
        atomic_json(attempt / 'status.json', value)
        print(json.dumps(value), flush=True)
        return value

    atomic_json(attempt / 'source-manifest.json', manifest)
    status('waiting-for-campaign-lock')
    try:
        with (root / 'campaign-supervisor.lock').open('a') as owned:
            fcntl.flock(owned, fcntl.LOCK_EX)
            # r+ requires the existing inode; never create/replace the shared lock.
            with Path(shared_lock).open('r+') as shared:
                while True:
                    try:
                        fcntl.flock(shared, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        status('waiting-for-shared-lock', shared_lock=str(shared_lock))
                        sleep(poll_seconds)
                        continue
                    try:
                        selected_gpu, selected_uuid, reservation, busy = acquire_idle_gpu(
                            check_output, gpu_lock_directory)
                    except BaseException:
                        fcntl.flock(shared, fcntl.LOCK_UN)
                        raise
                    if reservation is not None:
                        break
                    fcntl.flock(shared, fcntl.LOCK_UN)
                    status('waiting-for-existing-gpu-jobs', processes=busy)
                    sleep(poll_seconds)
                verify_bundle(bundle)
                status('gpu-lease-acquired', shared_lock=str(shared_lock))
                for budget in (32768, 65536):
                    command = [str(python), '-u', str(bundle / 'source64_feasibility.py'),
                               '--root', str(root), '--output', str(attempt / f'budget-{budget}'),
                               '--budgets', str(budget), '--count', '12', '--seed', '20261013',
                               '--index-start', '10000']
                    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=selected_uuid,
                                       TOKENIZERS_PARALLELISM='false',
                                       PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
                    with (attempt / f'budget-{budget}.log').open('x') as log:
                        child = popen_factory(command, cwd=bundle, env=environment,
                                              stdin=subprocess.DEVNULL, stdout=log,
                                              stderr=subprocess.STDOUT)
                        status('running', budget=budget, child_pid=child.pid, command=command)
                        returncode = child.wait()
                    atomic_json(attempt / f'budget-{budget}-exit.json',
                                dict(returncode=returncode, pid=child.pid, time=time.time()))
                    if returncode:
                        raise RuntimeError(f'budget {budget} failed with code {returncode}; attempt preserved')
                return status('complete', computational_run_complete=True)
    except BaseException:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()
        status('failed', error=traceback.format_exc(), child_pid=getattr(child, 'pid', None))
        raise
    finally:
        if reservation is not None:
            reservation.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--bundle', default='source64-v001')
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    run_queue(args.root, args.bundle, args.attempt)


if __name__ == '__main__':
    main()
