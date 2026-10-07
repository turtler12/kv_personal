"""Run fresh preparation, smoke and frozen-mapper measurement under one lock."""
from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')
SOURCE = ROOT / 'context-extension-src-v1'
OUTPUT = ROOT / 'context-extension-v1'
PYTHON = ROOT / 'runtime-v2/bin/python'
LOCK_ENV = 'EXPANDED_FACTS_LOCK_FD'
MACHINE_SHA = '02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251'
FILES = {'prepare_context_extension_v1.py', 'evaluate_context_extension_v1.py',
         'supervise_context_extension_v1.py', 'audit_context_extension_v1.py'}
GPU_HELPER = ROOT / 'expanded-facts-fresh-final-src-v1/supervise_expanded_facts_fresh_final_v1.py'
GPU_HELPER_SHA = 'c20d8261ff82d4db58ab64ad5bd108c3070c56dd09929f1d04a05881945e9d66'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path: Path, data: Any) -> None:
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def update_owned(path: Path, data: Any) -> None:
    temporary = path.with_suffix('.tmp')
    write_new(temporary, data)
    os.replace(temporary, path)


def verify_lock() -> int:
    if sha(Path('/etc/machine-id')) != MACHINE_SHA:
        raise RuntimeError('wrong machine')
    fd = int(os.environ[LOCK_ENV])
    actual, expected = os.fstat(fd), (ROOT / 'h100-campaign.lock').stat()
    if ((actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino)
            or expected.st_ino != 26062851):
        raise RuntimeError('wrong inherited lock')
    with (ROOT / 'h100-campaign.lock').open('a+') as probe:
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return fd
        fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
    raise RuntimeError('inherited lock is not held')


def source_binding() -> dict[str, Any]:
    manifest = SOURCE / 'deployment-manifest.json'
    if sha(manifest) != os.environ['CONTEXT_EXTENSION_MANIFEST_SHA256']:
        raise RuntimeError('source manifest differs')
    value = json.loads(manifest.read_bytes())
    if (value.get('version') != SOURCE.name or set(value.get('files', {})) != FILES
            or {p.name for p in SOURCE.iterdir()} != FILES | {'deployment-manifest.json'}
            or any((SOURCE / name).is_symlink() or sha(SOURCE / name) != digest
                   for name, digest in value['files'].items())):
        raise RuntimeError('source inventory or digest differs')
    return value


def gpu_admission() -> dict[str, Any]:
    if sha(GPU_HELPER) != GPU_HELPER_SHA:
        raise RuntimeError('frozen GPU admission helper differs')
    spec = importlib.util.spec_from_file_location('context_extension_gpu_admission', GPU_HELPER)
    if spec is None or spec.loader is None:
        raise RuntimeError('cannot load GPU admission')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.gpu_admission()


def main() -> int:
    sys.dont_write_bytecode = True
    lock_fd = verify_lock()
    binding = source_binding()
    status_path = OUTPUT / 'supervisor.json'
    state: dict[str, Any] = {'campaign': OUTPUT.name, 'status': 'running',
        'pid': os.getpid(), 'started': time.time(), 'source': binding,
        'source_manifest_sha256': sha(SOURCE / 'deployment-manifest.json'),
        'lock_inode': os.fstat(lock_fd).st_ino, 'stages': []}
    write_new(status_path, state)
    try:
        for stage in ('prepare', 'smoke', 'measured', 'audit'):
            if source_binding() != binding:
                raise RuntimeError('sources changed between phases')
            gpu_stage = stage in ('smoke', 'measured')
            admission = gpu_admission() if gpu_stage else None
            if admission is not None:
                state['gpu_admission'] = admission
            script = (f'{stage}_context_extension_v1.py' if not gpu_stage
                      else 'evaluate_context_extension_v1.py')
            destination = OUTPUT / stage if not gpu_stage else OUTPUT
            command = [str(PYTHON), '-u', str(SOURCE / script), '--root', str(ROOT),
                       '--output', str(destination)]
            if gpu_stage:
                command.extend(['--stage', stage])
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '0,1,2,3' if gpu_stage else '',
                   LOCK_ENV: str(lock_fd), 'PYTHONDONTWRITEBYTECODE': '1',
                   'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_OFFLINE': '1',
                   'TRANSFORMERS_OFFLINE': '1'}
            started = time.time()
            with (OUTPUT / f'{stage}.log').open('x') as log:
                child = subprocess.Popen(command, cwd=SOURCE, env=env, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
                state.update({'stage': stage, 'worker_pid': child.pid, 'stage_started': started})
                update_owned(status_path, state)
                code = child.wait()
            receipt: dict[str, Any] = {'stage': stage, 'worker_pid': child.pid,
                'exit_code': code, 'started': started, 'finished': time.time(),
                'gpu_admission': admission}
            done_path = OUTPUT / stage / 'DONE.json'
            if done_path.is_file():
                receipt['done_sha256'] = sha(done_path)
            write_new(OUTPUT / f'{stage}-exit.json', receipt)
            state['stages'].append(receipt)
            if code != 0 or not done_path.is_file():
                raise RuntimeError(f'{stage} failed; preserve immutable attempt')
            done = json.loads(done_path.read_bytes())
            if (done.get('status') != 'complete'
                    or (gpu_stage and done.get('protocol_passed') is not True)
                    or (not gpu_stage and (done.get('validation_passed') is not True
                        or done.get('cpu_only') is not True or done.get('cuda_initialized') is not False))):
                raise RuntimeError(f'{stage} did not prove protocol completion')
        if source_binding() != binding:
            raise RuntimeError('sources changed during run')
        state.update({'status': 'complete', 'finished': time.time()})
        update_owned(status_path, state)
        write_new(OUTPUT / 'DONE.json', {'status': 'complete', 'finished': state['finished'],
            'supervisor_sha256': sha(status_path), 'source_manifest_sha256': state['source_manifest_sha256'],
            'phase_done_sha256': {stage: sha(OUTPUT / stage / 'DONE.json')
                                  for stage in ('prepare', 'smoke', 'measured', 'audit')}})
        return 0
    except Exception as error:
        state.update({'status': 'failed', 'finished': time.time(),
            'error_type': type(error).__name__,
            'error_sha256': hashlib.sha256(str(error).encode()).hexdigest()})
        update_owned(status_path, state)
        write_new(OUTPUT / 'FAILED.json', state)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
