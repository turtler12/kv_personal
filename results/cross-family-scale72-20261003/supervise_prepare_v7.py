"""Run and record the two CPU-only V7 preparation stages once."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def replace_write(path, value):
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = ROOT / 'src-v6'
    campaign = ROOT / 'campaign-v7'
    manifest_path = source / 'deployment-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest.get('version') == 'src-v6'
    for name, expected in manifest.get('files', {}).items():
        assert sha(source / name) == expected, name
    exit_path = ROOT / 'prepare-v7-exit.json'
    receipt_path = ROOT / 'prepare-v7-supervisor.json'
    lock = (ROOT / 'prepare-v7-supervisor.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not campaign.exists() and not exit_path.exists() and not receipt_path.exists()
    python = str(ROOT / 'runtime-v2/bin/python')
    commands = [
        [python, '-u', str(source / 'prepare_lower_lr_training_v1.py')],
        [python, '-u', str(source / 'validate_prepared_v5.py'), str(campaign),
         '--excluded', str(source / 'historical-excluded-identities.json'),
         '--output', str(campaign / 'prepare/independent-tokenizer-audit.json')],
    ]
    env = {
        **os.environ,
        'CUDA_VISIBLE_DEVICES': '',
        'PYTHONPATH': str(source / 'research'),
        'USE_TF': '0',
        'USE_FLAX': '0',
        'TOKENIZERS_PARALLELISM': 'false',
        'OMP_NUM_THREADS': '8',
        'MKL_NUM_THREADS': '8',
    }
    completed = []
    code = 0
    state = {
        'pid': os.getpid(),
        'status': 'running',
        'started': time.time(),
        'manifest_sha256': sha(manifest_path),
        'gpu_used': False,
        'completed': completed,
    }
    write(receipt_path, state)
    for command in commands:
        child = subprocess.Popen(command, cwd=source, env=env)
        code = child.wait()
        completed.append({
            'command': command,
            'pid': child.pid,
            'exit_code': code,
            'finished': time.time(),
        })
        state.update(completed=completed, last_exit_code=code, time=time.time())
        replace_write(receipt_path, state)
        if code:
            break
    exit_receipt = {
        'pid': os.getpid(),
        'exit_code': code,
        'completed': completed,
        'finished': time.time(),
        'manifest_sha256': sha(manifest_path),
        'gpu_used': False,
    }
    write(exit_path, exit_receipt)
    state.update(
        status='complete' if code == 0 else 'failed',
        exit_receipt_sha256=sha(exit_path),
        finished=time.time(),
    )
    replace_write(receipt_path, state)
    if code:
        raise SystemExit(code)


if __name__ == '__main__':
    main()
