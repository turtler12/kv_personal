"""Run and record the two CPU-only V9 preparation stages once."""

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
    source = ROOT / 'src-v8'
    campaign = ROOT / 'campaign-v9'
    manifest_path = source / 'deployment-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest.get('version') == 'src-v8'
    for name, expected in manifest.get('files', {}).items():
        assert sha(source / name) == expected, name
    exit_path = ROOT / 'prepare-v9-exit.json'
    receipt_path = ROOT / 'prepare-v9-supervisor.json'
    lock = (ROOT / 'prepare-v9-supervisor.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    prior = json.loads((ROOT / 'prepare-v8-supervisor.json').read_text())
    prior_exit = json.loads((ROOT / 'prepare-v8-exit.json').read_text())
    assert sha(ROOT / 'prepare-v8-launch.json') == 'd3dbaaa8415f06429975b692ffe54fab2405881da46454c18fed48b0d393b13b'
    assert sha(ROOT / 'prepare-v8-supervisor.json') == '2cd41fa3c3f9cbd9733621e3958dbacc1b5353dd8cd32213928b0ce4e6cfc035'
    assert sha(ROOT / 'prepare-v8-exit.json') == 'e555bbdc0b35470ff0f68ad98722c8596382ced0cb8c320388ec890552acbbaf'
    assert sha(ROOT / 'prepare-v8.log') == 'd5ca97eb7530f5e479759ec36700c8bf81cc1d9376595247c8d6c655afafe8c2'
    assert prior.get('status') == 'failed' and prior.get('last_exit_code') == 1
    assert prior.get('gpu_used') is False and prior_exit.get('gpu_used') is False
    assert prior_exit.get('exit_code') == 1 and prior.get('completed') == prior_exit.get('completed')
    assert not (ROOT / 'campaign-v8').exists()
    assert not (ROOT / 'campaign-v8-supervisor.json').exists()
    assert not (ROOT / 'campaign-v8-launch.json').exists()
    assert not campaign.exists() and not exit_path.exists() and not receipt_path.exists()
    python = str(ROOT / 'runtime-v2/bin/python')
    commands = [
        [python, '-u', str(source / 'prepare_rank128_training_v2.py')],
        [python, '-u', str(source / 'validate_prepared_v7.py'), str(campaign),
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
