"""Run and record the two CPU-only preparation stages once."""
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


def main():
    source = ROOT / 'src-v5'
    campaign = ROOT / 'campaign-v6'
    manifest_path = source / 'deployment-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    for name, expected in manifest['files'].items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == expected, name
    assert not campaign.exists() and not (ROOT / 'prepare-v6-exit.json').exists()
    python = str(ROOT / 'runtime-v2/bin/python')
    commands = [
        [python, '-u', str(source / 'prepare_fp64_training_v1.py')],
        [python, '-u', str(source / 'validate_prepared_v4.py'), str(campaign),
         '--excluded', str(source / 'historical-excluded-identities.json'),
         '--output', str(campaign / 'prepare/independent-tokenizer-audit.json')],
    ]
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': str(source / 'research'),
           'USE_TF': '0', 'USE_FLAX': '0', 'TOKENIZERS_PARALLELISM': 'false',
           'OMP_NUM_THREADS': '8', 'MKL_NUM_THREADS': '8'}
    completed = []
    code = 0
    for command in commands:
        child = subprocess.Popen(command, cwd=source, env=env)
        code = child.wait()
        completed.append({'command': command, 'pid': child.pid, 'exit_code': code, 'finished': time.time()})
        if code:
            break
    write(ROOT / 'prepare-v6-exit.json', {
        'pid': os.getpid(), 'exit_code': code, 'completed': completed, 'finished': time.time(),
        'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(), 'gpu_used': False,
    })
    if code:
        raise SystemExit(code)


if __name__ == '__main__':
    main()
