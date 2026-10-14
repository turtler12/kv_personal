"""Launch exactly one public evaluation under the existing idle-GPU lease helper."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

root = Path('/home/ubuntu/kv-public-benchmarks-20261012')
attempt = sys.argv[1] if len(sys.argv) > 1 else 'v1'
assert re.fullmatch(r'v[1-9][0-9]*', attempt), 'Invalid attempt name'
source = root / 'source'
assets = json.loads((root / 'assets.json').read_text())
manifest = root / 'prepared-final/manifest.json'
assert manifest.is_file(), 'Finish the data freeze first'
assert not (root / f'gpu-run-{attempt}').exists(), 'This run has already been launched'
assert not (root / f'evaluation-{attempt}').exists(), 'Refusing to overwrite results'
expected = '6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2'
digest = hashlib.sha256()
with (root / 'mapper.pt').open('rb') as stream:
    while chunk := stream.read(8 * 1024 * 1024):
        digest.update(chunk)
assert digest.hexdigest() == expected, 'Mapper digest differs'
env = dict(os.environ)
env['PYTHONPATH'] = str(source / 'research') + ':' + str(source / 'research/router')
env['HF_HUB_OFFLINE'] = '1'
env['TRANSFORMERS_OFFLINE'] = '1'
env['USE_TF'] = '0'
env['USE_FLAX'] = '0'
with (root / f'runtime-versions-{attempt}.txt').open('x') as output:
    subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=output, check=True)
command = [sys.executable, str(source / 'demos/onetriangle-transfer/gpu_job.py'),
    '--gpus', '0,1,2,3', '--run-dir', str(root / f'gpu-run-{attempt}'), '--',
    sys.executable, str(source / 'research/public_cross_family_benchmark.py'), 'run',
    '--manifest', str(manifest), '--checkpoint', str(root / 'mapper.pt'),
    '--source', assets['source'], '--target', assets['target'], '--rank', '64',
    '--output', str(root / f'evaluation-{attempt}')]
receipt = {'command': command, 'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
    'mapper_sha256': expected, 'pid': os.getpid(), 'USE_TF': '0', 'USE_FLAX': '0'}
with (root / f'launch-{attempt}.json').open('x') as output:
    json.dump(receipt, output, indent=2)
result = subprocess.run(command, cwd=source, env=env)
with (root / f'launcher-exit-{attempt}.json').open('x') as output:
    json.dump({'exit_code': result.returncode}, output)
raise SystemExit(result.returncode)
