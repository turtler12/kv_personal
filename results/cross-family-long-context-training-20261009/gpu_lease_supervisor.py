#!/usr/bin/env python3
"""Run an immutable phase list while continuously holding all eight GPU leases."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

MACHINE_SHA256 = '897db150b007660a26b6bb3b8820c1ba7773755bbcdbe5bd90fd8306b63a8718'
GPU_UUIDS = (
    'GPU-8d3a1679-5e58-7834-73c1-d0ef88b12fe5',
    'GPU-4a042f49-276e-99c4-2b50-91c62e56dc0d',
    'GPU-c669c18c-459c-bb22-83d0-a82f50137327',
    'GPU-298eee78-71ab-e342-b39d-7b99892ab5b1',
    'GPU-a4191744-acc1-918c-b316-cd5446a2060d',
    'GPU-f2d4b477-f627-e9dd-4d37-d6f2741ed794',
    'GPU-9e60da3b-bece-d6ac-8c2d-66a80853c840',
    'GPU-ced177d4-3aa9-90a3-1f32-9d9125d8bf45',
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path: Path, value: dict) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def verify_sources(source: Path, manifest: dict) -> None:
    if source.is_symlink() or not source.is_dir() or not manifest.get('files'):
        raise ValueError('source namespace or manifest is invalid')
    for relative, expected in manifest['files'].items():
        path = source / relative
        if Path(relative).is_absolute() or '..' in Path(relative).parts:
            raise ValueError('unsafe source manifest path')
        if path.resolve() != path or not path.is_file() or sha(path) != expected:
            raise ValueError(f'source integrity differs: {relative}')


def verify_gpu_rows(rows: str, apps: str) -> None:
    parsed = [line.strip().split(', ') for line in rows.splitlines() if line.strip()]
    if len(parsed) != 8 or apps.strip():
        raise RuntimeError('expected eight unoccupied GPUs')
    for index, row in enumerate(parsed):
        if (len(row) != 5 or int(row[0]) != index or row[1] != GPU_UUIDS[index]
                or row[2] != 'NVIDIA A100-SXM4-40GB' or int(row[3]) > 64
                or int(row[4]) < 40_000):
            raise RuntimeError('GPU identity, occupancy or free memory differs')


def check_command(command: list[str], root: Path, source: Path, manifest: dict) -> None:
    if (not isinstance(command, list) or len(command) < 2
            or any(not isinstance(item, str) for item in command)
            or command[0] != str(root / 'runtime-v3/bin/python')):
        raise ValueError('phase must use the isolated Python runtime')
    script = Path(command[1])
    if script.parent != source or script.name not in manifest['files'] or script.suffix != '.py':
        raise ValueError('phase script must be in the verified source namespace')


def execute(root: Path, phase_manifest: Path, output: Path) -> None:
    if root.resolve() != root or output.parent != root or output.exists():
        raise ValueError('noncanonical root, output or repeated supervisor attempt')
    if sha(Path('/etc/machine-id')) != MACHINE_SHA256:
        raise RuntimeError('wrong A100 machine')
    frozen_bytes = phase_manifest.read_bytes()
    plan = json.loads(frozen_bytes)
    source = Path(plan['source'])
    if source.parent != root:
        raise ValueError('source must be a direct child of the campaign root')
    source_manifest_path = source / 'source-manifest.json'
    if sha(source_manifest_path) != plan['source_manifest_sha256']:
        raise ValueError('source manifest digest differs')
    source_manifest = json.loads(source_manifest_path.read_bytes())
    verify_sources(source, source_manifest)
    phases = plan['phases']
    if (not phases or len({item['name'] for item in phases}) != len(phases)
            or any(not item['name'].replace('-', '').isalnum() for item in phases)):
        raise ValueError('phase names must be unique and safe')
    for item in phases:
        check_command(item['command'], root, source, source_manifest)
    output.mkdir()
    write_new(output / 'RESERVED.json', {'pid': os.getpid(), 'started': time.time(),
              'phase_manifest_sha256': hashlib.sha256(frozen_bytes).hexdigest(),
              'source_manifest_sha256': plan['source_manifest_sha256']})
    locks = []
    try:
        for path in [root / 'campaign.lock'] + [Path(f'/tmp/onetriangle-gpu-{i}.lock') for i in range(8)]:
            lock = path.open('a+')
            locks.append(lock)
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def nvidia(fields: str) -> str:
            return subprocess.check_output(['nvidia-smi', fields, '--format=csv,noheader,nounits'], text=True)
        rows = nvidia('--query-gpu=index,uuid,name,memory.used,memory.free')
        apps = nvidia('--query-compute-apps=gpu_uuid,pid')
        verify_gpu_rows(rows, apps)
        write_new(output / 'ADMITTED.json', {'time': time.time(), 'gpus': rows, 'processes': apps,
                  'lock_inodes': {str(Path(lock.name)): os.fstat(lock.fileno()).st_ino for lock in locks}})
        env = dict(os.environ)
        env.update(CUDA_VISIBLE_DEVICES=','.join(str(i) for i in range(8)),
                   CUDA_DEVICE_ORDER='PCI_BUS_ID', USE_TF='0', USE_FLAX='0',
                   PYTHONPATH=str(source) + os.pathsep + str(source / 'research'),
                   LONG_CONTEXT_CAMPAIGN_LOCK_FD=str(locks[0].fileno()),
                   LONG_CONTEXT_GPU_LOCK_FDS_JSON=json.dumps({str(i): locks[i + 1].fileno() for i in range(8)}))
        for item in phases:
            if phase_manifest.read_bytes() != frozen_bytes:
                raise RuntimeError('phase manifest mutated after admission')
            verify_sources(source, source_manifest)
            with (output / f"{item['name']}.log").open('xb') as log:
                process = subprocess.Popen(item['command'], cwd=source, env=env,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    pass_fds=tuple(lock.fileno() for lock in locks))
                write_new(output / f"{item['name']}-started.json", {'pid': process.pid,
                          'started': time.time(), 'command': item['command']})
                code = process.wait()
            write_new(output / f"{item['name']}-exit.json", {'exit_code': code, 'ended': time.time()})
            if code != 0:
                raise RuntimeError(f"phase {item['name']} failed with exit {code}")
        write_new(output / 'DONE.json', {'completed': time.time(), 'phases': len(phases)})
    except BaseException as exc:
        write_new(output / 'FAILED.json', {'failed': time.time(), 'type': type(exc).__name__, 'error': str(exc)})
        traceback.print_exc()
        raise
    finally:
        for lock in reversed(locks):
            lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    execute(args.root, args.manifest, args.output)
