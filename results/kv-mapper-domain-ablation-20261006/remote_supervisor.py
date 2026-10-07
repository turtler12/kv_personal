"""Run a frozen experiment queue while retaining exclusive leases on two GPUs."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path('/home/ubuntu/kv-domain-ablation-20261006')
LOCK_ROOT = Path('/tmp')


def write(path: Path, value: object) -> None:
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--queue', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    args = parser.parse_args()
    raw = args.queue.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.sha256:
        raise ValueError('queue hash mismatch')
    queue = json.loads(raw)
    run = ROOT / 'jobs' / queue['id']
    if run.parent != ROOT / 'jobs' or not queue['commands']:
        raise ValueError('invalid queue id/empty commands')
    locks = []
    for gpu in (0, 1):
        lock = open(LOCK_ROOT / f'onetriangle-gpu-{gpu}.lock', 'a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock)
    inventory = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,name,memory.used', '--format=csv,noheader,nounits'
    ], text=True)
    rows = [row.split(',') for row in inventory.strip().splitlines()]
    if len(rows) != 2 or any('H100' not in row[1] or int(row[2]) > 256 for row in rows):
        raise RuntimeError('two idle H100s are required: ' + inventory)
    owners = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'
    ], text=True).strip()
    if owners:
        raise RuntimeError('existing GPU compute owners: ' + owners)
    run.mkdir(parents=True, exist_ok=False)

    def interrupted(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '0,1', 'OMP_NUM_THREADS': '8',
           'TOKENIZERS_PARALLELISM': 'false', 'PYTHONUNBUFFERED': '1',
           'PYTHONNOUSERSITE': '1', 'HF_HUB_OFFLINE': '1',
           'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
           'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}
    write(run / 'launch.json', {'pid': os.getpid(), 'started_unix': time.time(),
          'queue_sha256': args.sha256, 'gpus': [0, 1], 'inventory': inventory,
          'initial_compute_owners': owners,
          'commands': queue['commands']})
    for index, item in enumerate(queue['commands']):
        command = item['argv']
        if command[0] != str(ROOT / '.venv/bin/python'):
            raise ValueError('command must use the task environment')
        log_path = run / f'{index:02d}.log'
        started = time.time()
        with log_path.open('xb') as log:
            process = subprocess.Popen(command, cwd=ROOT / 'repo', env=env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, pass_fds=tuple(lock.fileno() for lock in locks))
            timed_out = False
            interruption = None
            try:
                write(run / 'status.json', {'phase': 'running', 'index': index,
                      'pid': process.pid, 'started_unix': started, 'argv': command})
                code = process.wait(timeout=item.get('timeout_seconds', 7200))
            except subprocess.TimeoutExpired:
                timed_out = True
                code = 124
            except BaseException as error:
                interruption = error
                code = 130
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
        receipt = {'index': index, 'exit_code': code, 'timed_out': timed_out,
                   'started_unix': started, 'finished_unix': time.time(), 'argv': command}
        write(run / f'{index:02d}.exit.json', receipt)
        if code:
            write(run / 'status.json', {'phase': 'failed', **receipt})
            if interruption is not None:
                raise interruption
            raise SystemExit(code)
    write(run / 'status.json', {'phase': 'complete', 'finished_unix': time.time(),
                               'commands_completed': len(queue['commands'])})


if __name__ == '__main__':
    main()
