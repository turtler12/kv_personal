"""Run one bounded experiment while holding the host's existing GPU locks."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def acquire(gpus):
    locks = []
    try:
        return _acquire(gpus, locks)
    except BaseException:
        for handle in locks:
            handle.close()
        raise


def _acquire(gpus, locks):
    for gpu in sorted(set(gpus)):
        handle = open(f'/tmp/onetriangle-gpu-{gpu}.lock', 'a')
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            handle.close()
            raise
        locks.append(handle)
        used = subprocess.check_output([
            'nvidia-smi', '-i', str(gpu), '--query-gpu=memory.used,name',
            '--format=csv,noheader,nounits'], text=True).strip()
        memory, name = used.split(',', 1)
        processes = subprocess.check_output([
            'nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid',
            '--format=csv,noheader,nounits'], text=True).strip()
        if processes or int(memory) > 256 or 'H100' not in name:
            raise RuntimeError(f'GPU {gpu} unavailable: {used}, processes={processes}')
    return locks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--max-hours', type=float, default=12)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    gpus = [int(value) for value in args.gpus.split(',')]
    if not command or args.max_hours <= 0 or len(set(gpus)) != len(gpus):
        parser.error('command, positive deadline and distinct GPU IDs required')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    # O_EXCL prevents two launchers from starting the same run before a receipt exists.
    marker = args.run_dir / 'launch-claim.json'
    with marker.open('x') as handle:
        json.dump({'supervisor_pid': os.getpid(), 'time': time.time()}, handle)
    locks = []
    child = None
    try:
        locks = acquire(gpus)
        environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': args.gpus,
                       'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '8',
                       'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}
        with (args.run_dir / 'job.log').open('w') as log:
            child = subprocess.Popen(command, env=environment, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            receipt = {'pid': child.pid, 'supervisor_pid': os.getpid(), 'gpus': gpus,
                       'command': command, 'started': time.time(),
                       'max_hours': args.max_hours}
            (args.run_dir / 'launched.json').write_text(json.dumps(receipt, indent=2))

            def terminate(_signum, _frame):
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)

            signal.signal(signal.SIGTERM, terminate)
            signal.signal(signal.SIGINT, terminate)
            try:
                code = child.wait(timeout=args.max_hours * 3600)
                reason = 'child-exited'
            except subprocess.TimeoutExpired:
                terminate(None, None)
                try:
                    child.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                code, reason = 124, 'deadline'
        (args.run_dir / 'exit.json').write_text(json.dumps({
            'exit_code': code, 'reason': reason, 'finished': time.time()}, indent=2))
    except BaseException as error:
        (args.run_dir / 'launch-error.json').write_text(json.dumps({'error': repr(error)}))
        raise
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait()
        for handle in locks:
            handle.close()
    raise SystemExit(code)


if __name__ == '__main__':
    main()
