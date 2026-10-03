"""Durable one-shot dispatcher for the reviewed, user-authorized CUDA run."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/home/ubuntu/model-mesh-20260926/kv-hybrid-probe-v1')
PYTHON = '/home/ubuntu/model-mesh-20260926/runtime/bin/python'
PLAN = ROOT / 'plan-v1/protocol.json'
REVIEW = ROOT / 'plan-v1/launch-review.json'



def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: dict) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--monitor', action='store_true')
    parser.add_argument('--review-sha256', required=True)
    parser.add_argument('--protocol-sha256', required=True)
    args = parser.parse_args()
    if sha(PLAN) != args.protocol_sha256 or sha(REVIEW) != args.review_sha256:
        raise RuntimeError('reviewed launch input hash changed')
    review = json.loads(REVIEW.read_text())
    if (review.get('launcher_sha256') != sha(Path(__file__))
            or review.get('protocol_file_sha256') != args.protocol_sha256):
        raise RuntimeError('active launcher is not review-bound')
    command = [PYTHON, '-u', str(ROOT / 'code-v1/probe_driver.py'),
               '--protocol', str(PLAN), '--review', str(REVIEW),
               '--output', str(ROOT / 'cuda-v1')]
    if not args.monitor:
        write(ROOT / 'cuda-v1-dispatch.json', {
            'time': time.time(), 'command': command, 'review_sha256': args.review_sha256,
            'plan_file_sha256': args.protocol_sha256, 'quality_certified': False,
        })
        with (ROOT / 'cuda-v1-monitor.log').open('x') as log:
            monitor = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                                        '--monitor', '--review-sha256', args.review_sha256,
                                        '--protocol-sha256', args.protocol_sha256],
                                       stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
        print(json.dumps({'monitor_pid': monitor.pid, 'output': str(ROOT / 'cuda-v1')}))
        return
    started = time.time()
    process = None
    code = None
    failure = None
    try:
        with (ROOT / 'cuda-v1.log').open('x') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL)
            write(ROOT / 'cuda-v1-launch.json', {
                'schema': 'kv-hybrid-probe-launch/v1', 'pid': process.pid,
                'monitor_pid': os.getpid(), 'started_unix': started,
                'command': command, 'review_sha256': args.review_sha256,
                'plan_file_sha256': args.protocol_sha256, 'quality_certified': False,
            })
            code = process.wait()
    except BaseException as error:
        failure = {'type': type(error).__name__, 'message': str(error)}
        raise
    finally:
        write(ROOT / 'cuda-v1-exit.json', {
            'schema': 'kv-hybrid-probe-exit/v1',
            'pid': None if process is None else process.pid,
            'monitor_pid': os.getpid(), 'started_unix': started,
            'finished_unix': time.time(), 'returncode': code,
            'monitor_error': failure,
            'driver_running_at_monitor_exit': process is not None and process.poll() is None,
            'review_sha256': args.review_sha256, 'plan_file_sha256': args.protocol_sha256,
            'quality_certified': False,
        })


if __name__ == '__main__':
    main()
