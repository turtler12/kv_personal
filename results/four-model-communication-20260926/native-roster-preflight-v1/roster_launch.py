"""One-shot detached monitor; stop only its own process group on timeout."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: dict) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def terminate(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=20)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--protocol-sha256', required=True)
    parser.add_argument('--review-sha256', required=True)
    parser.add_argument('--phase', choices=['parity', 'evaluation'], required=True)
    parser.add_argument('--parity-gate', type=Path)
    parser.add_argument('--parity-gate-sha256')
    parser.add_argument('--monitor', action='store_true')
    args = parser.parse_args()
    if sha(args.protocol) != args.protocol_sha256 or sha(args.review) != args.review_sha256:
        raise ValueError('launch inputs changed')
    protocol = json.loads(args.protocol.read_text())
    review = json.loads(args.review.read_text())
    if (protocol['code']['launch']['sha256'] != sha(Path(__file__))
            or args.protocol_sha256 not in review['protocol_sha256s']
            or review['verdict'] != 'APPROVE_NATIVE_ROSTER_PREFLIGHT'):
        raise ValueError('launcher or review not bound')
    prefix = Path(protocol['output_root']) / f'{args.phase}-v1'
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if args.phase == 'evaluation':
        if (args.parity_gate is None or not args.parity_gate_sha256
                or sha(args.parity_gate) != args.parity_gate_sha256):
            raise ValueError('evaluation requires exact cross-host parity receipt')
    command = ['/home/ubuntu/model-mesh-20260926/runtime/bin/python', '-u',
               protocol['code']['driver']['path'], '--protocol', str(args.protocol),
               '--review', str(args.review), '--phase', args.phase]
    if args.parity_gate is not None:
        command += ['--parity-gate', str(args.parity_gate),
                    '--parity-gate-sha256', str(args.parity_gate_sha256)]
    if not args.monitor:
        write(prefix.with_suffix('.dispatch.json'), {'unix': time.time(), 'command': command,
              'protocol_sha256': args.protocol_sha256, 'review_sha256': args.review_sha256})
        with prefix.with_suffix('.monitor.log').open('x') as log:
            monitor = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                *sys.argv[1:], '--monitor'], stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True)
        print(json.dumps({'monitor_pid': monitor.pid, 'output': str(prefix)}))
        return
    process = None
    error = None
    started = time.time()
    try:
        with prefix.with_suffix('.log').open('x') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
            write(prefix.with_suffix('.launch.json'), {'pid': process.pid, 'monitor_pid': os.getpid(),
                  'unix': started, 'command': command, 'protocol_sha256': args.protocol_sha256})
            code = process.wait(timeout=protocol['timeout_seconds'][args.phase])
            if code != 0:
                raise subprocess.CalledProcessError(code, command)
    except BaseException as exc:
        error = {'type': type(exc).__name__, 'message': str(exc)}
        if process is not None:
            terminate(process)
        raise
    finally:
        write(prefix.with_suffix('.exit.json'), {'pid': None if process is None else process.pid,
              'monitor_pid': os.getpid(), 'started_unix': started, 'finished_unix': time.time(),
              'returncode': None if process is None else process.returncode, 'error': error,
              'driver_running': process is not None and process.poll() is None,
              'protocol_sha256': args.protocol_sha256, 'quality_certified': False})


if __name__ == '__main__':
    main()
