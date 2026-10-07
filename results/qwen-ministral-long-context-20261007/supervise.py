"""Queue this campaign behind the existing four-GPU experiment, never preempt it."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

SHARED_LOCK = Path('/home/ubuntu/cross-family-scale72-20261003/h100-campaign.lock')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--version', required=True)
    args = parser.parse_args()
    root = Path(args.root)
    source = root / args.version
    run = root / 'runs' / args.version
    run.mkdir(parents=True, exist_ok=True)
    python = str(root / 'runtime/bin/python')
    children = []

    def state(stage, **fields):
        data = dict(stage=stage, time=time.time(), supervisor_pid=os.getpid(),
                    source=str(source), **fields)
        temporary = run / 'supervisor.tmp'
        temporary.write_text(json.dumps(data, indent=2))
        temporary.replace(run / 'supervisor.json')
        print(json.dumps(data), flush=True)

    def launch(phase, name, devices, extra=()):
        destination = run / name
        if destination.exists():
            raise RuntimeError(f'attempt directory already exists: {destination}')
        command = [python, '-u', str(source / 'experiment.py'), phase,
                   '--root', str(root), '--output', str(destination), *extra]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices, TOKENIZERS_PARALLELISM='false',
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        stream = (run / f'{name}.log').open('x')
        child = subprocess.Popen(command, env=env, cwd=source, stdout=stream,
                                 stderr=subprocess.STDOUT)
        stream.close()
        children.append(child)
        state('running', phase=phase, name=name, child_pid=child.pid,
              command=command, devices=devices)
        return child

    def finish(child, name):
        code = child.wait()
        (run / f'{name}-exit.json').write_text(json.dumps(dict(returncode=code, time=time.time())))
        if code:
            raise RuntimeError(f'{name} failed with exit code {code}; preserved for diagnosis')

    def occupied_authorized_devices():
        listing = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid',
                                           '--format=csv,noheader'], text=True)
        authorized = {line.split(',')[1].strip() for line in listing.splitlines()
                      if int(line.split(',')[0]) in (0, 1, 2, 3)}
        processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                             '--format=csv,noheader'], text=True)
        return [line for line in processes.splitlines() if line.split(',')[0].strip() in authorized]

    with (root / 'campaign-supervisor.lock').open('a') as owned_lock:
        try:
            fcntl.flock(owned_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('another supervisor already owns this campaign')
        try:
            if json.loads((root / 'bootstrap.json').read_text())['status'] != 'complete':
                raise RuntimeError('isolated runtime bootstrap has not completed')
            state('cpu-validation')
            cpu_env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
            with (run / 'cpu-tests.log').open('x') as log:
                subprocess.run([python, '-m', 'pytest', '-q', str(source)],
                               env=cpu_env, cwd=source, stdout=log, stderr=subprocess.STDOUT, check=True)
                subprocess.run([python, str(source / 'preflight.py'), '--root', str(root),
                                '--output', str(run / 'preflight.json')],
                               env=cpu_env, cwd=source, stdout=log, stderr=subprocess.STDOUT, check=True)
            state('waiting-for-existing-campaign', lock=str(SHARED_LOCK))
            # Opening an existing lock preserves its inode and other owner's lease.
            if not SHARED_LOCK.exists():
                raise RuntimeError('expected shared campaign lock is absent')
            with SHARED_LOCK.open('a') as shared:
                fcntl.flock(shared, fcntl.LOCK_EX)
                busy = occupied_authorized_devices()
                while busy:
                    state('waiting-for-gpu-processes', processes=busy)
                    time.sleep(30)
                    busy = occupied_authorized_devices()
                state('gpu-lease-acquired', devices=[0, 1, 2, 3])
                child = launch('native-smoke', 'native-smoke', '0,1')
                finish(child, 'native-smoke')
                child = launch('calibrate', 'calibration', '0,1')
                finish(child, 'calibration')
                checkpoint = str(run / 'calibration/ridge.pt')
                affine = launch('train', 'affine-training', '0,1',
                                ['--checkpoint', checkpoint, '--mode', 'affine'])
                residual = launch('train', 'residual-training', '2,3',
                                  ['--checkpoint', checkpoint, '--mode', 'residual'])
                # Let each independent candidate finish even if its peer fails.
                codes = {name: child.wait() for name, child in
                         [('affine-training', affine), ('residual-training', residual)]}
                for name, code in codes.items():
                    (run / f'{name}-exit.json').write_text(json.dumps(dict(returncode=code, time=time.time())))
                state('development-ready-for-review', candidate_returncodes=codes,
                      complete=False, final_evaluated=False,
                      next='Inspect failures/development; select or iterate before a frozen final.')
        except BaseException:
            state('needs-diagnosis', error=traceback.format_exc(),
                  active_child_pids=[child.pid for child in children if child.poll() is None])
            # Only reap our own child jobs; never kill unrelated GPU processes.
            for child in children:
                if child.poll() is None:
                    child.terminate()
                    child.wait()
            raise


if __name__ == '__main__':
    main()
