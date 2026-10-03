"""Queue the layer pipeline after the serial campaign releases its GPU lock."""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import time
import traceback

ROOT = Path('/home/ubuntu/cross-family-speed-20261002')
OLD = Path('/home/ubuntu/cross-family-scale-20261001/campaign-v2/14b-full')
PYTHON = '/home/ubuntu/model-mesh-20260926/runtime/bin/python'
SOURCE = '/home/ubuntu/.cache/huggingface/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/d10aef7999a2b5ba950ab3974312feeedbfe0b77'
TARGET = '/home/ubuntu/cross-family-scale-20261001/models/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18'
own_lock = (ROOT / 'pipeline-v1.lock').open('a')
fcntl.flock(own_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def write(name, value):
    path = ROOT / name
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


try:
    if (ROOT / 'pipeline-v1').exists():
        raise FileExistsError('Preserve existing pipeline-v1; no duplicate launch')
    write('pipeline-status.json', {'status': 'waiting_for_serial', 'pid': os.getpid(), 'time': time.time()})
    deadline = time.time() + 24 * 3600
    gpu_lock = (ROOT / 'h100.lock').open('a')
    admitted = False
    while not admitted:
        if (ROOT / 'serial-v1/FAILED.json').exists() or (ROOT / 'h100-supervisor-FAILED.json').exists():
            raise RuntimeError('Serial campaign failed; inspect it before successor admission')
        if time.time() > deadline:
            raise TimeoutError('No safe admission within 24 hours')
        if (ROOT / 'serial-v1/DONE.json').exists():
            try:
                fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                admitted = True
            except BlockingIOError:
                pass
        if not admitted:
            time.sleep(30)
    while True:
        free = [int(value) for value in subprocess.check_output([
            'nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'
        ], text=True).splitlines()]
        if len(free) == 2 and free[0] >= 26 * 1024 and free[1] >= 34 * 1024:
            break
        if time.time() > deadline:
            raise TimeoutError('GPU memory unavailable; no services stopped')
        time.sleep(30)
    argv = [PYTHON, '-u', '-m', 'router.research.real_kv_transfer.cross_family_pipeline_experiment',
        '--source', SOURCE, '--target', TARGET, '--checkpoint', str(OLD / 'best.pt'),
        '--original-manifest', str(OLD), '--final-cases', str(ROOT / 'final-cases.json'),
        '--output', str(ROOT / 'pipeline-v1'), '--stage', 'all',
        '--source-device', 'cuda:0', '--mapper-device', 'cuda:0', '--target-device', 'cuda:1',
        '--dev-count', '2', '--final-count', '64', '--timing-repeats', '3']
    env = dict(os.environ, USE_TF='0', TOKENIZERS_PARALLELISM='false',
        PYTHONPATH=str(ROOT / 'pipeline-src-v1/research'),
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
        OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', TORCHINDUCTOR_COMPILE_THREADS='4')
    with (ROOT / 'pipeline-v1.log').open('x') as log:
        child = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True, pass_fds=(gpu_lock.fileno(),))
        entry = {'status': 'running', 'supervisor_pid': os.getpid(), 'pid': child.pid,
            'argv': argv, 'started': time.time()}
        write('pipeline-status.json', entry)
        code = child.wait()
    entry.update(exit_code=code, finished=time.time())
    write('pipeline-v1.exit.json', entry)
    if code != 0:
        raise RuntimeError(f'Pipeline exited {code}; preserved for diagnosis')
    entry['status'] = 'complete'
    write('pipeline-status.json', entry)
except BaseException:
    write('pipeline-supervisor-v1-FAILED.json', {'time': time.time(), 'traceback': traceback.format_exc()})
    raise
