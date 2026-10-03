"""Resume frozen final evaluation, then pipeline, without competing with other jobs."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

ROOT = Path('/home/ubuntu/cross-family-speed-20261002')
OLD = Path('/home/ubuntu/cross-family-scale-20261001/campaign-v2/14b-full')
PYTHON = '/home/ubuntu/model-mesh-20260926/runtime/bin/python'
SOURCE = '/home/ubuntu/.cache/huggingface/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/d10aef7999a2b5ba950ab3974312feeedbfe0b77'
TARGET = '/home/ubuntu/cross-family-scale-20261001/models/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18'
KNOWN_SERVICE_PIDS = {68068}
own_lock = (ROOT / 'recovery-v3.lock').open('a')
fcntl.flock(own_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
gpu_lock = (ROOT / 'h100.lock').open('a')
completed = []


def write(name, value):
    path = ROOT / name
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def admission():
    processes = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'
    ], text=True)
    pids = {int(value.strip()) for value in processes.splitlines() if value.strip()}
    unexpected = sorted(pids - KNOWN_SERVICE_PIDS)
    free = [int(value) for value in subprocess.check_output([
        'nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'
    ], text=True).splitlines()]
    enough = len(free) == 2 and free[0] >= 26 * 1024 and free[1] >= 34 * 1024
    return not unexpected and enough, {'unexpected_gpu_pids': unexpected, 'free_mib': free}


try:
    if not (ROOT / 'serial-v1/FAILED.json').exists():
        raise RuntimeError('Expected preserved serial-v1 validation failure')
    if (ROOT / 'serial-v1/final').exists():
        raise RuntimeError('Unexpected prior final evaluation artifacts; inspect before resuming')
    for name in ('serial-final-v3', 'pipeline-v3'):
        if (ROOT / name).exists():
            raise FileExistsError(f'Preserve prior {name}; no duplicate launch')
    final_sha = hashlib.sha256((ROOT / 'final-cases.json').read_bytes()).hexdigest()
    if final_sha != '8dfc00ea64552ad43cb3d02bdf5dc7ff7509d91bba319416ac452684b34e2dd9':
        raise RuntimeError('Frozen final manifest changed')
    selection_path = ROOT / 'serial-v1/selection.json'
    selection_sha = hashlib.sha256(selection_path.read_bytes()).hexdigest()
    if selection_sha != 'e7b5262a34ed27e090b6e9aa75a11bf5de36e2da78ef08741529067f4a244a0d':
        raise RuntimeError('Frozen development selection artifact changed')
    selection = json.loads(selection_path.read_text())
    selected = selection['selected']
    if selected != 'optimized_bf16':
        raise RuntimeError('Previously selected development configuration changed')
    write('recovery-v3-protocol.json', {
        'parent_attempt': 'serial-v1', 'selection': selection,
        'selection_sha256': selection_sha,
        'final_cases_sha256': final_sha,
        'repair': 'Allow consistent original/swapped fact pairs across different length buckets only',
        'known_service_pids': sorted(KNOWN_SERVICE_PIDS),
    })
    common = ['--source', SOURCE, '--target', TARGET, '--checkpoint', str(OLD / 'best.pt'),
        '--original-manifest', str(OLD), '--final-cases', str(ROOT / 'final-cases.json'),
        '--source-device', 'cuda:0', '--mapper-device', 'cuda:0', '--target-device', 'cuda:1',
        '--dev-count', '2', '--final-count', '64', '--timing-repeats', '3']
    stages = [
        ('serial-final-v3', 'router.research.real_kv_transfer.cross_family_speed_experiments',
            ['--stage', 'final', '--selected-variant', selected]),
        ('pipeline-v3', 'router.research.real_kv_transfer.cross_family_pipeline_experiment',
            ['--stage', 'all']),
    ]
    for name, module, extra in stages:
        deadline = time.time() + 24 * 3600
        last_state = None
        acquired = False
        while True:
            if not acquired:
                try:
                    fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                except BlockingIOError:
                    pass
            ready, observation = admission()
            if acquired and ready:
                break
            state = {'status': 'waiting_for_gpu_admission', 'next': name,
                'supervisor_pid': os.getpid(), 'shared_lock_acquired': acquired,
                'observation': observation, 'completed': completed}
            if state != last_state:
                write('recovery-v3-status.json', {**state, 'time': time.time()})
                last_state = state
            if time.time() > deadline:
                raise TimeoutError('No safe GPU admission in 24 hours; no existing jobs stopped')
            time.sleep(30)
        argv = [PYTHON, '-u', '-m', module, *common, '--output', str(ROOT / name), *extra]
        env = dict(os.environ, USE_TF='0', TOKENIZERS_PARALLELISM='false',
            PYTHONPATH=str(ROOT / 'src-v3/research'),
            PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
            OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', TORCHINDUCTOR_COMPILE_THREADS='4')
        with (ROOT / f'{name}.log').open('x') as log:
            child = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True, pass_fds=(gpu_lock.fileno(),))
            entry = {'name': name, 'pid': child.pid, 'argv': argv,
                'started': time.time(), 'admission': observation}
            write('recovery-v3-status.json', {'status': 'running', 'supervisor_pid': os.getpid(),
                'current': entry, 'completed': completed})
            code = child.wait()
        entry.update(exit_code=code, finished=time.time())
        completed.append(entry)
        write(f'{name}.exit.json', entry)
        if code != 0:
            raise RuntimeError(f'{name} failed with exit {code}; preserve and inspect evidence')
        if not (ROOT / name / 'DONE.json').exists():
            raise RuntimeError(f'{name} returned zero without DONE')
    write('recovery-v3-status.json', {'status': 'complete', 'supervisor_pid': os.getpid(),
        'completed': completed, 'time': time.time()})
except BaseException:
    failure = {'status': 'failed', 'supervisor_pid': os.getpid(), 'completed': completed,
        'time': time.time(), 'traceback': traceback.format_exc()}
    write('recovery-v3-FAILED.json', failure)
    write('recovery-v3-status.json', failure)
    raise
