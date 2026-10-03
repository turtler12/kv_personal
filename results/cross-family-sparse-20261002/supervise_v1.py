"""One fixed sparse/dense comparison; preserve services and share the H100 mutex."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

ROOT = Path('/home/ubuntu/cross-family-sparse-20261002')
PREVIOUS = Path('/home/ubuntu/cross-family-speed-20261002')
OLD = Path('/home/ubuntu/cross-family-scale-20261001/campaign-v2/14b-full')
PYTHON = '/home/ubuntu/model-mesh-20260926/runtime/bin/python'
SOURCE = '/home/ubuntu/.cache/huggingface/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/d10aef7999a2b5ba950ab3974312feeedbfe0b77'
TARGET = '/home/ubuntu/cross-family-scale-20261001/models/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18'
KNOWN_SERVICE_PIDS = {68068}
NAME = 'comparison-v1'
SOURCE_DIR = ROOT / 'src-v1'
FINAL_SHA = '80ce0f6860030c9c8550485086e466bcbf264e264c16aad3237309fb86ccd7b1'
CHECKPOINT_SHA = 'e1d56d4d36e15c9e5b1d7c11dbda4606bc6610747048e00274b04cfad132e0c5'
PRIOR_FINAL_SHA = '8dfc00ea64552ad43cb3d02bdf5dc7ff7509d91bba319416ac452684b34e2dd9'
own_lock = (ROOT / 'supervisor-v1.lock').open('a')
fcntl.flock(own_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
gpu_lock = (PREVIOUS / 'h100.lock').open('a')


def write(name, value):
    path = ROOT / name
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def admission():
    process_lines = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'
    ], text=True).splitlines()
    pids = {int(value.strip()) for value in process_lines if value.strip()}
    unexpected = sorted(pids - KNOWN_SERVICE_PIDS)
    free = [int(value) for value in subprocess.check_output([
        'nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'
    ], text=True).splitlines()]
    enough = len(free) == 2 and free[0] >= 26 * 1024 and free[1] >= 34 * 1024
    return not unexpected and enough, {'unexpected_gpu_pids': unexpected, 'free_mib': free}


try:
    if (ROOT / NAME).exists() or (ROOT / f'{NAME}.log').exists():
        raise FileExistsError('Preserve existing attempt; no duplicate launch')
    for path, expected in [(ROOT / 'final-cases.json', FINAL_SHA),
                           (PREVIOUS / 'final-cases.json', PRIOR_FINAL_SHA),
                           (OLD / 'best.pt', CHECKPOINT_SHA)]:
        if sha(path) != expected:
            raise RuntimeError(f'Frozen input changed: {path}')
    manifest = json.loads((SOURCE_DIR / 'manifest.json').read_text())
    for relative, expected in manifest.items():
        if sha(SOURCE_DIR / relative) != expected:
            raise RuntimeError(f'Deployment differs from frozen manifest: {relative}')
    deadline = time.time() + 24 * 3600
    acquired = False
    last_state = None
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
        state = {'status': 'waiting_for_gpu_admission', 'supervisor_pid': os.getpid(),
                 'shared_lock_acquired': acquired, 'observation': observation}
        if state != last_state:
            write('supervisor-v1-status.json', {**state, 'time': time.time()})
            last_state = state
        if time.time() > deadline:
            raise TimeoutError('No safe GPU admission within 24h; existing jobs preserved')
        time.sleep(30)
    argv = [PYTHON, '-u', '-m', 'router.research.real_kv_transfer.cross_family_sparse_experiment',
            '--source', SOURCE, '--target', TARGET, '--checkpoint', str(OLD / 'best.pt'),
            '--original-manifest', str(OLD), '--prior-final-cases', str(PREVIOUS / 'final-cases.json'),
            '--final-cases', str(ROOT / 'final-cases.json'), '--output', str(ROOT / NAME),
            '--source-device', 'cuda:0', '--mapper-device', 'cuda:0', '--target-device', 'cuda:1',
            '--dev-count', '2', '--final-count', '64', '--timing-repeats', '3']
    env = dict(os.environ, USE_TF='0', TOKENIZERS_PARALLELISM='false',
               PYTHONPATH=str(SOURCE_DIR / 'research'),
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', TORCHINDUCTOR_COMPILE_THREADS='4')
    with (ROOT / f'{NAME}.log').open('x') as log:
        child = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True,
                                 pass_fds=(gpu_lock.fileno(),))
        entry = {'name': NAME, 'pid': child.pid, 'argv': argv, 'started': time.time(),
                 'admission': observation, 'final_cases_sha256': FINAL_SHA,
                 'checkpoint_sha256': CHECKPOINT_SHA,
                 'deployment_manifest_sha256': sha(SOURCE_DIR / 'manifest.json')}
        write('supervisor-v1-status.json', {'status': 'running', 'supervisor_pid': os.getpid(),
                                          'current': entry})
        code = child.wait()
    entry.update(exit_code=code, finished=time.time())
    write(f'{NAME}.exit.json', entry)
    if code or not (ROOT / NAME / 'DONE.json').exists():
        raise RuntimeError(f'{NAME} failed (exit {code}); preserve evidence')
    write('supervisor-v1-status.json', {'status': 'complete', 'supervisor_pid': os.getpid(),
                                      'completed': entry, 'time': time.time()})
except BaseException:
    failure = {'status': 'failed', 'supervisor_pid': os.getpid(), 'time': time.time(),
               'traceback': traceback.format_exc()}
    write('supervisor-v1-FAILED.json', failure)
    write('supervisor-v1-status.json', failure)
    raise
