"""One fixed sparse/dense comparison; preserve services and share the H100 mutex."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

ROOT = Path('/home/ubuntu/cross-family-sparse-scale32-20261002')
PREVIOUS = Path('/home/ubuntu/cross-family-speed-20261002')
OLD = Path('/home/ubuntu/cross-family-scale-20261001/campaign-32b-recovery-v1/32b-full-expandable-l6')
PYTHON = '/home/ubuntu/model-mesh-20260926/runtime/bin/python'
SOURCE = '/home/ubuntu/.cache/huggingface/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/d10aef7999a2b5ba950ab3974312feeedbfe0b77'
TARGET = '/home/ubuntu/cross-family-scale-20261001/models/models--Qwen--Qwen3-32B/snapshots/9216db5781bf21249d130ec9da846c4624c16137'
KNOWN_SERVICE_PIDS = {68068}
NAME = 'comparison-v2'
SOURCE_DIR = ROOT / 'src-v2'
BINDINGS_BYTES = (ROOT / 'protocol-bindings-v2.json').read_bytes()
if hashlib.sha256(BINDINGS_BYTES).hexdigest() != 'ca4f12ef0cf9599b4a3e3cd730957ce86f8b742b3472bb23e74880d8940d5c9b':
    raise RuntimeError('Frozen protocol bindings changed')
BINDINGS = json.loads(BINDINGS_BYTES)
FINAL_SHA = BINDINGS['final_sha256']
CHECKPOINT_SHA = 'b54d4d31709c269c5e4c6b2c03ff05a6acbf4cadf50b3c7bbb84311dcaf65174'
PRIOR_FINAL_SHA = '8dfc00ea64552ad43cb3d02bdf5dc7ff7509d91bba319416ac452684b34e2dd9'
own_lock = (ROOT / 'supervisor-v2.lock').open('a')
fcntl.flock(own_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
gpu_lock = (PREVIOUS / 'h100.lock').open('a')
mesh_path = Path('/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock')
mesh_lock = mesh_path.open('r+')
mesh_identity = os.fstat(mesh_lock.fileno())
if (mesh_identity.st_dev, mesh_identity.st_ino) != (64769, 30718008):
    raise RuntimeError('Existing shared mesh GPU lock identity changed')
locks = (gpu_lock, mesh_lock)


def acquire_all():
    acquired = []
    try:
        for stream in locks:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired.append(stream)
        return True
    except BlockingIOError:
        for stream in acquired:
            fcntl.flock(stream, fcntl.LOCK_UN)
        return False


def release_all():
    for stream in locks:
        fcntl.flock(stream, fcntl.LOCK_UN)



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
    enough = len(free) == 2 and free[0] >= 39 * 1024 and free[1] >= 60 * 1024
    return not unexpected and enough, {'unexpected_gpu_pids': unexpected, 'free_mib': free}


def verify_inputs():
    for path, expected in [(ROOT / 'final-cases.json', FINAL_SHA),
                           (PREVIOUS / 'final-cases.json', PRIOR_FINAL_SHA),
                           (OLD / 'best.pt', CHECKPOINT_SHA)]:
        if sha(path) != expected:
            raise RuntimeError(f'Frozen input changed: {path}')
    if sha(ROOT / 'REPAIR-v2.md') != BINDINGS['repair_plan_sha256']:
        raise RuntimeError('Frozen repair plan changed')
    if sha(ROOT / 'comparison-v1/FAILED.json') != BINDINGS['predecessor_failure_sha256'] or sha(ROOT / 'comparison-v1.exit.json') != BINDINGS['predecessor_exit_sha256']:
        raise RuntimeError('Predecessor failure evidence changed')
    if json.loads((ROOT / 'comparison-v1.exit.json').read_text())['exit_code'] != 1:
        raise RuntimeError('Predecessor did not fail as expected')
    if sha(ROOT / 'PLAN.md') != BINDINGS['plan_sha256']:
        raise RuntimeError('Frozen plan changed')
    manifest = json.loads((SOURCE_DIR / 'manifest.json').read_text())
    for relative, expected in manifest.items():
        if sha(SOURCE_DIR / relative) != expected:
            raise RuntimeError(f'Deployment differs from frozen manifest: {relative}')
    if sha(SOURCE_DIR / 'manifest.json') != BINDINGS['deployment_manifest_sha256']:
        raise RuntimeError('Frozen source manifest changed')


try:
    if (ROOT / NAME).exists() or (ROOT / f'{NAME}.log').exists():
        raise FileExistsError('Preserve existing attempt; no duplicate launch')
    verify_inputs()
    deadline = time.time() + 24 * 3600
    acquired = False
    last_state = None
    while True:
        acquired = acquire_all()
        ready, observation = admission()
        if acquired and ready:
            break
        if acquired:
            release_all()
            acquired = False
        state = {'status': 'waiting_for_gpu_admission', 'supervisor_pid': os.getpid(),
                 'shared_lock_acquired': acquired, 'observation': observation}
        if state != last_state:
            write('supervisor-v2-status.json', {**state, 'time': time.time()})
            last_state = state
        if time.time() > deadline:
            raise TimeoutError('No safe GPU admission within 24h; existing jobs preserved')
        time.sleep(30)
    verify_inputs()
    argv = [PYTHON, '-u', '-m', 'router.research.real_kv_transfer.cross_family_sparse_experiment',
            '--source', SOURCE, '--target', TARGET, '--checkpoint', str(OLD / 'best.pt'),
            '--original-manifest', str(OLD), '--prior-final-cases', str(PREVIOUS / 'final-cases.json'),
            '--final-cases', str(ROOT / 'final-cases.json'), '--output', str(ROOT / NAME),
            '--source-device', 'cuda:0', '--mapper-device', 'cuda:0', '--target-device', 'cuda:1',
            '--dev-count', '2', '--final-count', '64', '--timing-repeats', '3',
            '--expected-step', '512', '--target-first-gpu-layers', '6', '--layer-chunk-size', '8',
            '--target-revision', '9216db5781bf21249d130ec9da846c4624c16137']
    env = dict(os.environ, USE_TF='0', TOKENIZERS_PARALLELISM='false',
               PYTHONPATH=str(SOURCE_DIR / 'research'),
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', TORCHINDUCTOR_COMPILE_THREADS='4')
    with (ROOT / f'{NAME}.log').open('x') as log:
        child = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True,
                                 pass_fds=tuple(stream.fileno() for stream in locks))
        entry = {'name': NAME, 'pid': child.pid, 'argv': argv, 'started': time.time(),
                 'admission': observation, 'final_cases_sha256': FINAL_SHA,
                 'checkpoint_sha256': CHECKPOINT_SHA,
                 'deployment_manifest_sha256': sha(SOURCE_DIR / 'manifest.json')}
        write('supervisor-v2-status.json', {'status': 'running', 'supervisor_pid': os.getpid(),
                                          'current': entry})
        code = child.wait()
    release_all()
    entry.update(exit_code=code, finished=time.time())
    write(f'{NAME}.exit.json', entry)
    if code or not (ROOT / NAME / 'DONE.json').exists():
        raise RuntimeError(f'{NAME} failed (exit {code}); preserve evidence')
    write('supervisor-v2-status.json', {'status': 'complete', 'supervisor_pid': os.getpid(),
                                      'completed': entry, 'time': time.time()})
except BaseException:
    failure = {'status': 'failed', 'supervisor_pid': os.getpid(), 'time': time.time(),
               'traceback': traceback.format_exc()}
    write('supervisor-v2-FAILED.json', failure)
    write('supervisor-v2-status.json', failure)
    raise
