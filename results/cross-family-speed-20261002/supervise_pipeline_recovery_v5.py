"""Run development memory preflight and pipeline recovery without competing with other jobs."""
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
own_lock = (ROOT / 'pipeline-recovery-v5.lock').open('a')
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
    if (ROOT / 'pipeline-v5').exists():
        raise FileExistsError('Preserve prior pipeline-v5; no duplicate launch')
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
    write('pipeline-recovery-v5-protocol.json', {
        'parent_attempt': 'pipeline-v3', 'unrun_source_predecessor': 'src-v4', 'serial_screening_selection': selection,
        'pipeline_selection': 'Selected by the runner on the original development split only',
        'selection_sha256': selection_sha,
        'final_cases_sha256': final_sha,
        'repair': 'Retire completed asynchronous request buffers before comparison arms; retain reviewed v4 lookahead and batched P2P changes; frozen final protocol unchanged',
        'known_service_pids': sorted(KNOWN_SERVICE_PIDS),
    })
    common = ['--source', SOURCE, '--target', TARGET, '--checkpoint', str(OLD / 'best.pt'),
        '--original-manifest', str(OLD), '--final-cases', str(ROOT / 'final-cases.json'),
        '--source-device', 'cuda:0', '--mapper-device', 'cuda:0', '--target-device', 'cuda:1',
        '--dev-count', '2', '--final-count', '64', '--timing-repeats', '3']
    stages = [('pipeline-memory-v5', None, []), ('pipeline-v5', 'router.research.real_kv_transfer.cross_family_pipeline_experiment', ['--stage', 'all'])]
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
            failure_path = ROOT / 'pipeline-v3/FAILED.json'
            inspected_failure = hashlib.sha256(failure_path.read_bytes()).hexdigest() == '0d14023ae097199e7bfd621291bd1700a89a5cab225ccff53124020eb5e16d03'
            predecessor_exit = json.loads((ROOT / 'pipeline-v3.exit.json').read_text())
            predecessor_done = inspected_failure and predecessor_exit['exit_code'] == 1
            if name == 'pipeline-v5':
                predecessor_done = predecessor_done and (ROOT / 'pipeline-memory-v5/DONE.json').exists()
            ready, observation = admission()
            observation['predecessor_done'] = predecessor_done
            if acquired and ready and predecessor_done:
                break
            state = {'status': 'waiting_for_gpu_admission', 'next': name,
                'supervisor_pid': os.getpid(), 'shared_lock_acquired': acquired,
                'observation': observation, 'completed': completed}
            if state != last_state:
                write('pipeline-recovery-v5-status.json', {**state, 'time': time.time()})
                last_state = state
            if time.time() > deadline:
                raise TimeoutError('No safe GPU admission in 24 hours; no existing jobs stopped')
            time.sleep(30)
        entrypoint = ['-m', module] if module else [str(ROOT / 'pipeline_memory_preflight_v5.py')]
        argv = [PYTHON, '-u', *entrypoint, *common, '--output', str(ROOT / name), *extra]
        env = dict(os.environ, USE_TF='0', TOKENIZERS_PARALLELISM='false',
            PYTHONPATH=str(ROOT / 'src-v5/research'),
            PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
            OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', TORCHINDUCTOR_COMPILE_THREADS='4')
        with (ROOT / f'{name}.log').open('x') as log:
            child = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True, pass_fds=(gpu_lock.fileno(),))
            entry = {'name': name, 'pid': child.pid, 'argv': argv,
                'started': time.time(), 'admission': observation}
            write('pipeline-recovery-v5-status.json', {'status': 'running', 'supervisor_pid': os.getpid(),
                'current': entry, 'completed': completed})
            code = child.wait()
        entry.update(exit_code=code, finished=time.time())
        completed.append(entry)
        write(f'{name}.exit.json', entry)
        if code != 0:
            raise RuntimeError(f'{name} failed with exit {code}; preserve and inspect evidence')
        if not (ROOT / name / 'DONE.json').exists():
            raise RuntimeError(f'{name} returned zero without DONE')
    write('pipeline-recovery-v5-status.json', {'status': 'complete', 'supervisor_pid': os.getpid(),
        'completed': completed, 'time': time.time()})
except BaseException:
    failure = {'status': 'failed', 'supervisor_pid': os.getpid(), 'completed': completed,
        'time': time.time(), 'traceback': traceback.format_exc()}
    write('pipeline-recovery-v5-FAILED.json', failure)
    write('pipeline-recovery-v5-status.json', failure)
    raise
