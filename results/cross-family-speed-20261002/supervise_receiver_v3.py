"""Sequential, separately isolated public-model receiver experiments."""
from pathlib import Path
import fcntl
import json
import os
import signal
import subprocess
import time
import traceback

ROOT = Path('/home/ubuntu/cross-family-speed-20261002')
PYTHON = '/home/ubuntu/model-mesh-20260926/runtime/bin/python'
lock = (ROOT / 'receiver.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

def write(name, value):
    p = ROOT / name
    temp = p.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(p)

completed = []
try:
    models = json.loads((ROOT / 'models-ready.json').read_text())['models']
    for mode, method in [('eager','dynamic'), ('eager','static_reuse'), ('compile','dynamic'), ('compile','static'), ('compile','static_reuse')]:
        name = f'receiver-{mode}-{method}-v3'
        output = ROOT / name
        if output.exists():
            raise FileExistsError(f'preserve prior attempt: {output}')
        free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).splitlines()[0])
        if free < 35000:
            raise RuntimeError(f'need35,000MiB free before admission, found{free}')
        argv = [PYTHON, '-u', '-m', 'router.research.real_kv_transfer.cross_family_receiver_speed',
            '--target', models['target']['path'], '--output', str(output),
            '--cases', str(ROOT/'receiver-cases.json'), '--count', '1',
            '--methods', method, '--repeats', '5', '--warmups', '2', '--mode', mode, '--device', 'cuda:0', '--profile']
        env = dict(os.environ, USE_TF='0', TOKENIZERS_PARALLELISM='false',
            PYTHONPATH=str(ROOT/'receiver-src-v3/research'),
            OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', TORCHINDUCTOR_COMPILE_THREADS='4',
            PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        with (ROOT/f'{name}.log').open('x') as log:
            child = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True)
            entry = {'name': name, 'argv': argv, 'pid': child.pid, 'started': time.time()}
            write('receiver-status.json', {'status':'running', 'supervisor_pid':os.getpid(), 'current':entry, 'completed':completed})
            try:
                code = child.wait(timeout=1800)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                code = 124
            entry.update(exit_code=code, finished=time.time())
            completed.append(entry)
            write(f'{name}.exit.json', entry)
    write('receiver-status.json', {'status':'complete', 'supervisor_pid':os.getpid(), 'completed':completed})
except BaseException:
    write('receiver-supervisor-FAILED.json', {'time':time.time(), 'completed':completed, 'traceback':traceback.format_exc()})
    raise
