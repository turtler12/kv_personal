"""Admit optimization only after the protected original campaign releases GPUs."""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import time
import traceback

ROOT = Path('/home/ubuntu/cross-family-speed-20261002')
OLD = Path('/home/ubuntu/cross-family-scale-20261001/campaign-v2/14b-full')
PROTECTED = Path('/home/ubuntu/cross-family-scale-20261001/campaign-32b-recovery-v1/32b-full-expandable-l6')
PYTHON = '/home/ubuntu/model-mesh-20260926/runtime/bin/python'
SOURCE = '/home/ubuntu/.cache/huggingface/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/d10aef7999a2b5ba950ab3974312feeedbfe0b77'
TARGET = '/home/ubuntu/cross-family-scale-20261001/models/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18'
lock = (ROOT/'h100.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

def write(name, value):
    path = ROOT/name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    tmp.replace(path)

def admit():
    if (PROTECTED/'FAILED.json').exists():
        raise RuntimeError('protected32B campaign failed; inspect before new GPU admission')
    if not (PROTECTED/'DONE.json').exists():
        return False
    cmd = Path('/proc/394220/cmdline')
    if cmd.exists() and str(PROTECTED).encode() in cmd.read_bytes():
        return False
    free = [int(v) for v in subprocess.check_output([
        'nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'
    ],text=True).splitlines()]
    return len(free)==2 and free[0]>=26*1024 and free[1]>=34*1024

completed = []
try:
    write('h100-status.json', {'status':'waiting_for_original32B', 'pid':os.getpid(), 'time':time.time()})
    deadline = time.time()+7200
    while not admit():
        if time.time()>deadline:
            raise TimeoutError('GPU admission did not become safe within2hours')
        time.sleep(30)
    common = ['--source',SOURCE,'--target',TARGET,'--checkpoint',str(OLD/'best.pt'),
        '--original-manifest',str(OLD),'--final-cases',str(ROOT/'final-cases.json'),
        '--source-device','cuda:0','--mapper-device','cuda:0','--target-device','cuda:1',
        '--dev-count','2','--final-count','64','--timing-repeats','3']
    stages = [
        ('serial-v1','router.research.real_kv_transfer.cross_family_speed_experiments',
            ['--stage','all','--length-count','4','--profile-count','1']),
    ]
    for name,module,extra in stages:
        if (ROOT/name).exists():
            raise FileExistsError(f'preserve prior attempt:{ROOT/name}')
        argv=[PYTHON,'-u','-m',module,*common,'--output',str(ROOT/name),*extra]
        env=dict(os.environ,USE_TF='0',TOKENIZERS_PARALLELISM='false',
            PYTHONPATH=str(ROOT/'src-v1/research'),
            PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
            OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',TORCHINDUCTOR_COMPILE_THREADS='4')
        with (ROOT/f'{name}.log').open('x') as log:
            child=subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,start_new_session=True)
            entry={'name':name,'pid':child.pid,'argv':argv,'started':time.time()}
            write('h100-status.json',{'status':'running','pid':os.getpid(),'current':entry,'completed':completed})
            code=child.wait()
        entry.update(exit_code=code,finished=time.time())
        completed.append(entry)
        write(f'{name}.exit.json',entry)
        if code!=0:
            raise RuntimeError(f'{name} failed with exit{code}; preserved evidence')
    write('h100-status.json',{'status':'complete','pid':os.getpid(),'completed':completed})
except BaseException:
    write('h100-supervisor-FAILED.json',{'time':time.time(),'completed':completed,'traceback':traceback.format_exc()})
    raise
