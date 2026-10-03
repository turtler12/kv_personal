"""Execute the authorized independent 14B then 32B experiments sequentially."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

ROOT = Path('/home/ubuntu/cross-family-scale-20261001')
PYTHON = '/home/ubuntu/model-mesh-20260926/runtime/bin/python'
SOURCE = '/home/ubuntu/.cache/huggingface/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/d10aef7999a2b5ba950ab3974312feeedbfe0b77'
TARGETS = {
    '14B': str(ROOT/'models/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18'),
    '32B': str(ROOT/'models/models--Qwen--Qwen3-32B/snapshots/9216db5781bf21249d130ec9da846c4624c16137'),
}

def write(path, value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', required=True)
    parser.add_argument('--pilot', required=True)
    parser.add_argument('--campaign', required=True)
    args = parser.parse_args()
    for value in (args.version, args.pilot, args.campaign):
        if not value or '/' in value or '..' in value:
            raise ValueError('names must be simple path components')
    lock = (ROOT/'campaign.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    campaign = ROOT/args.campaign
    campaign.mkdir(exist_ok=False)
    state = {'time': time.time(), 'pid': os.getpid(), 'source_version': args.version,
             'prerequisite_pilot': args.pilot, 'completed': [], 'status': 'starting'}
    write(campaign/'status.json', state)
    try:
        pilot = ROOT/args.pilot
        if not (pilot/'DONE.json').exists() or (pilot/'FAILED.json').exists():
            raise RuntimeError('14B pilot must finish validly before full campaign')
        env = os.environ.copy()
        env.update(PYTHONPATH=str(ROOT/args.version/'research'), USE_TF='0', TOKENIZERS_PARALLELISM='false')
        jobs = [
            ('14b-full', '14B', ['--seed','202610010']),
            ('32b-pilot', '32B', ['--seed','202610120','--train-count','4','--dev-count','2',
             '--test-count','4','--warmup-count','2','--buckets','128','1024','--steps','8',
             '--eval-every','8','--benchmark-count','2','--benchmark-repeats','1',
             '--target-first-gpu-layers','6']),
            ('32b-full', '32B', ['--seed','202610020','--target-first-gpu-layers','6']),
        ]
        for name, target, extra in jobs:
            output = campaign/name
            argv = [PYTHON,'-u','-m','router.research.real_kv_transfer.cross_family_scale',
                    '--source',SOURCE,'--target',TARGETS[target],'--output',str(output),*extra]
            launch = {'name':name,'time':time.time(),'argv':argv,'pid':None}
            state.update(status='running',current=launch,time=time.time())
            write(campaign/'status.json', state)
            with (campaign/(name+'.log')).open('x') as log:
                process = subprocess.Popen(argv,cwd=ROOT/args.version,env=env,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                launch['pid'] = process.pid
                write(campaign/(name+'-launch.json'), launch)
                write(campaign/'status.json', state)
                code = process.wait()
            finished = {**launch,'exit_code':code,'finished':time.time()}
            write(campaign/(name+'-exit.json'), finished)
            if code or not (output/'DONE.json').exists() or (output/'FAILED.json').exists():
                raise RuntimeError(f'{name} runtime failed (exit={code}); preserve evidence and stop queue')
            done = json.loads((output/'DONE.json').read_text())
            finished['quality_passed'] = done['quality'].get('passed',False)
            state['completed'].append(finished)
            state.update(status='between_runs',time=time.time())
            write(campaign/'status.json', state)
        state.update(status='complete',time=time.time())
        write(campaign/'status.json',state)
        write(campaign/'DONE.json',state)
    except BaseException as error:
        state.update(status='failed',error=repr(error),traceback=traceback.format_exc(),time=time.time())
        write(campaign/'status.json',state)
        write(campaign/'FAILED.json',state)
        raise

if __name__ == '__main__':
    main()
