"""Launch one immutable, development-only precision diagnostic under the GPU lock."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')
MANIFEST_SHA = '56d292f005b91eee1df18e64633368fe6caf26e199726a87d8ff13d33cbcda33'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--script-sha256', required=True)
    args = parser.parse_args()
    source = ROOT / 'src-v6'
    script = ROOT / 'diagnostics-v2/diagnose_v7_precision_v1.py'
    output = ROOT / 'precision-diagnostic-v2'
    receipt = ROOT / 'precision-diagnostic-v2-supervisor.json'
    lock = (ROOT / 'h100-campaign.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    if any(path.exists() for path in (
        receipt, output, ROOT / 'precision-diagnostic-v2-exit.json',
        ROOT / 'precision-diagnostic-v2.log',
    )):
        raise RuntimeError('diagnostic already exists; never duplicate')
    if sha(script) != args.script_sha256:
        raise RuntimeError('diagnostic source changed')
    manifest_path = source / 'deployment-manifest.json'
    if sha(manifest_path) != MANIFEST_SHA:
        raise RuntimeError('campaign source manifest changed')
    for name, expected in json.loads(manifest_path.read_text())['files'].items():
        if sha(source / name) != expected:
            raise RuntimeError('campaign source changed: ' + name)
    parent = json.loads((ROOT / 'campaign-v7-supervisor.json').read_text())
    if parent['status'] != 'development_rejected' or (ROOT / 'campaign-v7/final').exists():
        raise RuntimeError('expected rejected development with untouched final')
    if sha(ROOT / 'campaign-v7/development/REJECTED.json') != '93b84a561e3625bdeb67e025c2086e806837de1bd59bd02cad9714f992dfbc10':
        raise RuntimeError('parent rejection differs')
    state = {'pid': os.getpid(), 'time': time.time(), 'status': 'admission',
             'purpose': 'development-only diagnosis; no final or fair timing claim',
             'script_sha256': args.script_sha256, 'source_manifest_sha256': MANIFEST_SHA}
    write(receipt, state)
    try:
        gpu_text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free',
                                           '--format=csv,noheader,nounits'], text=True)
        gpus = [[x.strip() for x in line.split(',')] for line in gpu_text.splitlines()]
        selected = {uuid for index, uuid, free in gpus if int(index) in range(4)}
        if len(selected) != 4 or any(int(free) < 70 * 1024 for index, _, free in gpus if int(index) in range(4)):
            raise RuntimeError('selected four GPUs are not free')
        processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name',
                                            '--format=csv,noheader,nounits'], text=True)
        if any(line.split(',')[0].strip() in selected for line in processes.splitlines()):
            raise RuntimeError('an existing process occupies selected GPUs')
        state['admission'] = {'gpus': gpus, 'gpu_processes': processes}
        command = [str(ROOT / 'runtime-v2/bin/python'), '-u', str(script),
                   '--root', str(ROOT), '--output', str(output)]
        env = {**os.environ, 'PYTHONPATH': str(source / 'research'),
               'CUDA_VISIBLE_DEVICES': '0,1,2,3', 'USE_TF': '0', 'USE_FLAX': '0',
               'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '8', 'MKL_NUM_THREADS': '8',
               'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}
        with (ROOT / 'precision-diagnostic-v2.log').open('x') as log:
            child = subprocess.Popen(command, cwd=source, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            state.update(status='running', worker_pid=child.pid, command=command, time=time.time())
            write(receipt, state)
            code = child.wait()
        with (ROOT / 'precision-diagnostic-v2-exit.json').open('x') as stream:
            json.dump({'exit_code': code, 'finished': time.time(), 'worker_pid': child.pid}, stream)
            stream.write('\n')
        if code == 0 and not (output / 'DONE.json').is_file():
            raise RuntimeError('diagnostic exited zero without completion evidence')
        state.update(status='complete' if code == 0 else 'failed', exit_code=code, time=time.time())
        write(receipt, state)
    except Exception:
        state.update(status='failed', traceback=traceback.format_exc(), time=time.time())
        write(receipt, state)
        raise


if __name__ == '__main__':
    main()
