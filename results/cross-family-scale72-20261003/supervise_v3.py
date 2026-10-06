"""Resume evaluation in an immutable successor; inherit verified training explicitly."""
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


def write(path, obj):
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(obj, indent=2) + '\n')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_deployment(root, expected):
    for name, sha256 in expected.items():
        path = root / name
        if not path.is_file() or digest(path) != sha256:
            raise RuntimeError(f'deployed source hash mismatch: {name}')


def gpu_admission():
    output = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,uuid,memory.free',
        '--format=csv,noheader,nounits'], text=True)
    rows = [[value.strip() for value in line.split(',')]
            for line in output.splitlines() if line.strip()]
    selected = {uuid for index, uuid, _ in rows if int(index) in range(4)}
    if len(selected) != 4:
        raise RuntimeError('four selected H100 GPUs are not present')
    for index, _, free in rows:
        if int(index) in range(4) and int(free) < 70 * 1024:
            raise RuntimeError(f'GPU{index} has less than 70 GiB free')
    processes = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name',
        '--format=csv,noheader,nounits'], text=True)
    for line in processes.splitlines():
        if line.split(',')[0].strip() in selected:
            raise RuntimeError('selected GPU occupied: ' + line)
    return {'gpus': rows, 'gpu_processes': processes}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-version', default='src-v2')
    parser.add_argument('--campaign', default='campaign-v3')
    args = parser.parse_args()
    for value in (args.source_version, args.campaign):
        if not value or '/' in value or '..' in value:
            raise ValueError('version names must be simple path components')
    source_root = ROOT / args.source_version
    campaign = ROOT / args.campaign
    manifest = json.loads((source_root / 'deployment-manifest.json').read_text())
    verify_deployment(source_root, manifest['files'])
    public = json.loads((ROOT / 'public-model-manifest.json').read_text())
    if not (ROOT / 'staging-DONE.json').is_file():
        raise RuntimeError('public model staging is incomplete')
    lock = (ROOT / 'h100-campaign.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = ROOT / f'{args.campaign}-supervisor.json'
    if receipt.exists():
        raise RuntimeError('supervisor receipt already exists; never duplicate')
    if not (campaign / 'prepare' / 'DONE.json').is_file():
        raise RuntimeError('CPU preparation must finish before GPU supervisor')
    recovery = json.loads((campaign / 'recovery.json').read_text())
    parent = ROOT / recovery['parent_campaign']
    if parent != ROOT / 'campaign-v2':
        raise RuntimeError('unexpected recovery parent')
    for field, path in {
        'parent_config_sha256': parent / 'config.json',
        'parent_prepare_done_sha256': parent / 'prepare/DONE.json',
        'parent_train_done_sha256': parent / 'train/DONE.json',
        'parent_smoke_done_sha256': parent / 'smoke/DONE.json',
        'parent_supervisor_sha256': ROOT / 'campaign-v2-supervisor.json',
        'parent_paired_cases_sha256': parent / 'development/paired-cases.json',
        'new_config_sha256': campaign / 'config.json',
        'new_prepare_done_sha256': campaign / 'prepare/DONE.json',
    }.items():
        if digest(path) != recovery[field]:
            raise RuntimeError('recovery provenance changed: ' + field)
    for name, expected in recovery['frozen_data_hashes'].items():
        if digest(parent / 'data' / name) != expected or digest(campaign / 'data' / name) != expected:
            raise RuntimeError('frozen data changed during recovery')
    parent_receipt = json.loads((ROOT / 'campaign-v2-supervisor.json').read_text())
    if parent_receipt['status'] != 'failed' or parent_receipt['stage'] != 'development':
        raise RuntimeError('parent is not the recorded failed evaluation')
    inherited = []
    for item in parent_receipt['completed'][:2]:
        if item['stage'] not in ('smoke', 'train') or item['exit_code'] != 0:
            raise RuntimeError('cannot inherit an incomplete stage')
        inherited.append({**item, 'execution': 'inherited', 'from_campaign': parent.name,
                          'done_sha256': digest(parent / item['stage'] / 'DONE.json')})
    if [item['stage'] for item in inherited] != ['smoke', 'train']:
        raise RuntimeError('wrong inherited stage order')
    state = {'pid': os.getpid(), 'time': time.time(), 'status': 'admission',
             'source_version': args.source_version, 'campaign': args.campaign,
             'source_manifest_sha256': digest(source_root / 'deployment-manifest.json'),
             'recovery_sha256': digest(campaign / 'recovery.json'), 'completed': inherited}
    write(receipt, state)
    try:
        state['admission'] = gpu_admission()
        base = [str(ROOT / 'runtime-v2/bin/python'), '-u', '-m',
                'router.research.real_kv_transfer.cross_family_scale72',
                '--source', public['source']['path'], '--target', public['target']['path'],
                '--output', str(campaign), '--excluded-identities',
                str(source_root / 'historical-excluded-identities.json')]
        env = {**os.environ, 'PYTHONPATH': str(source_root / 'research'),
               'CUDA_VISIBLE_DEVICES': '0,1,2,3', 'USE_TF': '0', 'USE_FLAX': '0',
               'TOKENIZERS_PARALLELISM': 'false',
               'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
               'OMP_NUM_THREADS': '8', 'MKL_NUM_THREADS': '8'}
        for stage in ('development', 'final'):
            verify_deployment(source_root, manifest['files'])
            if stage == 'final' and not (campaign / 'development/ACCEPTED.json').is_file():
                raise RuntimeError('final is forbidden without development acceptance')
            command = [*base, '--stage', stage]
            with (ROOT / f'{args.campaign}-{stage}.log').open('x') as log:
                child = subprocess.Popen(command, cwd=source_root, env=env,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    pass_fds=(lock.fileno(),))
                state.update(status='running', stage=stage, worker_pid=child.pid,
                             time=time.time(), command=command)
                write(receipt, state)
                code = child.wait()
            finished = {'stage': stage, 'worker_pid': child.pid, 'execution': 'new',
                        'exit_code': code, 'finished': time.time()}
            write(ROOT / f'{args.campaign}-{stage}-exit.json', finished)
            state['completed'].append(finished)
            if stage == 'development' and code == 2:
                state.update(status='development_rejected', time=time.time())
                write(receipt, state)
                return
            if code:
                raise RuntimeError(f'{stage} exited {code}; preserve evidence')
        state.update(status='complete', time=time.time())
        write(receipt, state)
    except BaseException as error:
        state.update(status='failed', time=time.time(), error=repr(error),
                     traceback=traceback.format_exc())
        write(receipt, state)
        raise


if __name__ == '__main__':
    main()
