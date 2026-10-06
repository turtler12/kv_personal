"""Run the immutable paired-training 72B campaign after CPU preparation."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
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
    memory = {line.split(':')[0]: int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()}
    disk_free = shutil.disk_usage(ROOT).free
    if memory['MemAvailable'] < 300 * 1024**3 or disk_free < 300 * 1024**3:
        raise RuntimeError('paired captures require 300 GiB available host RAM and disk')
    return {'gpus': rows, 'gpu_processes': processes, 'host_memory_available_bytes': memory['MemAvailable'], 'disk_free_bytes': disk_free}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-version', default='src-v4')
    parser.add_argument('--campaign', default='campaign-v5')
    args = parser.parse_args()
    for value in (args.source_version, args.campaign):
        if not value or '/' in value or '..' in value:
            raise ValueError('version names must be simple path components')
    source_root = ROOT / args.source_version
    campaign = ROOT / args.campaign
    manifest = json.loads((source_root / 'deployment-manifest.json').read_text())
    if manifest.get('version') != args.source_version:
        raise RuntimeError('source manifest version differs from requested deployment')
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
    iteration = json.loads((campaign / 'iteration.json').read_text())
    if iteration.get('parent_campaign') != 'campaign-v4':
        raise RuntimeError('unexpected paired-training parent')
    if (
        iteration.get('schema_version') != 'scale72-paired-training/v1'
        or iteration.get('changed_source_modules') != ['cross_family_scale.py', 'cross_family_scale72.py']
        or iteration.get('scientific_change') != 'paired original and counterfactual training; same 512-update budget'
        or iteration.get('training_initialization') != 'fresh ridge fit and fresh AdamW; no checkpoint warm-start'
        or iteration.get('evaluation_data_byte_identical') != ['train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json']
        or iteration.get('final_has_not_run') is not True
    ):
        raise RuntimeError('paired training declaration differs from the frozen protocol')
    parent = ROOT / 'campaign-v4'
    for field, path in {
        'parent_config_sha256': parent / 'config.json',
        'parent_verdict_sha256': parent / 'development/REJECTED.json',
        'parent_supervisor_sha256': ROOT / 'campaign-v4-supervisor.json',
        'parent_independent_audit_sha256': source_root / 'independent-development-validation-v4.json',
        'new_config_sha256': campaign / 'config.json',
        'new_prepare_done_sha256': campaign / 'prepare/DONE.json',
    }.items():
        if digest(path) != iteration[field]:
            raise RuntimeError('iteration provenance changed: ' + field)
    for name, expected in iteration['new_data_hashes'].items():
        if digest(campaign / 'data' / name) != expected:
            raise RuntimeError('prepared iteration data changed: ' + name)
    for name in iteration['evaluation_data_byte_identical']:
        if digest(parent / 'data' / name) != digest(campaign / 'data' / name):
            raise RuntimeError('frozen evaluation changed: ' + name)
    if (parent / 'final').exists():
        raise RuntimeError('parent final must remain unused')
    if iteration['inherited_stages'] or iteration['new_stages'] != ['smoke', 'train', 'development', 'final']:
        raise RuntimeError('all GPU stages must execute fresh')
    audit_path = campaign / 'prepare/independent-tokenizer-audit.json'
    audit = json.loads(audit_path.read_text())
    if not audit.get('validation_passed') or audit.get('config_sha256') != digest(campaign / 'config.json'):
        raise RuntimeError('independent CPU tokenizer audit must pass before GPU work')
    if (
        audit.get('gpu_used') is not False
        or audit.get('iteration_sha256') != digest(campaign / 'iteration.json')
        or audit.get('derived_counterfactual_cases') != 512
        or audit.get('questions_per_update') != 16
        or audit.get('supervised_tokens_per_update') != 32
    ):
        raise RuntimeError('CPU audit differs from the paired training shape')
    derived = campaign / 'prepare/derived-counterfactual-cases.json'
    if audit.get('derived_counterfactual_sha256') != digest(derived) or audit.get('total_training_contexts') != 1024:
        raise RuntimeError('paired training contexts must be frozen and independently audited')
    state = {'pid': os.getpid(), 'time': time.time(), 'status': 'admission',
             'source_version': args.source_version, 'campaign': args.campaign,
             'source_manifest_sha256': digest(source_root / 'deployment-manifest.json'),
             'iteration_sha256': digest(campaign / 'iteration.json'),
             'prepare_audit_sha256': digest(audit_path),
             'completed': []}
    write(receipt, state)
    try:
        state['admission'] = gpu_admission()
        base = [str(ROOT / 'runtime-v2/bin/python'), '-u', '-m',
                'router.research.real_kv_transfer.cross_family_scale72',
                '--source', public['source']['path'], '--target', public['target']['path'],
                '--output', str(campaign), '--excluded-identities',
                str(source_root / 'historical-excluded-identities.json'),
                '--train-count', '128', '--paired-counterfactual-training']
        env = {**os.environ, 'PYTHONPATH': str(source_root / 'research'),
               'CUDA_VISIBLE_DEVICES': '0,1,2,3', 'USE_TF': '0', 'USE_FLAX': '0',
               'TOKENIZERS_PARALLELISM': 'false',
               'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
               'OMP_NUM_THREADS': '8', 'MKL_NUM_THREADS': '8'}
        for stage in ('smoke', 'train', 'development', 'final'):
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
