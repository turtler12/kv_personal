"""Run the immutable FP64-ridge successor only after all CPU evidence is present."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')
DATA_NAMES = ['train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json']
PARENT_PREFILL_SHA256 = '542ba2ee0813eac1f519889013205e83db3e19f28d3ab3f5c18e0919fda2f399'
PREFILL_MANIFEST_PATH = 'research/router/research/real_kv_transfer/cross_family_prefill.py'
RIDGE_POLICY = {
    'normalization': 'fp32', 'accumulation': 'fp64',
    'statistics': 'normalized_by_rows', 'solve': 'fp64_cholesky',
    'chunk_rows': 8192, 'state_dtype': 'fp32',
    'regularization_objective_unchanged': True,
}
DIAGNOSTIC_AUDIT_SCHEMA = 'independent-scale72-ridge-diagnostic-validation/v1'
DIAGNOSTIC_AUDIT = ROOT / 'independent-ridge-diagnostic-v1-validation.json'
DIAGNOSTIC_FILES = {
    'ridge_diagnostic_done_sha256': ROOT / 'ridge-diagnostic-v1/DONE.json',
    'ridge_diagnostic_result_sha256': ROOT / 'ridge-diagnostic-v1/result.json',
    'ridge_diagnostic_supervisor_sha256': ROOT / 'ridge-diagnostic-v1-supervisor.json',
    'ridge_diagnostic_exit_sha256': ROOT / 'ridge-diagnostic-v1-exit.json',
}


def write(path, obj):
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify_deployment(root, expected):
    for name, sha256 in expected.items():
        path = root / name
        if not path.is_file() or digest(path) != sha256:
            raise RuntimeError(f'deployed source hash mismatch: {name}')


def require_ridge_diagnostic():
    """Return immutable hashes after a separate audit proved the numerical claim."""
    audit = read(DIAGNOSTIC_AUDIT)
    if audit.get('schema_version') != DIAGNOSTIC_AUDIT_SCHEMA:
        raise RuntimeError('independent ridge diagnostic audit schema differs')
    for key in ('validation_passed', 'numerical_defect_confirmed', 'fp64_repair_supported'):
        if audit.get(key) is not True:
            raise RuntimeError('independent ridge diagnostic has not established ' + key)
    audit_names = {
        'ridge_diagnostic_done_sha256': 'done',
        'ridge_diagnostic_result_sha256': 'result',
        'ridge_diagnostic_supervisor_sha256': 'supervisor_receipt',
        'ridge_diagnostic_exit_sha256': 'exit_receipt',
    }
    for field, path in DIAGNOSTIC_FILES.items():
        if not path.is_file() or audit.get('artifact_sha256', {}).get(audit_names[field]) != digest(path):
            raise RuntimeError('independent ridge diagnostic binding differs: ' + field)
    done, result = read(DIAGNOSTIC_FILES['ridge_diagnostic_done_sha256']), read(DIAGNOSTIC_FILES['ridge_diagnostic_result_sha256'])
    receipt, exit_receipt = read(DIAGNOSTIC_FILES['ridge_diagnostic_supervisor_sha256']), read(DIAGNOSTIC_FILES['ridge_diagnostic_exit_sha256'])
    if done.get('result_sha256') != digest(DIAGNOSTIC_FILES['ridge_diagnostic_result_sha256']):
        raise RuntimeError('ridge diagnostic DONE does not bind its result')
    if receipt.get('status') != 'complete' or receipt.get('exit_code') != 0 or exit_receipt.get('exit_code') != 0:
        raise RuntimeError('ridge diagnostic did not complete successfully')
    if result.get('schema_version') != 'cross-family-scale72-ridge-diagnostic/v1':
        raise RuntimeError('ridge diagnostic result schema differs')
    return {'ridge_diagnostic_independent_audit_sha256': digest(DIAGNOSTIC_AUDIT),
            **{field: digest(path) for field, path in DIAGNOSTIC_FILES.items()}}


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
    memory = {line.split(':')[0]: int(line.split()[1]) * 1024
              for line in Path('/proc/meminfo').read_text().splitlines()}
    disk_free = shutil.disk_usage(ROOT).free
    if memory['MemAvailable'] < 300 * 1024**3 or disk_free < 300 * 1024**3:
        raise RuntimeError('paired captures require 300 GiB available host RAM and disk')
    return {'gpus': rows, 'gpu_processes': processes,
            'host_memory_available_bytes': memory['MemAvailable'], 'disk_free_bytes': disk_free}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-version', default='src-v5')
    parser.add_argument('--campaign', default='campaign-v6')
    args = parser.parse_args()
    for value in (args.source_version, args.campaign):
        if not value or '/' in value or '..' in value:
            raise ValueError('version names must be simple path components')
    source_root, campaign = ROOT / args.source_version, ROOT / args.campaign
    manifest = read(source_root / 'deployment-manifest.json')
    if manifest.get('version') != args.source_version:
        raise RuntimeError('source manifest version differs from requested deployment')
    verify_deployment(source_root, manifest['files'])
    public = read(ROOT / 'public-model-manifest.json')
    if not (ROOT / 'staging-DONE.json').is_file():
        raise RuntimeError('public model staging is incomplete')
    lock = (ROOT / 'h100-campaign.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt_path = ROOT / f'{args.campaign}-supervisor.json'
    if receipt_path.exists():
        raise RuntimeError('supervisor receipt already exists; never duplicate')
    if not (campaign / 'prepare/DONE.json').is_file():
        raise RuntimeError('CPU preparation must finish before GPU supervisor')
    diagnostic_hashes = require_ridge_diagnostic()
    iteration = read(campaign / 'iteration.json')
    expected_iteration = {
        'schema_version': 'scale72-fp64-ridge/v1', 'parent_campaign': 'campaign-v5',
        'changed_source_modules': ['cross_family_prefill.py', 'cross_family_scale72.py'],
        'added_source_hash_keys': ['cross_family_prefill.py'],
        'parent_prefill_source_sha256': PARENT_PREFILL_SHA256, 'ridge_fit_policy': RIDGE_POLICY,
        'scientific_change': 'FP64 ridge accumulation and solve; same objective and paired training',
        'training_initialization': 'fresh ridge fit and fresh AdamW; no checkpoint warm-start',
        'evaluation_data_byte_identical': DATA_NAMES, 'inherited_stages': [],
        'new_stages': ['smoke', 'train', 'development', 'final'], 'final_has_not_run': True,
    }
    if any(iteration.get(key) != value for key, value in expected_iteration.items()):
        raise RuntimeError('FP64-ridge declaration differs from the frozen protocol')
    if any(iteration.get(key) != value for key, value in diagnostic_hashes.items()):
        raise RuntimeError('iteration is not bound to the independently audited diagnostic')
    parent = ROOT / 'campaign-v5'
    parent_audit = source_root / 'independent-development-validation-v5.json'
    for field, path in {
        'parent_config_sha256': parent / 'config.json',
        'parent_verdict_sha256': parent / 'development/REJECTED.json',
        'parent_supervisor_sha256': ROOT / 'campaign-v5-supervisor.json',
        'parent_independent_audit_sha256': parent_audit,
        'new_config_sha256': campaign / 'config.json',
        'new_prepare_done_sha256': campaign / 'prepare/DONE.json',
    }.items():
        if digest(path) != iteration.get(field):
            raise RuntimeError('iteration provenance changed: ' + field)
    parent_receipt = read(ROOT / 'campaign-v5-supervisor.json')
    parent_verdict, parent_validation = read(parent / 'development/REJECTED.json'), read(parent_audit)
    if (parent_receipt.get('status') != 'development_rejected' or
            parent_verdict.get('accepted') or not parent_verdict.get('final_has_not_run') or
            not parent_validation.get('protocol_valid') or parent_validation.get('scientific_acceptance_passed') or
            (parent / 'final').exists()):
        raise RuntimeError('parent must be the independently audited, rejected v5 campaign')
    config, old_config = read(campaign / 'config.json'), read(parent / 'config.json')
    if set(config) != set(old_config) | {'ridge_fit_policy'}:
        raise RuntimeError('configuration has unexpected keys')
    for name, value in old_config.items():
        if name not in {'source_code_sha256', 'excluded_identities'} and config[name] != value:
            raise RuntimeError('unexpected configuration change: ' + name)
    if (config.get('ridge_fit_policy') != RIDGE_POLICY or
            config['excluded_identities'].get('sha256') != old_config['excluded_identities'].get('sha256') or
            Path(config['excluded_identities'].get('path', '')).parent != source_root):
        raise RuntimeError('configuration does not request frozen paired FP64 ridge fit')
    old_hashes, new_hashes = old_config['source_code_sha256'], config['source_code_sha256']
    if set(new_hashes) != set(old_hashes) | {'cross_family_prefill.py'}:
        raise RuntimeError('source hash manifest has unexpected keys')
    for name in old_hashes:
        if name != 'cross_family_scale72.py' and new_hashes[name] != old_hashes[name]:
            raise RuntimeError('unexpected source modification: ' + name)
    parent_source = Path(old_config['excluded_identities']['path']).parent
    parent_manifest = read(parent_source / 'deployment-manifest.json')
    parent_prefill = parent_manifest['files'].get(PREFILL_MANIFEST_PATH)
    if parent_prefill != PARENT_PREFILL_SHA256 or iteration.get('parent_prefill_source_sha256') != parent_prefill:
        raise RuntimeError('frozen parent prefill binding differs')
    if new_hashes['cross_family_prefill.py'] == parent_prefill:
        raise RuntimeError('FP64 prefill source did not change')
    if new_hashes['cross_family_prefill.py'] != manifest['files'].get(PREFILL_MANIFEST_PATH):
        raise RuntimeError('FP64 prefill source hash is not the deployed source')
    for name, expected in iteration['new_data_hashes'].items():
        if digest(campaign / 'data' / name) != expected:
            raise RuntimeError('prepared iteration data changed: ' + name)
    for name in DATA_NAMES:
        if digest(parent / 'data' / name) != digest(campaign / 'data' / name):
            raise RuntimeError('frozen evaluation/data changed: ' + name)
    audit_path = campaign / 'prepare/independent-tokenizer-audit.json'
    audit = read(audit_path)
    if (not audit.get('validation_passed') or audit.get('gpu_used') is not False or
            audit.get('config_sha256') != digest(campaign / 'config.json') or
            audit.get('iteration_sha256') != digest(campaign / 'iteration.json') or
            audit.get('derived_counterfactual_cases') != 512 or audit.get('total_training_contexts') != 1024 or
            audit.get('questions_per_update') != 16 or audit.get('supervised_tokens_per_update') != 32):
        raise RuntimeError('independent CPU audit differs from the paired FP64 shape')
    derived = campaign / 'prepare/derived-counterfactual-cases.json'
    if audit.get('derived_counterfactual_sha256') != digest(derived):
        raise RuntimeError('paired training contexts must be frozen and independently audited')
    for field, value in diagnostic_hashes.items():
        if audit.get(field) != value:
            raise RuntimeError('CPU audit is not bound to the ridge diagnostic: ' + field)
    state = {'pid': os.getpid(), 'time': time.time(), 'status': 'admission',
             'source_version': args.source_version, 'campaign': args.campaign,
             'source_manifest_sha256': digest(source_root / 'deployment-manifest.json'),
             'iteration_sha256': digest(campaign / 'iteration.json'),
             'prepare_audit_sha256': digest(audit_path), **diagnostic_hashes, 'completed': []}
    write(receipt_path, state)
    try:
        state['admission'] = gpu_admission()
        base = [str(ROOT / 'runtime-v2/bin/python'), '-u', '-m',
                'router.research.real_kv_transfer.cross_family_scale72',
                '--source', public['source']['path'], '--target', public['target']['path'],
                '--output', str(campaign), '--excluded-identities',
                str(source_root / 'historical-excluded-identities.json'), '--train-count', '128',
                '--paired-counterfactual-training', '--ridge-accumulation', 'fp64']
        env = {**os.environ, 'PYTHONPATH': str(source_root / 'research'),
               'CUDA_VISIBLE_DEVICES': '0,1,2,3', 'USE_TF': '0', 'USE_FLAX': '0',
               'TOKENIZERS_PARALLELISM': 'false', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
               'OMP_NUM_THREADS': '8', 'MKL_NUM_THREADS': '8'}
        for stage in ('smoke', 'train', 'development', 'final'):
            verify_deployment(source_root, manifest['files'])
            if stage == 'final' and not (campaign / 'development/ACCEPTED.json').is_file():
                raise RuntimeError('final is forbidden without development acceptance')
            command = [*base, '--stage', stage]
            with (ROOT / f'{args.campaign}-{stage}.log').open('x') as log:
                child = subprocess.Popen(command, cwd=source_root, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
                state.update(status='running', stage=stage, worker_pid=child.pid, time=time.time(), command=command)
                write(receipt_path, state)
                code = child.wait()
            finished = {'stage': stage, 'worker_pid': child.pid, 'execution': 'new',
                        'exit_code': code, 'finished': time.time()}
            write(ROOT / f'{args.campaign}-{stage}-exit.json', finished)
            state['completed'].append(finished)
            if stage == 'development' and code == 2:
                state.update(status='development_rejected', time=time.time())
                write(receipt_path, state)
                return
            if code:
                raise RuntimeError(f'{stage} exited {code}; preserve evidence')
        state.update(status='complete', time=time.time())
        write(receipt_path, state)
    except BaseException as error:
        state.update(status='failed', time=time.time(), error=repr(error), traceback=traceback.format_exc())
        write(receipt_path, state)
        raise


if __name__ == '__main__':
    main()
