"""Exclusive supervisor for CPU preparation and the bounded 72B length candidate."""
from __future__ import annotations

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
SOURCE = ROOT / 'length-adaptation-src-v2'
OUTPUT = ROOT / 'length-adaptation-v2'
PYTHON = ROOT / 'runtime-v2/bin/python'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_new(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def update_receipt(path, value):
    if read(path)['pid'] != os.getpid():
        raise RuntimeError('receipt is owned by another supervisor')
    temporary = path.with_suffix('.partial')
    with temporary.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    os.replace(temporary, path)


def verify_rejected_predecessor(policy):
    rejection_paths = {
        'parent_length_adaptation_audit_sha256':
            ROOT / 'length-adaptation-evaluation-v1/independent-development-validation.json',
        'parent_length_adaptation_selection_sha256':
            ROOT / 'length-adaptation-evaluation-v1/development/selection.json',
        'parent_length_adaptation_rows_sha256':
            ROOT / 'length-adaptation-evaluation-v1/development/paired-rows.jsonl',
        'parent_length_adaptation_train_done_sha256':
            ROOT / 'length-adaptation-v1/train/DONE.json',
        'parent_length_adaptation_prepare_done_sha256':
            ROOT / 'length-adaptation-v1/prepare/DONE.json',
        'parent_length_adaptation_schedule_sha256':
            ROOT / 'length-adaptation-v1/prepare/schedule.json',
    }
    if any(policy.get(field) != sha(path) for field, path in rejection_paths.items()):
        raise RuntimeError('rejected length-adaptation evidence binding differs')
    rejection = read(rejection_paths['parent_length_adaptation_audit_sha256'])
    predecessor = read(ROOT / 'length-adaptation-evaluation-v1-development-supervisor.json')
    predecessor_exit = read(ROOT / 'length-adaptation-evaluation-v1-development-exit.json')
    if (rejection.get('protocol_valid') is not True
            or rejection.get('scientific_acceptance_passed') is not False
            or rejection.get('verdict') != 'REJECTED.json'
            or rejection.get('raw_rows') != 3840
            or rejection.get('selected_adaptation_step') != 64
            or rejection.get('paired_rows_sha256')
            != sha(rejection_paths['parent_length_adaptation_rows_sha256'])
            or rejection.get('selection_sha256')
            != sha(rejection_paths['parent_length_adaptation_selection_sha256'])
            or rejection.get('candidate_train_done_sha256')
            != sha(rejection_paths['parent_length_adaptation_train_done_sha256'])
            or predecessor.get('status') != 'development_rejected'
            or predecessor_exit.get('exit_code') != 2
            or (ROOT / 'length-adaptation-evaluation-v1/final').exists()):
        raise RuntimeError('rejected length-adaptation state differs')


def verify_source():
    manifest_path = SOURCE / 'deployment-manifest.json'
    manifest = read(manifest_path)
    if manifest['version'] != SOURCE.name:
        raise RuntimeError('candidate source version differs')
    for name, expected in manifest['files'].items():
        path = SOURCE / name
        if path.parent != SOURCE or sha(path) != expected:
            raise RuntimeError('candidate source binding differs: ' + name)
    if set(manifest['files']) != {
        'train_length_adaptation_v2.py', 'supervise_length_adaptation_v2.py',
        'policy.json', 'independent-development-validation-v13.json',
        'audit_length_adaptation_preparation_v2.py',
    }:
        raise RuntimeError('unexpected candidate deployment file set')
    policy = read(SOURCE / 'policy.json')
    audit = ROOT / 'independent-development-validation-v13.json'
    if sha(audit) != policy['parent_audit_sha256'] or sha(audit) != sha(SOURCE / audit.name):
        raise RuntimeError('independent parent audit binding differs')
    parent = read(ROOT / 'campaign-v13-supervisor.json')
    if parent['status'] != 'development_rejected' or (ROOT / 'campaign-v13/final').exists():
        raise RuntimeError('parent is not a completed development rejection')
    verify_rejected_predecessor(policy)
    production_manifest = ROOT / 'src-v10/deployment-manifest.json'
    for name, expected in read(production_manifest)['files'].items():
        if sha(ROOT / 'src-v10' / name) != expected:
            raise RuntimeError('immutable production source differs: ' + name)
    return sha(manifest_path), sha(production_manifest)


def stage_paths(stage):
    return (
        ROOT / f'length-adaptation-v2-{stage}.log',
        ROOT / f'length-adaptation-v2-{stage}-exit.json',
    )


def require_fresh_stage(stage):
    if any(path.exists() for path in (*stage_paths(stage), OUTPUT / stage)):
        raise FileExistsError('stage already started: ' + stage)


def gpu_admission():
    query = subprocess.run(
        ['nvidia-smi', '--query-gpu=index,uuid,memory.free', '--format=csv,noheader,nounits'],
        capture_output=True, text=True, check=True,
    ).stdout
    devices = [line.split(', ') for line in query.strip().splitlines()]
    chosen = {item[1] for item in devices if int(item[0]) in range(4)}
    if len(chosen) != 4 or any(int(item[2]) < 74000 for item in devices if item[1] in chosen):
        raise RuntimeError('selected four GPUs lack the frozen admission capacity')
    processes = subprocess.run(
        ['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,process_name',
         '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True,
    ).stdout
    for line in processes.strip().splitlines():
        if line.split(', ')[1] in chosen:
            raise RuntimeError('selected GPU already has a compute process')
    return {'time': time.time(), 'gpus': devices, 'compute_processes': processes}


def require_unset_numerical_overrides():
    forbidden = ('CUBLAS_WORKSPACE_CONFIG', 'CUDA_LAUNCH_BLOCKING', 'NVIDIA_TF32_OVERRIDE')
    present = [name for name in forbidden if name in os.environ]
    if present:
        raise RuntimeError('unexpected numerical environment overrides: ' + ', '.join(present))


def run_stage(stage, receipt, receipt_path, lock):
    require_unset_numerical_overrides()
    require_fresh_stage(stage)
    log_path, exit_path = stage_paths(stage)
    command = [str(PYTHON), '-u', str(SOURCE / 'train_length_adaptation_v2.py'),
               '--root', str(ROOT), '--output', str(OUTPUT),
               '--policy', str(SOURCE / 'policy.json'), '--stage', stage]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if stage == 'prepare' else '0,1,2,3',
               TOKENIZERS_PARALLELISM='false', USE_TF='0', USE_FLAX='0',
               OMP_NUM_THREADS='8', MKL_NUM_THREADS='8',
               PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0')
    receipt.update(stage=stage, command=command, status='running')
    update_receipt(receipt_path, receipt)
    started = time.time()
    with log_path.open('x') as log:
        child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 pass_fds=(lock.fileno(),))
        receipt['worker_pid'] = child.pid
        update_receipt(receipt_path, receipt)
        code = child.wait()
    result = {'stage': stage, 'worker_pid': child.pid, 'exit_code': code,
              'started': started, 'finished': time.time()}
    done = OUTPUT / stage / 'DONE.json'
    if code == 0 and done.is_file():
        result['done_sha256'] = sha(done)
    write_new(exit_path, result)
    receipt['completed'].append(result)
    update_receipt(receipt_path, receipt)
    if code:
        raise RuntimeError(f'{stage} failed with exit code {code}; preserve this attempt')
    if not done.is_file():
        raise RuntimeError('successful child lacks DONE: ' + stage)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('prepare', 'gpu'), required=True)
    args = parser.parse_args()
    require_unset_numerical_overrides()
    lock = (ROOT / 'h100-campaign.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    source_hash, production_hash = verify_source()
    name = 'prepare-length-adaptation-v2' if args.phase == 'prepare' else 'length-adaptation-v2'
    receipt_path = ROOT / (name + '-supervisor.json')
    if receipt_path.exists():
        raise FileExistsError('supervisor already launched for this phase')
    if args.phase == 'prepare':
        if OUTPUT.exists():
            raise FileExistsError('candidate output already exists')
        require_fresh_stage('prepare')
        admission = {'cpu_only': True}
    else:
        prepared = read(ROOT / 'prepare-length-adaptation-v2-supervisor.json')
        if (prepared.get('status') != 'complete'
                or len(prepared.get('completed', [])) != 1
                or prepared['completed'][0].get('stage') != 'prepare'
                or prepared['completed'][0].get('exit_code') != 0
                or prepared['completed'][0].get('done_sha256') != sha(OUTPUT / 'prepare/DONE.json')
                or prepared['source_manifest_sha256'] != source_hash
                or prepared['policy_sha256'] != sha(SOURCE / 'policy.json')):
            raise RuntimeError('CPU preparation proof differs')
        audit = read(OUTPUT / 'prepare/independent-audit.json')
        if (audit.get('validation_passed') is not True or audit.get('cpu_only') is not True
                or audit.get('candidate') != OUTPUT.name
                or audit.get('script_sha256') != sha(SOURCE / 'audit_length_adaptation_preparation_v2.py')
                or audit.get('policy_sha256') != sha(SOURCE / 'policy.json')
                or audit.get('config_sha256') != sha(OUTPUT / 'config.json')
                or audit.get('prepare_done_sha256') != sha(OUTPUT / 'prepare/DONE.json')
                or audit.get('schedule_sha256') != sha(OUTPUT / 'prepare/schedule.json')):
            raise RuntimeError('independent CPU preparation audit differs')
        predecessor_schedule = ROOT / 'length-adaptation-v1/prepare/schedule.json'
        if (audit.get('predecessor_schedule_sha256') != sha(predecessor_schedule)
                or read(OUTPUT / 'config.json').get('predecessor_schedule_sha256')
                != sha(predecessor_schedule)
                or read(OUTPUT / 'prepare/DONE.json').get('predecessor_schedule_sha256')
                != sha(predecessor_schedule)):
            raise RuntimeError('predecessor schedule proof differs')
        require_fresh_stage('smoke')
        require_fresh_stage('train')
        admission = gpu_admission()
    receipt = {
        'pid': os.getpid(), 'started': time.time(), 'status': 'starting',
        'phase': args.phase, 'candidate': OUTPUT.name, 'source_version': SOURCE.name,
        'source_manifest_sha256': source_hash, 'production_source_version': 'src-v10',
        'production_manifest_sha256': production_hash,
        'policy_sha256': sha(SOURCE / 'policy.json'), 'completed': [], 'admission': admission,
        'lock_inode': os.fstat(lock.fileno()).st_ino,
        'development_or_final_evaluated': False,
    }
    write_new(receipt_path, receipt)
    try:
        for stage in ('prepare',) if args.phase == 'prepare' else ('smoke', 'train'):
            run_stage(stage, receipt, receipt_path, lock)
        verify_source()
        receipt['status'] = 'complete' if args.phase == 'prepare' else 'training_complete_evaluation_pending'
        receipt['finished'] = time.time()
        update_receipt(receipt_path, receipt)
    except BaseException as exc:
        receipt.update(status='failed', finished=time.time(), error=repr(exc))
        update_receipt(receipt_path, receipt)
        write_new(ROOT / (name + '-FAILED.json'), {'error': repr(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
