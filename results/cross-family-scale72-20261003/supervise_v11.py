"""Run one immutable residual two-pass candidate, preserving all failed evidence."""
import argparse
import fcntl
import json
import os
import subprocess
import time
import traceback

from residual_two_pass_protocol_v1 import (
    ROOT, SOURCE, OUTPUT, read, sha, write, verify_source, verify_parent, verify_prepared,
)
from supervise_v9 import gpu_admission


def replace_write(path, value):
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def environment(*, cpu):
    return dict(os.environ, CUDA_VISIBLE_DEVICES='' if cpu else '0,1,2,3',
                PYTHONPATH=str(SOURCE / 'research'), USE_TF='0', USE_FLAX='0',
                TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8',
                PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')


def execute(command, log_path, env, lock):
    with log_path.open('x') as log:
        return subprocess.Popen(command, cwd=SOURCE, env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT,
                                pass_fds=(lock.fileno(),))


def require_cpu_audit():
    metadata = verify_prepared()
    audit = read(OUTPUT / 'prepare/independent-tokenizer-audit.json')
    expected = {
        'schema_version': 'scale72-residual-two-pass-preparation-validation/v1',
        'validation_passed': True, 'gpu_used': False,
        'rows_per_split': {'train': 512, 'dev': 64, 'test': 256, 'warmup': 16, 'final': 256},
        'total_frozen_rows_checked': 1104, 'frozen_identities': 424, 'historical_exclusions': 1004,
        'config_sha256': sha(OUTPUT / 'config.json'),
        'iteration_sha256': sha(OUTPUT / 'iteration.json'),
        'evaluation_data_byte_identical': True, 'original_training_rows_retained': 512,
        'derived_counterfactual_cases': 512, 'total_training_contexts': 1024,
        'old_steps': 512, 'new_steps': 1024, 'training_case_visits': 2,
        'checkpoint_steps': list(range(0, 1025, 128)),
        'questions_per_update': 16, 'supervised_tokens_per_update': 32,
        'protocol_metadata': metadata,
        'audit_script_sha256': sha(SOURCE / 'validate_prepared_v9.py'),
    }
    assert all(audit.get(key) == value for key, value in expected.items())
    derived = OUTPUT / 'prepare/derived-counterfactual-cases.json'
    assert audit['derived_counterfactual_sha256'] == audit['parent_derived_counterfactual_sha256'] == sha(derived)
    assert sha(derived) == sha(ROOT / 'campaign-v10/prepare/derived-counterfactual-cases.json')
    assert read(OUTPUT / 'iteration.json')['source_manifest_sha256'] == sha(SOURCE / 'deployment-manifest.json')


def stage_base(config):
    return [str(ROOT / 'runtime-v2/bin/python'), '-u', '-m',
            'router.research.real_kv_transfer.cross_family_scale72',
            '--source', config['source'], '--target', config['target'], '--output', str(OUTPUT),
            '--excluded-identities', str(SOURCE / 'historical-excluded-identities.json'),
            '--train-count', '128', '--paired-counterfactual-training',
            '--ridge-accumulation', 'fp64', '--rank', '64', '--steps', '1024', '--lr', '7.5e-6',
            '--mapper-training', 'residual-only']


def validate_checkpoint_proof(result):
    assert result['schema_version'] == 'scale72-residual-two-pass-checkpoint-proof/v1'
    assert result['validation_passed'] is True and result['cpu_only'] is True
    assert result['campaign'] == 'campaign-v11' and result['parent_campaign'] == 'campaign-v10'
    assert result['step0_matches_v10_all_state'] is True
    assert result['step512_matches_v10_all_state'] is True
    assert result['first_pass_case_order_matches_v10'] is True
    assert result['each_training_case_visited_twice'] is True
    assert result['frozen_state_bit_identical_all_checkpoints'] is True
    assert result['all_floating_state_finite'] is True
    assert result['training_updates'] == 1024
    assert result['checkpoint_steps'] == list(range(0, 1025, 128))
    assert result['checkpoint_sha256'] == read(OUTPUT / 'train/DONE.json')['checkpoint_sha256']
    assert result['source_manifest_sha256'] == sha(SOURCE / 'deployment-manifest.json')
    assert result['script_sha256'] == sha(SOURCE / 'verify_residual_two_pass_v1.py')


def prepare():
    lock = (ROOT / 'h100-campaign.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    verify_source()
    verify_parent()
    receipt = ROOT / 'prepare-v11-supervisor.json'
    exit_path = ROOT / 'prepare-v11-exit.json'
    assert not OUTPUT.exists() and not receipt.exists() and not exit_path.exists()
    assert all(not (ROOT / f'prepare-v11-stage{index}.log').exists() for index in (0, 1))
    python = str(ROOT / 'runtime-v2/bin/python')
    commands = [
        [python, '-u', str(SOURCE / 'prepare_residual_two_pass_v1.py')],
        [python, '-u', str(SOURCE / 'validate_prepared_v9.py'), str(OUTPUT),
         '--excluded', str(SOURCE / 'historical-excluded-identities.json'),
         '--output', str(OUTPUT / 'prepare/independent-tokenizer-audit.json')],
    ]
    state = {'pid': os.getpid(), 'status': 'running', 'gpu_used': False,
             'source_version': 'src-v10', 'campaign': 'campaign-v11',
             'manifest_sha256': sha(SOURCE / 'deployment-manifest.json'),
             'started': time.time(), 'completed': []}
    write(receipt, state)
    code = 0
    try:
        for index, command in enumerate(commands):
            verify_source()
            env = dict(environment(cpu=True), SCALE72_CAMPAIGN_LOCK_FD=str(lock.fileno()))
            child = execute(command, ROOT / f'prepare-v11-stage{index}.log', env, lock)
            state.update(command=command, worker_pid=child.pid)
            replace_write(receipt, state)
            code = child.wait()
            state['completed'].append({'command': command, 'pid': child.pid,
                                       'exit_code': code, 'finished': time.time()})
            replace_write(receipt, state)
            if code:
                break
        if not code:
            require_cpu_audit()
    except BaseException as error:
        code = 1
        state.update(error=repr(error), traceback=traceback.format_exc())
    write(exit_path, {'exit_code': code, 'completed': state['completed'], 'gpu_used': False,
                      'manifest_sha256': state['manifest_sha256'], 'finished': time.time()})
    state.update(status='complete' if code == 0 else 'failed', last_exit_code=code,
                 exit_receipt_sha256=sha(exit_path), finished=time.time())
    replace_write(receipt, state)
    if code:
        raise SystemExit(code)


def gpu():
    lock = (ROOT / 'h100-campaign.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    verify_source()
    verify_parent()
    require_cpu_audit()
    receipt = ROOT / 'campaign-v11-supervisor.json'
    assert not receipt.exists()
    assert not (ROOT / 'campaign-v11-checkpoint-proof.log').exists()
    prepare_exit = read(ROOT / 'prepare-v11-exit.json')
    assert prepare_exit['exit_code'] == 0 and len(prepare_exit['completed']) == 2
    assert all(item['exit_code'] == 0 for item in prepare_exit['completed'])
    for stage in ('smoke', 'train', 'development', 'final'):
        assert not (OUTPUT / stage).exists()
        assert not (ROOT / f'campaign-v11-{stage}.log').exists()
        assert not (ROOT / f'campaign-v11-{stage}-exit.json').exists()
    config = read(OUTPUT / 'config.json')
    public = read(ROOT / 'public-model-manifest.json')
    assert read(ROOT / 'staging-DONE.json')['models'] == public
    assert all(config[key] == public[key]['path'] for key in ('source', 'target'))
    state = {'pid': os.getpid(), 'status': 'admission', 'time': time.time(),
             'source_version': 'src-v10', 'campaign': 'campaign-v11',
             'source_manifest_sha256': sha(SOURCE / 'deployment-manifest.json'),
             'iteration_sha256': sha(OUTPUT / 'iteration.json'),
             'prepare_audit_sha256': sha(OUTPUT / 'prepare/independent-tokenizer-audit.json'),
             'completed': []}
    write(receipt, state)
    try:
        state['admission'] = gpu_admission()
        base = stage_base(config)
        for stage in ('smoke', 'train', 'development', 'final'):
            verify_source()
            if stage == 'final':
                accepted = read(OUTPUT / 'development/ACCEPTED.json')
                assert accepted['accepted'] is True
                assert not (OUTPUT / 'development/REJECTED.json').exists()
            command = [*base, '--stage', stage]
            child = execute(command, ROOT / f'campaign-v11-{stage}.log', environment(cpu=False), lock)
            state.update(status='running', stage=stage, worker_pid=child.pid,
                         command=command, time=time.time())
            replace_write(receipt, state)
            code = child.wait()
            finished = {'stage': stage, 'worker_pid': child.pid, 'execution': 'new',
                        'exit_code': code, 'finished': time.time()}
            write(ROOT / f'campaign-v11-{stage}-exit.json', finished)
            state['completed'].append(finished)
            if stage == 'development' and code == 2:
                state.update(status='development_rejected', time=time.time())
                replace_write(receipt, state)
                return
            if code:
                raise RuntimeError(f'{stage} exited {code}; preserve failed evidence')
            if stage == 'train':
                verify_source()
                proof = OUTPUT / 'train/residual-two-pass-checkpoint-proof.json'
                assert not proof.exists()
                command = [str(ROOT / 'runtime-v2/bin/python'), '-u',
                           str(SOURCE / 'verify_residual_two_pass_v1.py'),
                           '--root', str(ROOT), '--output', str(proof)]
                checker = execute(command, ROOT / 'campaign-v11-checkpoint-proof.log', environment(cpu=True), lock)
                proof_code = checker.wait()
                state['residual_two_pass_validation'] = {
                    'command': command, 'pid': checker.pid, 'exit_code': proof_code,
                    'finished': time.time(), 'artifact_sha256': sha(proof) if proof.exists() else None}
                replace_write(receipt, state)
                if proof_code or not proof.exists():
                    raise RuntimeError('residual two-pass checkpoint invariants failed; no evaluation allowed')
                result = read(proof)
                validate_checkpoint_proof(result)
        state.update(status='complete', time=time.time())
        replace_write(receipt, state)
    except BaseException as error:
        state.update(status='failed', time=time.time(), error=repr(error), traceback=traceback.format_exc())
        replace_write(receipt, state)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('prepare', 'gpu'), required=True)
    args = parser.parse_args()
    (prepare if args.phase == 'prepare' else gpu)()
