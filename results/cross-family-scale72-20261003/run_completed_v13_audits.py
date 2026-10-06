"""Audit completed V13 token metadata and rehash checkpoints in place, CPU only."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')
TOKEN_SCRIPT_SHA = '03ebd15dab388a3a215f4477b0c310c592f95c5feaafc80b51136c04bc39914f'
CHECKPOINT_STEPS = tuple(range(0, 1025, 128))


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def output_paths(root=ROOT):
    return (
        root / 'campaign-v13-development-tokenizer-audit.json',
        root / 'campaign-v13-checkpoint-hash-validation-v1.json',
        root / 'campaign-v13-completed-cpu-audits.json',
    )


def admit_completed_campaign(root=ROOT):
    campaign = root / 'campaign-v13'
    supervisor_path = root / 'campaign-v13-supervisor.json'
    supervisor = read(supervisor_path)
    status = supervisor.get('status')
    assert status in {'development_rejected', 'complete'}, (
        'GPU timing must finish first; final-running and other intermediate states must wait')
    completed = supervisor.get('completed')
    assert isinstance(completed, list)
    expected_stages = (['smoke', 'train', 'development', 'final'] if status == 'complete'
                       else ['smoke', 'train', 'development'])
    assert [item.get('stage') for item in completed] == expected_stages
    assert [item.get('execution') for item in completed] == (
        ['inherited', 'inherited', 'new', 'new'] if status == 'complete'
        else ['inherited', 'inherited', 'new'])
    development_exit_path = root / 'campaign-v13-development-exit.json'
    development_exit = read(development_exit_path)['exit_code']
    assert read(development_exit_path) == completed[2]
    final_completed = status == 'complete'
    if status == 'development_rejected':
        assert development_exit == 2 and not (campaign / 'final').exists()
    else:
        assert development_exit == 0
        assert read(root / 'campaign-v13-final-exit.json') == completed[3]

    done_path = campaign / 'train/DONE.json'
    expected = read(done_path)['checkpoint_sha256']
    assert set(expected) == {f'step-{step:05d}.pt' for step in CHECKPOINT_STEPS}
    assert all(isinstance(value, str) and len(value) == 64 for value in expected.values())
    adoption_path = campaign / 'adoption.json'
    proof_path = campaign / 'adoption-proof.json'
    adoption, proof = read(adoption_path), read(proof_path)
    assert adoption.get('campaign') == 'campaign-v13'
    assert adoption.get('parent_campaign') == 'campaign-v11'
    assert adoption.get('no_training_rerun') is True
    assert adoption.get('scientific_evaluation_gates_unchanged') is True
    assert proof.get('schema_version') == 'scale72-adopted-training-proof/v1'
    assert proof.get('validation_passed') is True and proof.get('cpu_only') is True
    assert proof.get('campaign') == campaign.name and proof.get('adopted_parent') == 'campaign-v11'
    assert proof.get('checkpoint_steps') == list(CHECKPOINT_STEPS)
    assert proof.get('checkpoint_sha256') == expected
    for field in ('step0_matches_v10_all_state',
                  'frozen_state_bit_identical_all_v11_checkpoints',
                  'all_floating_state_finite', 'residual_changed_after_step0',
                  'checkpoint_payloads_remain_in_place', 'no_training_rerun'):
        assert proof.get(field) is True, field
    assert proof.get('numeric_tolerance_substituted_for_exactness') is False
    assert proof.get('models_captures_or_evaluation_loaded') is False
    assert proof.get('quality_or_speed_claim') is False
    assert proof.get('bindings', {}).get('adoption_sha256') == digest(adoption_path)
    assert supervisor.get('adoption_sha256') == digest(adoption_path)
    assert supervisor.get('adoption_proof_sha256') == digest(proof_path)
    for name, expected_sha in adoption['inherited_artifacts'].items():
        path = campaign / name
        assert path.exists() and digest(path) == expected_sha, name
        if name.startswith('train/checkpoints/'):
            assert path.resolve() == (root / 'campaign-v11' / name).resolve()
    preparation_path = campaign / 'prepare/independent-tokenizer-audit.json'
    preparation = read(preparation_path)
    assert preparation.get('validation_passed') is True and preparation.get('gpu_used') is False
    assert preparation.get('rows_per_split') == {
        'train': 512, 'dev': 64, 'test': 256, 'warmup': 16, 'final': 256}
    assert preparation.get('total_frozen_rows_checked') == 1104
    assert preparation.get('historical_exclusions') == 1004
    assert preparation.get('evaluation_data_byte_identical') is True
    assert preparation.get('config_sha256') == digest(campaign / 'config.json')
    config = read(campaign / 'config.json')
    excluded = config.get('excluded_identities')
    assert isinstance(excluded, dict)
    assert digest(Path(excluded['path'])) == excluded['sha256']
    excluded_values = read(Path(excluded['path']))
    assert isinstance(excluded_values, list)
    assert len(excluded_values) == len(set(excluded_values)) == preparation['historical_exclusions']
    assert all(isinstance(value, str) and len(value) == 64 for value in excluded_values)

    selection_path = campaign / 'development/selection.json'
    selection = read(selection_path)
    selected_name = Path(selection['checkpoint']).name
    assert selected_name == f"step-{int(selection['step']):05d}.pt"
    assert selection['checkpoint'] == str(campaign / 'train/checkpoints' / selected_name)
    assert selected_name in expected
    assert selection['checkpoint_sha256'] == expected[selected_name]
    return {
        'campaign': campaign,
        'supervisor': supervisor,
        'supervisor_sha256': digest(supervisor_path),
        'done_path': done_path,
        'expected_checkpoints': expected,
        'adoption_sha256': digest(adoption_path),
        'proof_sha256': digest(proof_path),
        'selection_sha256': digest(selection_path),
        'selected_checkpoint_file': selected_name,
        'selected_checkpoint_sha256': selection['checkpoint_sha256'],
        'selected_step': selection['step'],
        'final_completed': final_completed,
        'preparation_token_audit_sha256': digest(preparation_path),
    }


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    lock = (ROOT / 'h100-campaign.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    admission = admit_completed_campaign()
    campaign = admission['campaign']
    supervisor = admission['supervisor']
    source = Path(__file__).resolve().parent
    token_script = source / 'audit_development_tokens_v1.py'
    assert digest(token_script) == TOKEN_SCRIPT_SHA
    token_output, hash_output, receipt_path = output_paths()
    assert not any(path.exists() for path in (token_output, hash_output, receipt_path))
    command = [str(ROOT / 'runtime-v2/bin/python'), str(token_script), str(campaign), TOKEN_SCRIPT_SHA]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', USE_TF='0', USE_FLAX='0',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8')
    completed = subprocess.run(command, env=env, capture_output=True, text=True, check=True,
                               timeout=180, pass_fds=(lock.fileno(),))
    token_audit = json.loads(completed.stdout)
    assert token_audit['validation_passed'] is True and token_audit['cpu_only'] is True
    assert token_audit['campaign'] == 'campaign-v13' and token_audit['case_count'] == 256
    write(token_output, token_audit)
    done_path = admission['done_path']
    expected = admission['expected_checkpoints']
    checkpoints = []
    for name, expected_sha in sorted(expected.items()):
        path = campaign / 'train/checkpoints' / name
        actual = digest(path)
        assert actual == expected_sha, name
        checkpoints.append({'file': name, 'sha256': actual, 'bytes': path.stat().st_size})
    write(hash_output, {
        'campaign': campaign.name, 'validation_passed': True, 'time': time.time(),
        'checkpoint_payloads_rehashed_on_original_host': True,
        'checkpoint_payloads_transferred': False,
        'train_done_sha256': digest(done_path), 'checkpoints': checkpoints,
        'adoption_sha256': admission['adoption_sha256'],
        'adoption_proof_sha256': admission['proof_sha256'],
        'selection_sha256': admission['selection_sha256'],
        'selected_step': admission['selected_step'],
        'selected_checkpoint_file': admission['selected_checkpoint_file'],
        'selected_checkpoint_sha256': admission['selected_checkpoint_sha256'],
    })
    receipt = {
        'campaign': campaign.name, 'validation_passed': True, 'cpu_only': True,
        'supervisor_status_at_start': supervisor['status'], 'time': time.time(),
        'token_audit_command': command, 'token_audit_exit_code': completed.returncode,
        'token_audit_sha256': digest(token_output), 'checkpoint_hash_audit_sha256': digest(hash_output),
        'supervisor_sha256': admission['supervisor_sha256'],
        'adoption_sha256': admission['adoption_sha256'],
        'adoption_proof_sha256': admission['proof_sha256'],
        'selection_sha256': admission['selection_sha256'],
        'selected_step': admission['selected_step'],
        'selected_checkpoint_file': admission['selected_checkpoint_file'],
        'selected_checkpoint_sha256': admission['selected_checkpoint_sha256'],
        'final_completed': admission['final_completed'],
        'development_tokenizer_audit_performed': True,
        'final_tokenization_covered_by_preparation_audit': True,
        'preparation_token_audit_sha256': admission['preparation_token_audit_sha256'],
        'additional_post_final_tokenizer_audit_performed': False,
        'script_sha256': digest(Path(__file__)), 'token_script_sha256': TOKEN_SCRIPT_SHA,
        'frozen_dataset_contents_transferred': False, 'tensor_payloads_transferred': False,
    }
    write(receipt_path, receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
