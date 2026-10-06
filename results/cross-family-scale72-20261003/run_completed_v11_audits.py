"""Audit completed V11 token metadata and rehash checkpoints in place, CPU only."""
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
        root / 'campaign-v11-development-tokenizer-audit.json',
        root / 'campaign-v11-checkpoint-hash-validation-v1.json',
        root / 'campaign-v11-completed-cpu-audits.json',
    )


def admit_completed_campaign(root=ROOT):
    campaign = root / 'campaign-v11'
    supervisor_path = root / 'campaign-v11-supervisor.json'
    supervisor = read(supervisor_path)
    status = supervisor.get('status')
    assert status in {'development_rejected', 'complete'}, (
        'GPU timing must finish first; final-running and other intermediate states must wait')
    development_exit = read(root / 'campaign-v11-development-exit.json')['exit_code']
    final_completed = status == 'complete'
    if status == 'development_rejected':
        assert development_exit == 2 and not (campaign / 'final').exists()
    else:
        assert development_exit == 0
        assert read(root / 'campaign-v11-final-exit.json')['exit_code'] == 0

    done_path = campaign / 'train/DONE.json'
    expected = read(done_path)['checkpoint_sha256']
    assert set(expected) == {f'step-{step:05d}.pt' for step in CHECKPOINT_STEPS}
    assert all(isinstance(value, str) and len(value) == 64 for value in expected.values())
    proof_path = campaign / 'train/residual-two-pass-checkpoint-proof.json'
    proof = read(proof_path)
    assert proof.get('schema_version') == 'scale72-residual-two-pass-checkpoint-proof/v1'
    assert proof.get('validation_passed') is True and proof.get('cpu_only') is True
    assert proof.get('campaign') == campaign.name and proof.get('parent_campaign') == 'campaign-v10'
    assert proof.get('training_updates') == 1024
    assert proof.get('checkpoint_steps') == list(CHECKPOINT_STEPS)
    for field in ('step0_matches_v10_all_state', 'step512_matches_v10_all_state',
                  'first_pass_case_order_matches_v10', 'each_training_case_visited_twice',
                  'frozen_state_bit_identical_all_checkpoints', 'all_floating_state_finite',
                  'checkpoint_payloads_remain_in_place'):
        assert proof.get(field) is True, field
    assert proof.get('models_captures_or_evaluation_loaded') is False
    assert proof.get('checkpoint_sha256') == expected
    assert proof.get('config_sha256') == digest(campaign / 'config.json')
    assert proof.get('train_done_sha256') == digest(done_path)
    parent_done_path = root / 'campaign-v10/train/DONE.json'
    parent_done = read(parent_done_path)
    assert proof.get('parent_train_done_sha256') == digest(parent_done_path)
    assert proof.get('parent_checkpoint_sha256') == {
        name: parent_done['checkpoint_sha256'][name]
        for name in ('step-00000.pt', 'step-00512.pt')
    }
    source = root / 'src-v10'
    assert proof.get('source_manifest_sha256') == digest(source / 'deployment-manifest.json')
    assert proof.get('script_sha256') == digest(source / 'verify_residual_two_pass_v1.py')
    assert proof.get('training_policy_sha256') == {
        stage: digest(campaign / stage / 'training-policy.json') for stage in ('smoke', 'train')
    }
    reports = proof.get('checkpoints')
    assert isinstance(reports, list) and [row.get('step') for row in reports] == list(CHECKPOINT_STEPS)
    assert all(row.get('frozen_state_bit_identical') is True
               and row.get('all_floating_state_finite') is True
               and row.get('changed_residual_parameters') == (
                   [] if row['step'] == 0 else ['down', 'up']) for row in reports)
    order = proof.get('training_order')
    assert order.get('candidate_training_events') == 1024
    assert order.get('parent_training_events') == order.get('distinct_training_cases') == 512
    assert order.get('visits_per_case') == 2
    assert order.get('first_pass_matches_v10') is True
    assert order.get('deterministic_two_pass_order_matches_config_seed') is True
    assert order.get('all_training_metrics_finite') is True
    proof_receipt = supervisor.get('residual_two_pass_validation')
    assert isinstance(proof_receipt, dict) and proof_receipt.get('exit_code') == 0
    assert proof_receipt.get('artifact_sha256') == digest(proof_path)
    remote = Path('/home/ubuntu/cross-family-scale72-20261003')
    assert isinstance(proof_receipt.get('pid'), int) and proof_receipt['pid'] > 0
    assert proof_receipt.get('command') == [
        str(remote / 'runtime-v2/bin/python'), '-u',
        str(remote / 'src-v10/verify_residual_two_pass_v1.py'),
        '--root', str(remote),
        '--output', str(remote / 'campaign-v11/train/residual-two-pass-checkpoint-proof.json'),
    ]

    preparation_path = campaign / 'prepare/independent-tokenizer-audit.json'
    preparation = read(preparation_path)
    assert preparation.get('schema_version') == (
        'scale72-residual-two-pass-preparation-validation/v1')
    assert preparation.get('validation_passed') is True and preparation.get('gpu_used') is False
    assert preparation.get('rows_per_split', {}).get('final') == 256
    assert preparation.get('total_frozen_rows_checked') == 1104
    assert preparation.get('evaluation_data_byte_identical') is True
    assert preparation.get('config_sha256') == digest(campaign / 'config.json')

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
    assert token_audit['campaign'] == 'campaign-v11' and token_audit['case_count'] == 256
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
        'residual_two_pass_checkpoint_proof_sha256': admission['proof_sha256'],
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
        'residual_two_pass_checkpoint_proof_sha256': admission['proof_sha256'],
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
