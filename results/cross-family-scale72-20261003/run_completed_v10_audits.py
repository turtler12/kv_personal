"""Audit completed V10 token metadata and rehash checkpoints in place, CPU only."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')
TOKEN_SCRIPT_SHA = '03ebd15dab388a3a215f4477b0c310c592f95c5feaafc80b51136c04bc39914f'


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
        root / 'campaign-v10-development-tokenizer-audit.json',
        root / 'campaign-v10-checkpoint-hash-validation-v1.json',
        root / 'campaign-v10-completed-cpu-audits.json',
    )


def admit_completed_campaign(root=ROOT):
    campaign = root / 'campaign-v10'
    supervisor_path = root / 'campaign-v10-supervisor.json'
    supervisor = read(supervisor_path)
    status = supervisor.get('status')
    assert status in {'development_rejected', 'complete'}, (
        'GPU timing must finish first; final-running and other intermediate states must wait')
    development_exit = read(root / 'campaign-v10-development-exit.json')['exit_code']
    if status == 'development_rejected':
        assert development_exit == 2 and not (campaign / 'final').exists()
    else:
        assert development_exit == 0
        assert read(root / 'campaign-v10-final-exit.json')['exit_code'] == 0

    done_path = campaign / 'train/DONE.json'
    expected = read(done_path)['checkpoint_sha256']
    assert set(expected) == {f'step-{step:05d}.pt' for step in [0, 128, 256, 384, 512]}
    proof_path = campaign / 'train/residual-only-checkpoint-proof.json'
    proof = read(proof_path)
    assert proof.get('schema_version') == 'scale72-residual-only-checkpoint-proof/v1'
    assert proof.get('validation_passed') is True and proof.get('cpu_only') is True
    assert proof.get('campaign') == campaign.name
    assert proof.get('checkpoint_payloads_remain_in_place') is True
    assert proof.get('models_captures_or_evaluation_loaded') is False
    assert proof.get('checkpoint_sha256') == expected
    assert proof.get('train_done_sha256') == digest(done_path)
    assert proof.get('script_sha256') == digest(root / 'src-v9/verify_residual_only_v1.py')
    proof_receipt = supervisor.get('residual_only_validation')
    assert isinstance(proof_receipt, dict) and proof_receipt.get('exit_code') == 0
    assert proof_receipt.get('artifact_sha256') == digest(proof_path)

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
    assert token_audit['campaign'] == 'campaign-v10' and token_audit['case_count'] == 256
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
        'residual_only_checkpoint_proof_sha256': admission['proof_sha256'],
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
        'residual_only_checkpoint_proof_sha256': admission['proof_sha256'],
        'selection_sha256': admission['selection_sha256'],
        'selected_step': admission['selected_step'],
        'selected_checkpoint_file': admission['selected_checkpoint_file'],
        'selected_checkpoint_sha256': admission['selected_checkpoint_sha256'],
        'script_sha256': digest(Path(__file__)), 'token_script_sha256': TOKEN_SCRIPT_SHA,
        'frozen_dataset_contents_transferred': False, 'tensor_payloads_transferred': False,
    }
    write(receipt_path, receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
