"""Audit completed V9 token metadata and rehash checkpoints in place, CPU only."""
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


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    lock = (ROOT / 'h100-campaign.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    campaign = ROOT / 'campaign-v9'
    supervisor = read(ROOT / 'campaign-v9-supervisor.json')
    assert supervisor['status'] in {'development_rejected', 'complete'}, 'GPU timing must finish first'
    assert read(ROOT / 'campaign-v9-development-exit.json')['exit_code'] in (0, 2)
    if supervisor['status'] == 'development_rejected':
        assert not (campaign / 'final').exists()
    else:
        assert read(ROOT / 'campaign-v9-final-exit.json')['exit_code'] == 0
    source = Path(__file__).resolve().parent
    token_script = source / 'audit_development_tokens_v1.py'
    assert digest(token_script) == TOKEN_SCRIPT_SHA
    token_output = ROOT / 'campaign-v9-development-tokenizer-audit.json'
    hash_output = ROOT / 'campaign-v9-checkpoint-hash-validation-v1.json'
    receipt_path = ROOT / 'campaign-v9-completed-cpu-audits.json'
    assert not any(path.exists() for path in (token_output, hash_output, receipt_path))
    command = [str(ROOT / 'runtime-v2/bin/python'), str(token_script), str(campaign), TOKEN_SCRIPT_SHA]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', USE_TF='0', USE_FLAX='0',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8')
    completed = subprocess.run(command, env=env, capture_output=True, text=True, check=True,
                               timeout=180, pass_fds=(lock.fileno(),))
    token_audit = json.loads(completed.stdout)
    assert token_audit['validation_passed'] is True and token_audit['cpu_only'] is True
    assert token_audit['campaign'] == 'campaign-v9' and token_audit['case_count'] == 256
    write(token_output, token_audit)
    done_path = campaign / 'train/DONE.json'
    expected = read(done_path)['checkpoint_sha256']
    assert set(expected) == {f'step-{step:05d}.pt' for step in [0, 128, 256, 384, 512]}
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
    })
    receipt = {
        'campaign': campaign.name, 'validation_passed': True, 'cpu_only': True,
        'supervisor_status_at_start': supervisor['status'], 'time': time.time(),
        'token_audit_command': command, 'token_audit_exit_code': completed.returncode,
        'token_audit_sha256': digest(token_output), 'checkpoint_hash_audit_sha256': digest(hash_output),
        'script_sha256': digest(Path(__file__)), 'token_script_sha256': TOKEN_SCRIPT_SHA,
        'frozen_dataset_contents_transferred': False, 'tensor_payloads_transferred': False,
    }
    write(receipt_path, receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
