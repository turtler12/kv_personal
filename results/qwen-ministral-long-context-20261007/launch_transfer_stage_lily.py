"""Explicit calibration/training admission after independently verified native gates."""
import argparse
import datetime
import hashlib
import inspect
import json
from pathlib import Path
import shlex
import subprocess
import traceback

import launch_transfer_lily as base

FILES = base.FILES
native_worker_command = base.worker_command


def verify_stage(root, config):
    if config['phase'] not in ('calibrate', 'train'):
        raise ValueError('unsupported stage')
    audit = json.loads((root / 'native-v004-lily-prerequisite-audit.json').read_text())
    expected = dict(passed=True, development_only=True, transfer_validated=False,
                    source_version='src-v004', files=FILES, seed=20261016,
                    native_attempt=config['native_attempt'])
    if any(audit.get(key) != value for key, value in expected.items()):
        raise RuntimeError('native prerequisite audit does not match this campaign')
    for key, value in (('passed', True), ('development_only', True), ('transfer_validated', False)):
        if audit.get(key) is not value:
            raise RuntimeError('native prerequisite audit boolean is invalid')
    checkpoint = config.get('checkpoint')
    if config['phase'] == 'calibrate':
        if checkpoint or config.get('checkpoint_sha256'):
            raise ValueError('calibration cannot load a checkpoint')
        return audit
    if not checkpoint or not config.get('checkpoint_sha256'):
        raise ValueError('training requires checkpoint and exact SHA256')
    checkpoint = Path(checkpoint)
    receipt_path = checkpoint.with_suffix('.json')
    for path in (checkpoint, receipt_path):
        if path.is_symlink() or not path.is_file():
            raise RuntimeError('checkpoint and receipt must be regular files')
        if not path.resolve().is_relative_to(root.resolve()):
            raise RuntimeError('checkpoint and receipt must remain inside campaign root')
    receipt = json.loads(receipt_path.read_text())
    expected_sha = config['checkpoint_sha256']
    digest = hashlib.sha256()
    with checkpoint.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if (digest.hexdigest() != expected_sha or receipt.get('sha256') != expected_sha
            or receipt.get('name') != checkpoint.name):
        raise RuntimeError('checkpoint content or receipt SHA256 mismatch')
    return audit


def stage_worker_command(root, directory, config):
    command = native_worker_command(root, directory)
    command[4] = config['phase']
    if config['phase'] == 'calibrate':
        command.extend(['--mode', 'affine', '--calibration-cases', '60',
                        '--sample-tokens', '512', '--ridge', '0.01'])
    elif config['phase'] == 'train':
        command.extend(['--checkpoint', config['checkpoint'], '--mode', 'joint',
                        '--steps', '128', '--learning-rate', '3e-6', '--dev-cases', '12',
                        '--evaluate-every', '32', '--training-budgets', '16384', '32768',
                        '--training-index-policy', 'per-budget'])
    else:
        raise ValueError('unsupported stage')
    return command


def stage_sources(config):
    admission, supervisor = base.remote_sources()
    entry = '\nprint(json.dumps(admit(sys.argv[1],sys.argv[2],sys.argv[3])))\n'
    if not admission.endswith(entry):
        raise RuntimeError('base launcher entry changed; review stage composition')
    admission = admission[:-len(entry)]
    original_guard = "attempt.startswith('native-v004-lily-')"
    if admission.count(original_guard) != 1:
        raise RuntimeError('base launcher attempt guard changed')
    admission = admission.replace(original_guard, "attempt.startswith(STAGE_CONFIG['phase']+'-v004-lily-')")
    admission += '\nSTAGE_CONFIG=' + repr(config) + '\n'
    admission += inspect.getsource(verify_stage) + '\n' + inspect.getsource(stage_worker_command)
    admission += '''
native_worker_command = worker_command
original_verify_deployment = verify_deployment
def verify_deployment(root):
    original_verify_deployment(root)
    verify_stage(root, STAGE_CONFIG)
def worker_command(root, directory):
    write_json(directory/'stage-config.json', STAGE_CONFIG, exclusive=True)
    audit=verify_stage(root, STAGE_CONFIG)
    write_json(directory/'native-prerequisite-audit.json', audit, exclusive=True)
    return stage_worker_command(root, directory, STAGE_CONFIG)
'''
    admission += entry
    return admission, supervisor


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('calibrate', 'train'))
    parser.add_argument('--native-attempt', required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--checkpoint-sha256')
    config = vars(parser.parse_args(argv))
    if not config['native_attempt'].startswith('native-v004-lily-') or Path(config['native_attempt']).name != config['native_attempt']:
        parser.error('native attempt must identify the prior native-v004-lily run')
    if config['phase'] == 'train' and (not config['checkpoint'] or not config['checkpoint_sha256']):
        parser.error('train requires --checkpoint and --checkpoint-sha256')
    if config['phase'] == 'calibrate' and (config['checkpoint'] or config['checkpoint_sha256']):
        parser.error('calibrate does not accept a checkpoint')
    here = Path(__file__).resolve().parent
    attempt = config['phase'] + '-v004-lily-' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    admission, supervisor = stage_sources(config)
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', base.HOST,
               shlex.join(['/usr/bin/python3', '-c', admission, base.ROOT, attempt, supervisor])]
    intent = dict(attempt=attempt, host=base.HOST, root=base.ROOT, stage_config=config,
                  ssh_command=command, status='intent-recorded', archive_sha256=base.ARCHIVE_SHA,
                  worker_command=stage_worker_command(Path(base.ROOT), Path(base.ROOT) / 'runs' / attempt, config))
    intent_path = here / ('launch-transfer-' + config['phase'] + '-lily-intent.json')
    base.write_json(intent_path, intent, exclusive=True)
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=45)
        base.write_json(here / ('launch-' + attempt + '-transport.json'),
                        dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr), exclusive=True)
        result.check_returncode()
        receipt = json.loads(result.stdout)
        if receipt.get('stage') != 'supervisor-started' or not receipt.get('supervisor_pid'):
            raise RuntimeError('remote admission did not report supervisor start')
        base.write_json(here / ('launch-' + attempt + '.json'), receipt, exclusive=True)
        intent.update(status='supervisor-started', supervisor_pid=receipt['supervisor_pid'])
        print(json.dumps(receipt, indent=2))
    except BaseException:
        intent.update(status='inspect-before-retry', error=traceback.format_exc())
        raise
    finally:
        base.write_json(intent_path, intent)


if __name__ == '__main__':
    main()
