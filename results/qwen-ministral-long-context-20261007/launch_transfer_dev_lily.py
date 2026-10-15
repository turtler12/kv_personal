"""One explicitly identified development diagnostic of a completed training run."""
import argparse
import datetime
import inspect
import json
from pathlib import Path
import shlex
import subprocess
import traceback

import launch_transfer_lily as base
import launch_transfer_stage_lily as stage

native_worker_command = base.worker_command


def verify_training_complete(root, config):
    attempt = config['training_attempt']
    if not attempt.startswith('train-v004-lily-') or Path(attempt).name != attempt:
        raise ValueError('invalid training attempt')
    diagnostic = config['diagnostic_id']
    if (not diagnostic or len(diagnostic) > 48 or
            any(char not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for char in diagnostic)):
        raise ValueError('diagnostic identifier must use lowercase letters, digits, hyphens')
    directory = root / 'runs' / attempt
    if directory.is_symlink() or not directory.resolve().is_relative_to(root.resolve()):
        raise RuntimeError('training directory must remain inside campaign root')
    supervisor = json.loads((directory / 'supervisor-status.json').read_text())
    result = json.loads((directory / 'result/status.json').read_text())
    if (supervisor.get('stage') != 'completed' or supervisor.get('returncode') != 0
            or result.get('stage') != 'complete'):
        raise RuntimeError('training attempt must be completed successfully before admission')
    checkpoint = Path(config['checkpoint'])
    if checkpoint.resolve().parent != (directory / 'result').resolve():
        raise RuntimeError('checkpoint must belong to the completed training attempt')
    provenance = json.loads((directory / 'stage-config.json').read_text())
    if (provenance.get('phase') != 'train' or
            provenance.get('native_attempt') != config['native_attempt']):
        raise RuntimeError('training provenance does not match diagnostic')
    manifest = json.loads((directory / 'result/manifest.json').read_text())
    args = manifest.get('args', {})
    if (args.get('phase') != 'train' or args.get('mode') != 'joint'
            or args.get('seed') != 20261016):
        raise RuntimeError('training mode/seed does not match joint development diagnostic')
    return dict(training_attempt=attempt, supervisor=supervisor, result=result,
                training_config=provenance, checkpoint=str(checkpoint), development_only=True)


def dev_worker_command(root, directory, config):
    command = native_worker_command(root, directory)
    command[4] = 'evaluate'
    command.extend(['--checkpoint', config['checkpoint'], '--mode', 'joint',
                    '--split', 'dev', '--cases', '12', '--budgets', '16384', '32768'])
    return command


def dev_sources(config):
    # The train verifier supplies native audit + checkpoint/sidecar hash checks.
    admission, supervisor = stage.stage_sources(dict(config, phase='train'))
    entry = '\nprint(json.dumps(admit(sys.argv[1],sys.argv[2],sys.argv[3])))\n'
    guard = "attempt.startswith(STAGE_CONFIG['phase']+'-v004-lily-')"
    if not admission.endswith(entry) or admission.count(guard) != 1:
        raise RuntimeError('stage admission composition changed; review required')
    admission = admission[:-len(entry)].replace(
        guard, "attempt.startswith('dev-v004-lily-'+STAGE_CONFIG['diagnostic_id']+'-')")
    admission += inspect.getsource(verify_training_complete) + '\n' + inspect.getsource(dev_worker_command)
    admission += '''
STAGE_CONFIG['phase'] = 'evaluate'
original_verify_stage = verify_stage
def verify_stage(root, config):
    verify_training_complete(root, config)
    return original_verify_stage(root, dict(config, phase='train'))
def stage_worker_command(root, directory, config):
    completion = verify_training_complete(root, config)
    write_json(directory/'training-completion.json', completion, exclusive=True)
    write_json(root/('dev-diagnostic-'+config['diagnostic_id']+'-intent.json'),
               dict(attempt=directory.name, config=config, development_only=True), exclusive=True)
    return dev_worker_command(root, directory, config)
'''
    admission += entry
    return admission, supervisor


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostic-id', required=True)
    parser.add_argument('--training-attempt', required=True)
    parser.add_argument('--native-attempt', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--checkpoint-sha256', required=True)
    config = vars(parser.parse_args(argv))
    diagnostic = config['diagnostic_id']
    if (not diagnostic or len(diagnostic) > 48 or
            any(char not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for char in diagnostic)):
        parser.error('diagnostic identifier must use lowercase letters, digits, hyphens')
    for key, prefix in [('native_attempt', 'native-v004-lily-'), ('training_attempt', 'train-v004-lily-')]:
        if not config[key].startswith(prefix) or Path(config[key]).name != config[key]:
            parser.error('invalid ' + key)
    here = Path(__file__).resolve().parent
    attempt = 'dev-v004-lily-' + diagnostic + '-' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    admission, supervisor = dev_sources(config)
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', base.HOST,
               shlex.join(['/usr/bin/python3', '-c', admission, base.ROOT, attempt, supervisor])]
    intent = dict(attempt=attempt, host=base.HOST, root=base.ROOT, diagnostic_config=config,
                  ssh_command=command, status='intent-recorded', archive_sha256=base.ARCHIVE_SHA,
                  worker_command=dev_worker_command(Path(base.ROOT), Path(base.ROOT) / 'runs' / attempt, config),
                  development_only=True, transfer_validated=False)
    intent_path = here / ('launch-transfer-dev-' + diagnostic + '-lily-intent.json')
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
