"""Run frozen natural-development native headroom after CPU and native prerequisites."""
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
import launch_transfer_stage_lily as stage

SOURCE, TARGET = base.SOURCE, base.TARGET
native_worker_command = base.worker_command
FROZEN_FILES = {
    'manifest.json': '446e45a4a2a1c0f703db6688cfac672fa2b2f52ad2f383b24250381e7ac60279',
    'train.json': '0acf54973cc55308c70a747f858f5c6c4fbec11cc1299a2203a0c61c465d957e',
    'dev.json': '26310708d9aebeed4bdf242e66807b956d2357eacfe8016913308ad86477a320',
    'final.json': '9cf829d7df6e2f5e0830472e453c949bbbd6943571dd341cc77d56295ef017eb',
}
VERIFIER_FILES = {
    'verify_natural_bundle.py': 'e0130eca0518d6c29e74c84b2e842fb24449026a1e9f5c3a3ceb7f6b269da44e',
    'chat_protocol.py': base.FILES['chat_protocol.py'],
    'natural_data.py': base.FILES['natural_data.py'],
}


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_natural(root, config):
    identifier = config['diagnostic_id']
    if (not identifier or len(identifier) > 48 or
            any(char not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for char in identifier)):
        raise ValueError('invalid diagnostic identifier')
    bundle = root / 'natural-data-v001'
    if bundle.is_symlink() or not bundle.is_dir():
        raise RuntimeError('natural bundle must be a regular directory')
    for name, digest in FROZEN_FILES.items():
        path = bundle / name
        if path.is_symlink() or not path.is_file() or file_sha256(path) != digest:
            raise RuntimeError('frozen natural file changed: ' + name)
    manifest = json.loads((bundle / 'manifest.json').read_text())
    if (manifest.get('dataset') != 'THUDM/LongBench-v2'
            or manifest.get('revision') != '2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9'
            or manifest.get('document_splits_disjoint') is not True
            or manifest.get('final_outcomes_seen') is not False):
        raise RuntimeError('natural manifest provenance mismatch')
    for split, count in [('train', 128), ('dev', 48), ('final', 128)]:
        record = manifest.get('files', {}).get(split + '.json', {})
        if record.get('sha256') != FROZEN_FILES[split + '.json'] or record.get('cases') != count:
            raise RuntimeError('natural manifest file binding mismatch')
    audit_path = root / 'natural-audit-v001/verification.json'
    audit = json.loads(audit_path.read_text())
    if (audit.get('passed') is not True or audit.get('outcomes_loaded_or_seen') is not False
            or audit.get('bundle') != str(bundle)
            or audit.get('bundle_manifest_sha256') != FROZEN_FILES['manifest.json']
            or audit.get('frozen_file_sha256') != FROZEN_FILES
            or audit.get('verifier_source_sha256') != VERIFIER_FILES
            or audit.get('document_splits_disjoint') is not True
            or audit.get('expected_counts_per_budget') != dict(train=64, dev=24, final=64)
            or len(audit.get('cases', [])) != 304):
        raise RuntimeError('positive CPU audit does not bind the frozen natural bundle')
    for name, model_path in [('source', SOURCE), ('target', TARGET)]:
        record = audit.get(name, {})
        if record.get('path') != model_path or record.get('revision') != model_path.rsplit('/', 1)[1]:
            raise RuntimeError('CPU audit model identity mismatch')
    return dict(passed=True, bundle=str(bundle), frozen_file_sha256=FROZEN_FILES,
                cpu_audit_path=str(audit_path), cpu_audit_sha256=file_sha256(audit_path),
                source_path=SOURCE, target_path=TARGET, cpu_verified_cases=304,
                split='dev', cases_per_budget=24, budgets=[16384, 32768],
                development_only=True, transfer_validated=False, outcomes_loaded_or_seen=False)


def natural_worker_command(root, directory, config):
    command = native_worker_command(root, directory)
    command[4] = 'natural-native'
    command.extend(['--natural-bundle', str(root / 'natural-data-v001'),
                    '--split', 'dev', '--cases', '24', '--budgets', '16384', '32768'])
    return command


def natural_sources(config):
    admission, supervisor = stage.stage_sources(dict(config, phase='calibrate'))
    entry = '\nprint(json.dumps(admit(sys.argv[1],sys.argv[2],sys.argv[3])))\n'
    guard = "attempt.startswith(STAGE_CONFIG['phase']+'-v004-lily-')"
    if not admission.endswith(entry) or admission.count(guard) != 1:
        raise RuntimeError('stage admission composition changed; review required')
    admission = admission[:-len(entry)].replace(
        guard, "attempt.startswith('natural-v004-lily-'+STAGE_CONFIG['diagnostic_id']+'-')")
    admission += '\nFROZEN_FILES=' + repr(FROZEN_FILES) + '\nVERIFIER_FILES=' + repr(VERIFIER_FILES) + '\n'
    admission += '\n'.join(inspect.getsource(function) for function in (
        file_sha256, verify_natural, natural_worker_command))
    admission += '''
STAGE_CONFIG['phase'] = 'natural-native'
original_verify_stage = verify_stage
def verify_stage(root, config):
    verify_natural(root, config)
    return original_verify_stage(root, dict(config, phase='calibrate'))
def stage_worker_command(root, directory, config):
    audit=verify_natural(root, config)
    write_json(directory/'natural-admission-audit.json', audit, exclusive=True)
    write_json(root/('natural-diagnostic-'+config['diagnostic_id']+'-intent.json'),
               dict(attempt=directory.name, config=config, audit=audit), exclusive=True)
    return natural_worker_command(root, directory, config)
'''
    admission += entry
    return admission, supervisor


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostic-id', required=True)
    parser.add_argument('--native-attempt', required=True)
    config = vars(parser.parse_args(argv))
    identifier = config['diagnostic_id']
    if (not identifier or len(identifier) > 48 or
            any(char not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for char in identifier)):
        parser.error('diagnostic identifier must use lowercase letters, digits, hyphens')
    if not config['native_attempt'].startswith('native-v004-lily-') or Path(config['native_attempt']).name != config['native_attempt']:
        parser.error('invalid native attempt')
    here = Path(__file__).resolve().parent
    attempt = 'natural-v004-lily-' + identifier + '-' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    admission, supervisor = natural_sources(config)
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', base.HOST,
               shlex.join(['/usr/bin/python3', '-c', admission, base.ROOT, attempt, supervisor])]
    intent = dict(attempt=attempt, host=base.HOST, root=base.ROOT, diagnostic_config=config,
                  ssh_command=command, status='intent-recorded', archive_sha256=base.ARCHIVE_SHA,
                  frozen_file_sha256=FROZEN_FILES,
                  worker_command=natural_worker_command(Path(base.ROOT), Path(base.ROOT) / 'runs' / attempt, config),
                  development_only=True, transfer_validated=False)
    intent_path = here / ('launch-transfer-natural-' + identifier + '-lily-intent.json')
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
