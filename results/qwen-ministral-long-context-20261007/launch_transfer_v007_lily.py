"""Explicit, preregistered paired DEV experiment; never queue or preempt GPUs."""
import argparse
import datetime
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import traceback

import launch_transfer_lily as base
import launch_transfer_natural_lily as natural
import launch_transfer_v006_lily as v006
from launch_transfer_continue_lily import expected_case_id

FILES_V006 = dict(base.FILES)
FILES_V006['tokenization.py'] = 'ac145c0598b6a6b8323001cd411df996e7fb74f89338399a32fc5335351f4412'
FILES = dict(FILES_V006)
FILES['experiment.py'] = '14eb3c7516777b77bf5cf9a76a16a12f408def0aab64d98f90c377e7e0e2eb76'
DESIGN_SHA = '3d506bfc04177be596521754a59940b3b33128bf1205ab5d028480d6ad744565'
PRIOR_AUDIT_SHA = '8287549126e68d763ecbabf27718fb0ae1a4e4ed827ce3a4fd1a51f49ab026e9'
INITIAL_SHA = '767e6b3afe4a5da4256241468e679f7feed5122e4f74cd887fa6718643df9b6a'
INITIAL_ATTEMPT = 'train-v004-lily-joint256-fresh-20261014T030119816768Z'
ALIGNMENT_SHA = 'e67d267931d076627a43efbc340ccc1832c0369a4ba417acb478489d382b4211'
ARMS = ('uniform', 'fact-mixed')
SOURCE, TARGET = base.SOURCE, base.TARGET
native_worker_command = base.worker_command


def hash_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def regular_path(root, path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise RuntimeError('required regular file is absent or outside campaign root: ' + str(path))
    return path


def read_record(root, path, expected_sha=None):
    path = regular_path(root, path)
    if expected_sha and hash_file(path) != expected_sha:
        raise RuntimeError('prerequisite receipt hash mismatch: ' + path.name)
    return json.loads(path.read_text())


def load_prepared(here):
    prepared = json.loads((here / 'src-v007-lily-prepared.json').read_text())
    expected = dict(version='src-v007', destination_host=base.HOST,
                    destination_directory=base.ROOT + '/src-v007', files=FILES)
    if any(prepared.get(key) != value for key, value in expected.items()):
        raise RuntimeError('unexpected immutable version-seven manifest')
    candidate = json.loads((here / 'fact-supervision-candidate-v007/candidate-manifest.json').read_text())
    if candidate.get('files') != FILES or candidate.get('base_files') != FILES_V006:
        raise RuntimeError('candidate does not match the reviewed v006 experiment-only change')
    if hash_file(here / 'deployment-bundles/src-v007-lily.tar.gz') != prepared.get('archive_sha256'):
        raise RuntimeError('version-seven archive hash mismatch')
    read_record(here, here / 'fact-supervision-v007-design-preregistered.json', DESIGN_SHA)
    return prepared


def verify_common(root):
    design = read_record(root, root / 'fact-supervision-v007-design-preregistered.json', DESIGN_SHA)
    regular_path(root, root / design['design_file'])
    if hash_file(root / design['design_file']) != design['design_sha256']:
        raise RuntimeError('preregistered design document changed')
    preflight = read_record(root, root / 'transfer-v007-lily-cpu-preflight.json')
    expected = dict(passed=True, version='src-v007', files=FILES, source=SOURCE, target=TARGET,
                    gpu_work_performed=False, weights_loaded=False)
    if any(preflight.get(key) != value for key, value in expected.items()) or any(
            preflight.get(key) is not expected[key] for key in ('passed', 'gpu_work_performed', 'weights_loaded')):
        raise RuntimeError('version-seven CPU preflight is absent or unbound')
    return design


def verify_native(root, config):
    attempt = config.get('native_attempt')
    if not attempt or not attempt.startswith('native-v007-lily-') or Path(attempt).name != attempt:
        raise RuntimeError('a new version-seven native attempt is required')
    audit = read_record(root, root / 'native-v007-lily-prerequisite-audit.json')
    expected = dict(passed=True, failures=[], development_only=True, transfer_validated=False,
                    source_version='src-v007', files=FILES, seed=20261016, native_attempt=attempt)
    if any(audit.get(key) != value for key, value in expected.items()) or any(
            audit.get(key) is not expected[key] for key in ('passed', 'development_only', 'transfer_validated')):
        raise RuntimeError('new native prerequisite audit does not bind version seven')
    completed_attempt(root, attempt)
    launch = read_record(root, root / 'runs' / attempt / 'launch-receipt.json')
    if launch.get('files') != FILES or launch.get('stage') != 'supervisor-started':
        raise RuntimeError('native launch source binding mismatch')
    return audit


def completed_attempt(root, attempt):
    if Path(attempt).name != attempt:
        raise RuntimeError('invalid attempt identity')
    directory = root / 'runs' / attempt
    supervisor = read_record(root, directory / 'supervisor-status.json')
    status = read_record(root, directory / 'result/status.json')
    if (supervisor.get('stage') != 'completed' or type(supervisor.get('returncode')) is not int
            or supervisor['returncode'] != 0 or status.get('stage') != 'complete'):
        raise RuntimeError('attempt must be completed before admission: ' + attempt)
    return directory


def verify_checkpoint(root, path, expected_sha, step, geometry):
    path = regular_path(root, path)
    receipt = read_record(root, path.with_suffix('.json'))
    if (receipt.get('name') != path.name or receipt.get('sha256') != expected_sha
            or hash_file(path) != expected_sha or receipt.get('metadata', {}).get('step') != step):
        raise RuntimeError('checkpoint content, receipt, or fixed step mismatch')
    # The admission interpreter has no torch. Inspect the exact mapper-only
    # checkpoint using the existing model runtime, explicitly without CUDA.
    script = ("import json,sys,torch; c=torch.load(sys.argv[1],map_location='cpu',weights_only=True); "
              "print(json.dumps({k:c[k] for k in ('mode','metadata','geometry','source_revision','target_revision')}))")
    process = subprocess.run([str(root / 'runtime/bin/python'), '-c', script, str(path)],
                             env=dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',
                                      TRANSFORMERS_OFFLINE='1'), capture_output=True, text=True, timeout=120)
    if process.returncode:
        raise RuntimeError('CPU checkpoint inspection failed: ' + repr(dict(
            returncode=process.returncode, stdout=process.stdout, stderr=process.stderr)))
    payload = json.loads(process.stdout)
    if (payload.get('mode') != 'joint' or payload.get('metadata') != receipt.get('metadata')
            or payload.get('geometry') != geometry or payload.get('source_revision') != SOURCE.rsplit('/', 1)[1]
            or payload.get('target_revision') != TARGET.rsplit('/', 1)[1]):
        raise RuntimeError('checkpoint payload mode, revisions, geometry, or metadata mismatch')
    return dict(path=str(path), sha256=expected_sha, receipt=receipt, payload=payload,
                payload_inspection_cuda_visible_devices='')


def verify_initial(root, config):
    expected_path = root / 'runs' / INITIAL_ATTEMPT / 'result/best.pt'
    if config.get('checkpoint') != str(expected_path) or config.get('checkpoint_sha256') != INITIAL_SHA:
        raise RuntimeError('paired training must use the preregistered initial checkpoint')
    audit = read_record(root, root / 'train-joint256-completion-audit.json', PRIOR_AUDIT_SHA)
    if (audit.get('attempt') != INITIAL_ATTEMPT or audit.get('passed_integrity_checks') is not True
            or audit.get('training_updates_verified') != 128 or audit.get('cumulative_fresh_updates') != 256
            or audit.get('both_models_frozen') is not True or audit.get('final_outcomes_seen') is not False
            or audit.get('checkpoint_receipt', {}).get('sha256') != INITIAL_SHA):
        raise RuntimeError('prior completed joint256 audit is inconsistent')
    directory = completed_attempt(root, INITIAL_ATTEMPT)
    manifest = read_record(root, directory / 'result/manifest.json')
    if (manifest.get('args', {}).get('mode') != 'joint' or manifest['args'].get('seed') != 20261016):
        raise RuntimeError('prior completed checkpoint is not the pinned joint experiment')
    return verify_checkpoint(root, expected_path, INITIAL_SHA, 64, manifest['mapper_geometry'])


def expected_training_args(arm):
    return dict(phase='train', mode='joint', steps=128, learning_rate=3e-6, seed=20261016,
                chunk_size=512, calibration_cases=188, training_budgets=[16384, 32768],
                training_index_policy='per-budget', dev_cases=12, evaluate_every=32,
                cache_supervision_policy=arm, evaluation_start_index=0, natural_bundle=None)


def operation_key(config):
    return config['phase'] + '-' + (config.get('arm') or 'prerequisite')


def paired_worker_command(root, directory, config):
    command = native_worker_command(root, directory)
    if config['phase'] == 'native':
        return command
    command[4] = config['phase']
    command.extend(['--checkpoint', config['checkpoint'], '--mode', 'joint'])
    if config['phase'] == 'train':
        command.extend(['--steps', '128', '--learning-rate', '3e-6', '--dev-cases', '12',
                        '--evaluate-every', '32', '--calibration-cases', '188',
                        '--training-budgets', '16384', '32768', '--training-index-policy', 'per-budget',
                        '--cache-supervision-policy', config['arm']])
    elif config['phase'] == 'evaluate':
        command.extend(['--split', 'dev', '--cases', '24', '--evaluation-start-index', '12',
                        '--budgets', '16384', '32768'])
    else:
        raise ValueError('unsupported paired phase')
    return command


def verify_paired_arm(root, arm, native_attempt):
    intent = read_record(root, root / ('v007-train-' + arm + '-intent.json'))
    config = intent.get('config', {})
    attempt = intent.get('attempt', '')
    expected_config = dict(phase='train', arm=arm, native_attempt=native_attempt,
                           checkpoint=str(root / 'runs' / INITIAL_ATTEMPT / 'result/best.pt'),
                           checkpoint_sha256=INITIAL_SHA)
    if (intent.get('design_sha256') != DESIGN_SHA or intent.get('files') != FILES
            or config != expected_config or not attempt.startswith('train-v007-lily-' + arm + '-')):
        raise RuntimeError('paired training intent/provenance mismatch')
    directory = completed_attempt(root, attempt)
    if read_record(root, directory / 'v007-config.json') != config:
        raise RuntimeError('paired training config differs from its exclusive intent')
    launch = read_record(root, directory / 'launch-receipt.json')
    if (launch.get('files') != FILES or launch.get('stage') != 'supervisor-started'
            or launch.get('worker_command') != paired_worker_command(root, directory, config)):
        raise RuntimeError('paired training launch/source/command binding mismatch')
    manifest = read_record(root, directory / 'result/manifest.json')
    args = manifest.get('args', {})
    expected = dict(expected_training_args(arm), checkpoint=expected_config['checkpoint'],
                    root=str(root), output=str(directory / 'result'))
    if any(args.get(key) != value for key, value in expected.items()):
        raise RuntimeError('paired training configuration differs from preregistration')
    if (manifest.get('loaded_checkpoint', {}).get('sha256') != INITIAL_SHA
            or manifest['loaded_checkpoint'].get('saved_mode') != 'joint'
            or manifest.get('source_revision') != SOURCE.rsplit('/', 1)[1]
            or manifest.get('target_revision') != TARGET.rsplit('/', 1)[1]):
        raise RuntimeError('paired training initial checkpoint/model provenance mismatch')
    frozen = [json.loads(line) for line in regular_path(root, directory / 'frozen-model-audit.jsonl').read_text().splitlines()]
    if len(frozen) != 2 or any(row.get('training') is not False or row.get('trainable_parameters') != 0 for row in frozen):
        raise RuntimeError('paired training frozen model proof is missing')
    raw = regular_path(root, directory / 'result/training.jsonl').read_bytes()
    rows = [json.loads(line) for line in raw.decode().splitlines()]
    if len(rows) != 128:
        raise RuntimeError('paired training must complete exactly 128 updates')
    identities, hashes = [], set()
    front = len(manifest['target_front'])
    for number, row in enumerate(rows):
        budget = (16384, 32768)[number % 2]
        expected_id = expected_case_id(20261016, budget, 188 + number // 2)
        digest = row.get('case_hash')
        supervision = row.get('cache_supervision', {})
        positions = supervision.get('positions', [])
        if (type(row.get('step')) is not int or row['step'] != number + 1
                or row.get('budget') != budget or row.get('case_id') != expected_id
                or not isinstance(digest, str) or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest) or digest in hashes
                or any(type(row.get(key)) not in (int, float) or not math.isfinite(row[key])
                       for key in ('loss', 'cache_loss', 'gradient_norm'))
                or supervision.get('policy') != arm or supervision.get('sample_count') != 128
                or len(positions) != 128 or any(type(p) is not int or not front <= p < budget for p in positions)
                or supervision.get('uniform_sample_count') != (128 if arm == 'uniform' else 64)
                or supervision.get('fact_sample_count') != (0 if arm == 'uniform' else 64)
                or supervision.get('duplicate_count') != 128 - len(set(positions))):
            raise RuntimeError('paired training rows/identities/supervision are invalid')
        hashes.add(digest)
        identities.append((expected_id, digest, budget))
    endpoint = directory / 'result/step-00128.pt'
    receipt = read_record(root, endpoint.with_suffix('.json'))
    proof = verify_checkpoint(root, endpoint, receipt.get('sha256'), 128, manifest['mapper_geometry'])
    return dict(attempt=attempt, identities=identities, endpoint=proof,
                training_rows_sha256=hashlib.sha256(raw).hexdigest())


def verify_phase(root, config):
    if config['phase'] == 'native':
        if any(config.get(key) is not None for key in ('arm', 'checkpoint', 'checkpoint_sha256', 'native_attempt')):
            raise RuntimeError('native phase cannot accept arm/checkpoint/native prerequisite')
        return dict(phase='native', development_only=True, transfer_validated=False)
    if config.get('arm') not in ARMS or config['phase'] not in ('train', 'evaluate'):
        raise RuntimeError('unsupported paired phase or arm')
    native = verify_native(root, config)
    if config['phase'] == 'train':
        return dict(native=native, initial=verify_initial(root, config), optimizer_reset=True,
                    optimizer_state_restored=False, development_only=True, transfer_validated=False)
    pair = {arm: verify_paired_arm(root, arm, config['native_attempt']) for arm in ARMS}
    if pair['uniform']['identities'] != pair['fact-mixed']['identities']:
        raise RuntimeError('paired training arms did not see identical fresh cases')
    endpoint = pair[config['arm']]['endpoint']
    if config.get('checkpoint') != endpoint['path'] or config.get('checkpoint_sha256') != endpoint['sha256']:
        raise RuntimeError('evaluation requires this arm fixed step-00128.pt endpoint, never best.pt')
    return dict(native=native, pair=pair, fixed_endpoint=endpoint,
                development_only=True, transfer_validated=False)


def version_sources(config, prepared):
    admission, supervisor = base.remote_sources()
    replace = v006.guarded_replace
    admission = replace(admission, 'src-v004', 'src-v007', 3)
    supervisor = replace(supervisor, 'src-v004', 'src-v007', 1)
    admission = replace(admission, 'transfer-v004-lily-cpu-preflight', 'transfer-v007-lily-cpu-preflight', 1)
    admission = replace(admission, "attempt.startswith('native-v004-lily-')",
                        "attempt.startswith(V007_CONFIG['phase']+'-v007-lily-'+(V007_CONFIG.get('arm') or 'prerequisite')+'-')", 1)
    for old, new in [('ARCHIVE_SHA=' + repr(base.ARCHIVE_SHA), 'ARCHIVE_SHA=' + repr(prepared['archive_sha256'])),
                     ('FILES=' + repr(base.FILES) + '\n', 'FILES=' + repr(FILES) + '\n')]:
        admission = replace(admission, old, new, 1)
        supervisor = replace(supervisor, old, new, 1)
    entry = '\nprint(json.dumps(admit(sys.argv[1],sys.argv[2],sys.argv[3])))\n'
    if not admission.endswith(entry):
        raise RuntimeError('base entry changed; review composition')
    admission = admission[:-len(entry)] + '\nimport math\n'
    constants = dict(V007_CONFIG=config, FILES_V006=FILES_V006, DESIGN_SHA=DESIGN_SHA,
                     PRIOR_AUDIT_SHA=PRIOR_AUDIT_SHA, INITIAL_SHA=INITIAL_SHA,
                     INITIAL_ATTEMPT=INITIAL_ATTEMPT, ALIGNMENT_SHA=ALIGNMENT_SHA,
                     ARMS=ARMS, FROZEN_FILES=natural.FROZEN_FILES)
    admission += '\n'.join(name + '=' + repr(value) for name, value in constants.items()) + '\n'
    alignment = inspect.getsource(v006.verify_alignment_audit)
    alignment = alignment.replace('natural.FROZEN_FILES', 'FROZEN_FILES').replace('base.SOURCE', 'SOURCE').replace('base.TARGET', 'TARGET')
    alignment = alignment.replace("base.FILES['tokenization.py']", repr(base.FILES['tokenization.py']))
    admission += inspect.getsource(v006.verify_boundary_proofs) + '\n' + alignment + '\n'
    for function in (hash_file, regular_path, read_record, verify_common, verify_native, completed_attempt,
                     verify_checkpoint, verify_initial, expected_training_args, operation_key,
                     expected_case_id, paired_worker_command, verify_paired_arm, verify_phase):
        admission += inspect.getsource(function) + '\n'
    admission += '''
native_worker_command = worker_command
prior_verify_deployment = verify_deployment
def verify_deployment(root):
    prior_verify_deployment(root)
    verify_common(root)
    verify_alignment_audit(root, FILES_V006, ALIGNMENT_SHA)
def worker_command(root, directory):
    proof = verify_phase(root, V007_CONFIG)
    related = verify_alignment_audit(root, FILES_V006, ALIGNMENT_SHA)
    related.update(source_version='src-v006', relationship='unchanged tokenization/model/data prerequisites only; not a v007 audit')
    write_json(directory/'related-v006-alignment-proof.json', related, exclusive=True)
    write_json(directory/'v007-admission-proof.json', proof, exclusive=True)
    write_json(directory/'v007-config.json', V007_CONFIG, exclusive=True)
    write_json(root/('v007-'+operation_key(V007_CONFIG)+'-intent.json'),
               dict(attempt=directory.name, config=V007_CONFIG, design_sha256=DESIGN_SHA,
                    files=FILES, development_only=True, transfer_validated=False), exclusive=True)
    return paired_worker_command(root, directory, V007_CONFIG)
'''
    return admission + entry, supervisor


def parse_config(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('native', 'train', 'evaluate'))
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--native-attempt')
    parser.add_argument('--checkpoint')
    parser.add_argument('--checkpoint-sha256')
    config = vars(parser.parse_args(argv))
    if config['phase'] == 'native':
        if any(config[key] is not None for key in ('arm', 'native_attempt', 'checkpoint', 'checkpoint_sha256')):
            parser.error('native does not accept arm, checkpoint or native-attempt')
    else:
        if not all(config[key] for key in ('arm', 'native_attempt', 'checkpoint', 'checkpoint_sha256')):
            parser.error('train/evaluate require arm, native-attempt, checkpoint and exact SHA256')
        attempt = config['native_attempt']
        if not attempt.startswith('native-v007-lily-') or Path(attempt).name != attempt:
            parser.error('a new native-v007-lily prerequisite is required')
        digest = config['checkpoint_sha256']
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            parser.error('invalid checkpoint SHA256')
        if config['phase'] == 'evaluate' and Path(config['checkpoint']).name != 'step-00128.pt':
            parser.error('paired evaluation accepts only fixed step-00128.pt, never best.pt')
    return config


def main(argv=None):
    config = parse_config(argv)
    here = Path(__file__).resolve().parent
    prepared = load_prepared(here)
    attempt = (config['phase'] + '-v007-lily-' + (config.get('arm') or 'prerequisite') + '-' +
               datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    admission, supervisor = version_sources(config, prepared)
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', base.HOST,
               shlex.join(['/usr/bin/python3', '-c', admission, base.ROOT, attempt, supervisor])]
    intent_path = here / ('launch-transfer-v007-' + operation_key(config) + '-lily-intent.json')
    intent = dict(attempt=attempt, config=config, host=base.HOST, root=base.ROOT,
                  files=FILES, design_sha256=DESIGN_SHA, archive_sha256=prepared['archive_sha256'],
                  status='intent-recorded', ssh_command=command,
                  worker_command=paired_worker_command(Path(base.ROOT), Path(base.ROOT) / 'runs' / attempt, config),
                  development_only=True, transfer_validated=False)
    base.write_json(intent_path, intent, exclusive=True)
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=360)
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
