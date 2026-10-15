"""Start a fresh optimizer segment after auditing all prior synthetic case identities."""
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
import launch_transfer_dev_lily as dev

verify_training_complete = dev.verify_training_complete
prior_stage_worker_command = stage.stage_worker_command


def expected_case_id(seed, budget, index):
    task = ('lookup', 'composition', 'prose')[index % 3]
    namespace = f'kvx-v1:{seed}:train:b{budget}:i{index}:{task}'
    suffix = hashlib.sha256((namespace + '\0id').encode()).hexdigest()[:10].upper()
    return f'train-b{budget}-{task}-{index:05d}-{suffix}'


def continuation_plan(root, config):
    completion = verify_training_complete(root, dict(
        config, training_attempt=config['prior_attempt'], diagnostic_id=config['segment_id']))
    result = root / 'runs' / config['prior_attempt'] / 'result'
    args = json.loads((result / 'manifest.json').read_text())['args']
    steps, start = args.get('steps'), args.get('calibration_cases')
    if (args.get('training_budgets') != [16384, 32768]
            or args.get('training_index_policy') != 'per-budget'
            or args.get('natural_bundle') is not None
            or type(steps) is not int or steps <= 0 or steps % 2
            or type(start) is not int or start < 0):
        raise RuntimeError('unsupported or nonuniform prior training schedule')
    raw = (result / 'training.jsonl').read_bytes()
    rows = [json.loads(line) for line in raw.decode().splitlines()]
    if len(rows) != steps:
        raise RuntimeError('prior training rows do not cover every scheduled update')
    identifiers, hashes = set(), set()
    counts = {16384: 0, 32768: 0}
    for step, row in enumerate(rows):
        budget = [16384, 32768][step % 2]
        index = start + counts[budget]
        expected = expected_case_id(20261016, budget, index)
        digest = row.get('case_hash')
        if (type(row.get('step')) is not int or row['step'] != step + 1
                or row.get('budget') != budget or row.get('case_id') != expected
                or expected in identifiers or not isinstance(digest, str)
                or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)
                or digest in hashes):
            raise RuntimeError('prior training steps, budgets, or unique case identities are invalid')
        identifiers.add(expected)
        hashes.add(digest)
        counts[budget] += 1
    if len(set(counts.values())) != 1:
        raise RuntimeError('nonuniform completed budget counts')
    offset = start + counts[16384]
    future_ids = [expected_case_id(20261016, budget, offset + occurrence)
                  for budget in (16384, 32768) for occurrence in range(64)]
    if identifiers.intersection(future_ids):
        raise RuntimeError('future synthetic identities overlap the prior segment')
    return dict(prior_completion=completion, prior_calibration_cases=start,
                completed_updates=steps, completed_per_budget=counts,
                next_calibration_cases=offset, training_jsonl_sha256=hashlib.sha256(raw).hexdigest(),
                fresh_updates=128, fresh_per_budget=64, seed=20261016,
                training_budgets=[16384, 32768], training_index_policy='per-budget',
                prior_case_ids_sha256=hashlib.sha256('\n'.join(sorted(identifiers)).encode()).hexdigest(),
                next_case_ids_sha256=hashlib.sha256('\n'.join(sorted(future_ids)).encode()).hexdigest(),
                optimizer_reset=True, optimizer_state_restored=False,
                continuation_kind='fresh optimizer segment initialized from exact mapper checkpoint',
                development_only=True, transfer_validated=False)


def continue_worker_command(root, directory, config, plan):
    command = prior_stage_worker_command(root, directory, dict(config, phase='train'))
    command.extend(['--calibration-cases', str(plan['next_calibration_cases'])])
    return command


def continue_sources(config):
    admission, supervisor = stage.stage_sources(dict(config, phase='train'))
    entry = '\nprint(json.dumps(admit(sys.argv[1],sys.argv[2],sys.argv[3])))\n'
    guard = "attempt.startswith(STAGE_CONFIG['phase']+'-v004-lily-')"
    if not admission.endswith(entry) or admission.count(guard) != 1:
        raise RuntimeError('stage admission changed; review required')
    admission = admission[:-len(entry)].replace(
        guard, "attempt.startswith('train-v004-lily-'+STAGE_CONFIG['segment_id']+'-')")
    admission += '\n'.join(inspect.getsource(function) for function in (
        verify_training_complete, expected_case_id, continuation_plan, continue_worker_command))
    admission += '''
original_verify_stage = verify_stage
prior_stage_worker_command = stage_worker_command
def verify_stage(root, config):
    continuation_plan(root, config)
    return original_verify_stage(root, config)
def stage_worker_command(root, directory, config):
    plan=continuation_plan(root, config)
    write_json(directory/'continuation-plan.json', plan, exclusive=True)
    write_json(root/('continue-segment-'+config['segment_id']+'-intent.json'),
               dict(attempt=directory.name, config=config, plan=plan), exclusive=True)
    return continue_worker_command(root, directory, config, plan)
'''
    admission += entry
    return admission, supervisor


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--segment-id', required=True)
    parser.add_argument('--prior-attempt', required=True)
    parser.add_argument('--native-attempt', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--checkpoint-sha256', required=True)
    config = vars(parser.parse_args(argv))
    segment = config['segment_id']
    if (not segment or len(segment) > 48 or
            any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in segment)):
        parser.error('segment identifier must use lowercase letters, digits, hyphens')
    for key, prefix in [('native_attempt', 'native-v004-lily-'), ('prior_attempt', 'train-v004-lily-')]:
        if not config[key].startswith(prefix) or Path(config[key]).name != config[key]:
            parser.error('invalid ' + key)
    here = Path(__file__).resolve().parent
    attempt = 'train-v004-lily-' + segment + '-' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    admission, supervisor = continue_sources(config)
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', base.HOST,
               shlex.join(['/usr/bin/python3', '-c', admission, base.ROOT, attempt, supervisor])]
    intent = dict(attempt=attempt, host=base.HOST, root=base.ROOT, segment_config=config,
                  ssh_command=command, status='intent-recorded', archive_sha256=base.ARCHIVE_SHA,
                  optimizer_reset=True, optimizer_state_restored=False,
                  worker_command_source='Derived from verified prior schedule; exact command in remote admission receipt',
                  development_only=True, transfer_validated=False)
    intent_path = here / ('launch-transfer-continue-' + segment + '-lily-intent.json')
    base.write_json(intent_path, intent, exclusive=True)
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=45)
        base.write_json(here / ('launch-' + attempt + '-transport.json'),
                        dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr), exclusive=True)
        result.check_returncode()
        receipt = json.loads(result.stdout)
        if receipt.get('stage') != 'supervisor-started' or not receipt.get('supervisor_pid'):
            raise RuntimeError('remote admission did not report supervisor start')
        receipt.update(optimizer_reset=True, optimizer_state_restored=False)
        base.write_json(here / ('launch-' + attempt + '.json'), receipt, exclusive=True)
        intent.update(status='supervisor-started', supervisor_pid=receipt['supervisor_pid'],
                      worker_command=receipt['worker_command'])
        print(json.dumps(receipt, indent=2))
    except BaseException:
        intent.update(status='inspect-before-retry', error=traceback.format_exc())
        raise
    finally:
        base.write_json(intent_path, intent)


if __name__ == '__main__':
    main()
