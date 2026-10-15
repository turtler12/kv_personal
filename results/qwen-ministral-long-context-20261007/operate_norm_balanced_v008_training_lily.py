"""Fixed v008 training and paired DEV admission after the throwaway preflight."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path('/home/ubuntu/qwen-ministral-long-context-20261007')
PREFLIGHT = ROOT / 'norm-balanced-v008-operator-v001'
VERSION = 'norm-balanced-v008-training-operator-v001'
CONTROL = ROOT / 'runs/train-v007-lily-fact-mixed-20261014T041944346954Z/result/step-00128.pt'
CONTROL_SHA = '59a7a4039c3bb0de096c5dadbc29766a151230d6ea714977ff4963c078474026'
STAGES = {'train': 7200, 'evaluate_control': 3600, 'evaluate_treatment': 3600}


def helpers(deployment_sha, operator_sha):
    import hashlib
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != operator_sha:
        raise ValueError('training operator bytes changed')
    path = PREFLIGHT / 'operate_norm_balanced_v008_lily.py'
    manifest_path = PREFLIGHT / 'deployment.json'
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != deployment_sha:
        raise ValueError('preflight deployment changed')
    manifest = json.loads(manifest_path.read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['files'][path.name]:
        raise ValueError('preflight operator changed')
    spec = importlib.util.spec_from_file_location('v008_preflight_operator', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.verify_deployment(PREFLIGHT, deployment_sha)
    return module


def completed(p, directory, stage, deployment_sha, operator_sha=None):
    directory = Path(directory)
    p.require(directory.parent == ROOT / 'runs'
              and directory.name.startswith('norm-balanced-v008-lily-' + stage + '-'), 'unexpected prerequisite path')
    status = json.loads((directory / 'supervisor-status.json').read_text())
    receipt = json.loads((directory / 'worker-receipt.json').read_text())
    p.require(status.get('stage') == 'completed' and status.get('returncode') == 0, 'prerequisite incomplete')
    p.require(receipt.get('stage') == stage and receipt.get('status') == 'complete'
              and receipt.get('deployment_sha256') == deployment_sha, 'prerequisite identity mismatch')
    if operator_sha:
        p.require(receipt.get('operator_sha256') == operator_sha, 'prerequisite operator differs')
    return receipt


def check_preflight(p, directory, deployment_sha):
    receipt = completed(p, directory, 'gpu_train_case_preflight', deployment_sha)
    result = p.read_bound(Path(directory) / 'result/preflight.json', receipt['result_sha256'])
    p.positive_preflight(result)
    launch = json.loads((Path(directory) / 'launch-receipt.json').read_text())
    cpu_directory = Path(launch['cpu_proof']['directory'])
    p.require(p.sha_file(cpu_directory / 'worker-receipt.json') == launch['cpu_proof']['receipt_sha256'], 'CPU proof changed')
    p.validate_cpu(PREFLIGHT, deployment_sha, cpu_directory)
    cpu = json.loads((cpu_directory / 'result/cpu-preflight.json').read_text())
    row = next(r for r in cpu['rows'] if r['budget'] == 32768)
    p.require(result['row']['case_id'] == row['case_id'] and result['row']['case_hash'] == row['case_hash'], 'GPU/CPU case differs')
    p.require(result['row']['cache_supervision'] == row['sampling'], 'GPU/CPU sampling differs')
    return dict(directory=str(directory), receipt_sha256=p.sha_file(Path(directory) / 'worker-receipt.json'))


def training_result(p, directory):
    directory = Path(directory)
    rows = [json.loads(line) for line in (directory / 'training.jsonl').read_text().splitlines()]
    p.require(len(rows) == 128 and [r['step'] for r in rows] == list(range(1, 129)), '128 fixed updates required')
    for i, row in enumerate(rows):
        p.require(row['training_schedule_step_index'] == i and row['budget'] == (16384, 32768)[i % 2], 'TRAIN order differs')
        probe = row['norm_balance']
        p.require(all(type(probe.get(k)) in (int, float) and math.isfinite(probe[k]) and probe[k] > 0
                      for k in ('behavior_norm', 'cache_norm')), 'invalid component norms')
        expected = .1 * probe['behavior_norm'] / probe['cache_norm']
        p.require(math.isfinite(expected) and expected > 0 and probe['applied_lambda'] == min(5000., max(.05, expected)), 'invalid training coefficient')
        p.require(probe['probe_state_unchanged'] is True and probe['probe_gradients_released'] is True, 'probe changed state')
        p.require(probe.get('probe_state_before') == probe.get('probe_state_after')
                  and set(probe.get('probe_state_before', {})) == {'mapper', 'configuration', 'gradients', 'optimizer'}, 'probe state proof missing or changed')
        p.require(row['frozen_lms'] == {n: dict(trainable_parameters=0, populated_gradients=0) for n in ('source', 'target')}, 'LM freeze failed')
    selection = json.loads((directory / 'selection.json').read_text())
    p.require(selection.get('selected_step') == 128 and selection.get('checkpoint') == 'step-00128.pt'
              and selection.get('policy') == 'fixed-endpoint' and selection.get('final_set_used') is False
              and selection.get('dev_outcomes_used_for_selection') is False, 'fixed endpoint required')
    checkpoint = directory / 'step-00128.pt'
    sidecar = json.loads(checkpoint.with_suffix('.json').read_text())
    p.require(sidecar['metadata']['step'] == 128 and p.sha_file(checkpoint) == sidecar['sha256'], 'fixed checkpoint changed')
    return dict(checkpoint=str(checkpoint), sha256=sidecar['sha256'], selection=selection, updates=128)


def arguments(p, stage, output, checkpoint):
    p.require(stage in STAGES, 'unsupported stage')
    if stage == 'train':
        args = p.experiment_args(output)
        p.require(args[-1] == '--norm-balance-preflight', 'unexpected frozen preflight arguments')
        return args[:-1]
    return ['evaluate', '--root', str(ROOT), '--output', str(output), '--checkpoint', str(checkpoint),
            '--mode', 'joint', '--rank', '64', '--seed', '20261016', '--chunk-size', '512',
            '--split', 'dev', '--cases', '24', '--budgets', '16384', '32768', '--evaluation-start-index', '36']


def prerequisite(p, stage, deployment_sha, operator_sha, preflight_directory, training_directory):
    proof = {'preflight': check_preflight(p, preflight_directory, deployment_sha)}
    checkpoint = p.INITIAL
    if stage != 'train':
        receipt = completed(p, training_directory, 'train', deployment_sha, operator_sha)
        endpoint = training_result(p, Path(training_directory) / 'result')
        p.require(endpoint == receipt['endpoint'], 'training endpoint proof changed')
        proof['training'] = dict(directory=str(training_directory), endpoint=endpoint)
        checkpoint = endpoint['checkpoint']
        if stage == 'evaluate_control':
            p.require(p.sha_file(CONTROL) == CONTROL_SHA, 'fixed v007 control changed')
            checkpoint = str(CONTROL)
    proof['checkpoint'] = str(checkpoint)
    proof['checkpoint_sha256'] = p.sha_file(checkpoint)
    return proof


def admit(args):
    p = helpers(args.deployment_sha256, args.operator_sha256)
    p.require(args.stage in STAGES, 'unsupported stage')
    p.require(Path(args.attempt).name == args.attempt and args.attempt.startswith('norm-balanced-v008-lily-' + args.stage + '-'), 'invalid attempt')
    directory = ROOT / 'runs' / args.attempt
    directory.mkdir(exist_ok=False)
    receipt = dict(stage='checking', operation=args.stage, deployment_sha256=args.deployment_sha256,
                   operator_sha256=args.operator_sha256, attempt=args.attempt)
    p.write_json(directory / 'launch-receipt.json', receipt, True)
    fds = []
    try:
        p.write_json(ROOT / (VERSION + '-' + args.stage + '-intent.json'), receipt, True)
        receipt['prerequisites'] = prerequisite(p, args.stage, args.deployment_sha256, args.operator_sha256,
                                               args.preflight_directory, args.training_directory)
        g = p.gradient(PREFLIGHT)
        base, _ = g.helper_namespace(PREFLIGHT)
        locks = [ROOT / 'campaign-supervisor.lock', ROOT / 'source64-resource.lock',
                 Path('/tmp/onetriangle-gpu-0.lock'), Path('/tmp/onetriangle-gpu-1.lock')]
        fds = base['acquire_locks'](locks)
        receipt['gpu_admission'] = base['verify_empty_gpus']()
        p.require(g.mem_available() >= g.MIN_AVAILABLE, 'insufficient host RAM')
        receipt['locks'] = list(map(str, locks))
        common = ['--stage', args.stage, '--deployment-sha256', args.deployment_sha256,
                  '--operator-sha256', args.operator_sha256, '--preflight-directory', args.preflight_directory]
        if args.training_directory:
            common += ['--training-directory', args.training_directory]
        command = [str(ROOT / 'runtime/bin/python'), '-u', str(Path(__file__).resolve()), '_worker',
                   '--directory', str(directory), *common]
        supervisor = ['/usr/bin/python3', str(Path(__file__).resolve()), '_supervise', '--directory', str(directory),
                      '--descriptors', json.dumps(fds), '--command', json.dumps(command), *common]
        with (directory / 'supervisor.log').open('x') as log:
            process = subprocess.Popen(supervisor, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, close_fds=True, pass_fds=tuple(fds))
        receipt.update(stage='supervisor-started', supervisor_pid=process.pid, command=command,
                       hard_wall_seconds=STAGES[args.stage], max_group_rss_bytes=64 * 1024**3)
        p.write_json(directory / 'launch-receipt.json', receipt)
        return receipt
    except BaseException:
        receipt.update(stage='admission-failed', error=traceback.format_exc())
        p.write_json(directory / 'launch-receipt.json', receipt)
        raise
    finally:
        for fd in fds:
            os.close(fd)


def worker(args):
    p = helpers(args.deployment_sha256, args.operator_sha256)
    directory = Path(args.directory)
    receipt = dict(stage=args.stage, status='running', deployment_sha256=args.deployment_sha256,
                   operator_sha256=args.operator_sha256, scientific_success=False)
    p.write_json(directory / 'worker-receipt.json', receipt, True)
    try:
        p.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '0,1', 'wrong device visibility')
        proof = prerequisite(p, args.stage, args.deployment_sha256, args.operator_sha256,
                             args.preflight_directory, args.training_directory)
        p.verify_assets()
        core = PREFLIGHT / 'core'
        sys.path.insert(0, str(core))
        import experiment
        p.require(Path(experiment.__file__).resolve() == core / 'experiment.py', 'wrong implementation')
        experiment.SOURCE_PATH = p.SOURCE
        output = directory / 'result'
        experiment.main(arguments(p, args.stage, output, proof['checkpoint']))
        p.require(json.loads((output / 'status.json').read_text())['stage'] == 'complete', 'experiment incomplete')
        if args.stage == 'train':
            receipt['endpoint'] = training_result(p, output)
        else:
            rows = [json.loads(line) for line in (output / 'dev-rows.jsonl').read_text().splitlines()]
            p.require(len(rows) == 48 and all(r['split'] == 'dev' for r in rows), 'DEV panel incomplete')
        receipt.update(status='complete', prerequisites=proof)
    except BaseException:
        receipt.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        p.write_json(directory / 'worker-receipt.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('admit', '_worker', '_supervise'))
    for name in ('stage', 'deployment-sha256', 'operator-sha256', 'preflight-directory'):
        parser.add_argument('--' + name, required=True)
    for name in ('attempt', 'directory', 'training-directory', 'descriptors', 'command'):
        parser.add_argument('--' + name)
    args = parser.parse_args()
    if args.action == 'admit':
        result = admit(args)
    elif args.action == '_worker':
        result = worker(args)
    else:
        p = helpers(args.deployment_sha256, args.operator_sha256)
        p.require(args.stage in STAGES, 'unsupported supervisor stage')
        result = p.gradient(PREFLIGHT).supervise(args.directory, json.loads(args.descriptors), json.loads(args.command),
                                               'gpu', seconds=STAGES[args.stage], rss_limit=64 * 1024**3)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
