"""Explicit CPU / throwaway TRAIN preflight only. Never initiates SSH or queues."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback
from types import SimpleNamespace

ROOT = '/home/ubuntu/qwen-ministral-long-context-20261007'
HOST = 'ubuntu@68.209.73.165'
VERSION = 'norm-balanced-v008-operator-v001'
OPERATOR = 'operate_norm_balanced_v008_lily.py'
GRADIENT_SHA = '28fdea762fce314a9d43f727fe1b3495f5587451a5b9f06e61b97c75bc35860f'
CANDIDATE_SHA = '1286ed08c46715db8300599fc3d041bc89a26c63ea184dfadca8d5db37911824'
ASSET_BINDING = ROOT + '/runs/mapper-gradient-v001-lily-bind-20261014T075934079251Z/cpu-bindings.json'
ASSET_SHA = 'cb1b3a9406772bece51e4701cc43e2e56f448f65e04452c69e0dde50924027b3'
INITIAL = ROOT + '/runs/train-v004-lily-joint256-fresh-20261014T030119816768Z/result/best.pt'
INITIAL_SHA = '767e6b3afe4a5da4256241468e679f7feed5122e4f74cd887fa6718643df9b6a'
SOURCE = '/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218'
TARGET = '/home/ubuntu/.cache/huggingface/hub/models--mistralai--Ministral-3-14B-Instruct-2512-BF16/snapshots/62fe147ff09274aafff903249ac86f3e6c827a85'
DOCUMENTS = {
    'NORM-BALANCED-V008-DEVELOPMENT-PLAN.md': '86f04fd07106496cc2b52aff4460462ea248404c4f395d3bc2fb9171afa11dc4',
    'norm-balanced-v008-design-preregistered.json': '60efdb04b2bd3bc94ed0b3472323a1c410c5c996df25eb9aa689fe84aa5cd0f9',
    'norm-balanced-v008-resource-preregistered.json': '98c7796133fd4e25553acbefd151876cf0827ac096012ac7f583944dc49ab9d6',
    'norm-balanced-v008-control-semantics.json': 'aa65c741d8ce94d9f0f9452f07429cc6ce9e3763e81897d993213fe7fab4ab5b',
}
STAGES = {'cpu_preflight': (600, 8 * 1024**3), 'gpu_train_case_preflight': (1800, 64 * 1024**3)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_bound(path, expected):
    require(sha_file(path) == expected, 'hash mismatch: ' + str(path))
    return json.loads(Path(path).read_text())


def write_json(path, value, exclusive=False):
    path = Path(path)
    temp = path if exclusive else path.with_name(path.name + '.tmp')
    with temp.open('x' if exclusive else 'w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    if not exclusive:
        temp.replace(path)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gradient(bundle):
    path = Path(bundle) / 'operate_gradient_lily.py'
    require(sha_file(path) == GRADIENT_SHA, 'reviewed supervisor changed')
    return load_module(path, 'norm_balance_gradient_operator')


def payload_names(core):
    return ({'core/' + name for name in core} | set(DOCUMENTS)
            | {OPERATOR, 'operate_gradient_lily.py', 'helpers.json', 'candidate-manifest.json'})


def package(campaign, output_archive):
    campaign = Path(campaign)
    candidate = campaign / 'norm-balanced-candidate-v008'
    manifest = read_bound(candidate / 'candidate-manifest.json', CANDIDATE_SHA)
    core = manifest['payload_files']
    require(len(core) == 8 and set(core) == set(manifest['base_files']) | {'norm_balance.py'}, 'core allowlist')
    payload = {'core/' + name: (candidate / name).read_bytes() for name in core}
    require(all(hashlib.sha256(payload['core/' + n]).hexdigest() == h for n, h in core.items()), 'core changed')
    for name, expected in DOCUMENTS.items():
        payload[name] = (campaign / name).read_bytes()
        require(hashlib.sha256(payload[name]).hexdigest() == expected, 'frozen document changed')
    payload['candidate-manifest.json'] = (candidate / 'candidate-manifest.json').read_bytes()
    payload[OPERATOR] = Path(__file__).read_bytes()
    path = campaign / 'mapper-gradient-diagnostic-v001/operate_gradient_lily.py'
    require(sha_file(path) == GRADIENT_SHA, 'gradient dependency changed')
    payload[path.name] = path.read_bytes()
    g = load_module(path, 'norm_gradient_packaging')
    base_path = campaign / 'launch_transfer_lily.py'
    native_path = campaign / 'native-reconstruction-diagnostic-v001/bindings.py'
    require(sha_file(base_path) == g.BASE_SHA and sha_file(native_path) == g.NATIVE_BINDING_SHA, 'helper dependency changed')
    base = load_module(base_path, 'norm_base_packaging')
    native = load_module(native_path, 'norm_native_packaging')
    admission, _ = base.remote_sources()
    ending = '\nprint(json.dumps(admit(sys.argv[1],sys.argv[2],sys.argv[3])))\n'
    require(admission.endswith(ending), 'unexpected helper shape')
    helpers = dict(base_sha256=g.BASE_SHA, native_binding_sha256=g.NATIVE_BINDING_SHA,
                   admission_source=admission[:-len(ending)],
                   fingerprint_source=inspect.getsource(native.runtime_fingerprint),
                   fingerprint_packages=list(native.PACKAGES))
    payload['helpers.json'] = (json.dumps(helpers, indent=2) + '\n').encode()
    deployment = dict(version=VERSION, host=HOST, directory=ROOT + '/' + VERSION,
                      files={n: hashlib.sha256(b).hexdigest() for n, b in payload.items()},
                      asset_binding_sha256=ASSET_SHA, candidate_manifest_sha256=CANDIDATE_SHA,
                      supported_stages=list(STAGES), no_training_or_evaluation_admission=True)
    payload['deployment.json'] = (json.dumps(deployment, indent=2) + '\n').encode()
    with Path(output_archive).open('xb') as stream:
        with tarfile.open(fileobj=stream, mode='w') as archive:
            for name, value in sorted(payload.items()):
                entry = tarfile.TarInfo(name)
                entry.size, entry.mode, entry.mtime = len(value), 0o600, 0
                archive.addfile(entry, io.BytesIO(value))
    return dict(archive=str(output_archive), archive_sha256=sha_file(output_archive),
                deployment_sha256=hashlib.sha256(payload['deployment.json']).hexdigest(), manifest=deployment)


def validate_manifest(manifest, candidate, directory):
    require(manifest.get('version') == VERSION and manifest.get('host') == HOST
            and manifest.get('directory') == str(directory), 'deployment identity mismatch')
    require(set(manifest['files']) == payload_names(candidate['payload_files']), 'deployment allowlist')
    fixed = {**DOCUMENTS, 'candidate-manifest.json': CANDIDATE_SHA, 'operate_gradient_lily.py': GRADIENT_SHA,
             **{'core/' + n: h for n, h in candidate['payload_files'].items()}}
    require(all(manifest['files'].get(n) == h for n, h in fixed.items()), 'deployment provenance mismatch')
    require(manifest.get('asset_binding_sha256') == ASSET_SHA
            and manifest.get('candidate_manifest_sha256') == CANDIDATE_SHA, 'asset/core provenance mismatch')


def install(archive, archive_sha, destination):
    require(str(destination) == ROOT + '/' + VERSION, 'fixed fresh deployment required')
    require(sha_file(archive) == archive_sha, 'archive hash mismatch')
    with tarfile.open(archive) as source:
        members = source.getmembers()
        require(len(members) < 32 and len({m.name for m in members}) == len(members), 'archive duplicates/size')
        require(all(m.isfile() and m.size <= 8 * 1024**2 for m in members), 'ordinary bounded files required')
        payload = {m.name: source.extractfile(m).read() for m in members}
    require(hashlib.sha256(payload['candidate-manifest.json']).hexdigest() == CANDIDATE_SHA, 'candidate binding mismatch')
    candidate = json.loads(payload['candidate-manifest.json'])
    manifest = json.loads(payload['deployment.json'])
    validate_manifest(manifest, candidate, destination)
    require(set(payload) == set(manifest['files']) | {'deployment.json'}, 'archive allowlist mismatch')
    require(all(hashlib.sha256(payload[n]).hexdigest() == h for n, h in manifest['files'].items()), 'payload hash mismatch')
    destination = Path(destination)
    destination.mkdir(exist_ok=False)
    (destination / 'core').mkdir()
    for name, value in payload.items():
        with (destination / name).open('xb') as stream:
            stream.write(value)
    return manifest


def verify_deployment(bundle, deployment_sha):
    bundle = Path(bundle)
    require(str(bundle) == ROOT + '/' + VERSION, 'unexpected deployment path')
    manifest = read_bound(bundle / 'deployment.json', deployment_sha)
    candidate = read_bound(bundle / 'candidate-manifest.json', CANDIDATE_SHA)
    validate_manifest(manifest, candidate, bundle)
    require(all(sha_file(bundle / n) == h for n, h in manifest['files'].items()), 'deployed code changed')
    return manifest


def verify_assets():
    """Read and hash assets before loading any model weights; no downloads."""
    binding = read_bound(ASSET_BINDING, ASSET_SHA)
    require(binding['root'] == ROOT and binding['source_path'] == SOURCE and binding['target_path'] == TARGET
            and binding['checkpoint'] == INITIAL, 'asset identity mismatch')
    require(sha_file(INITIAL) == INITIAL_SHA, 'initial checkpoint changed')
    require(sha_file(sys.executable) == binding['python_sha256'], 'runtime executable changed')
    for path, digest in binding['runtime_files'].items():
        require(sha_file(path) == digest, 'runtime asset changed: ' + path)
    for side, root in [('source', SOURCE), ('target', TARGET)]:
        expected = binding[side + '_files']
        actual = {str(p.relative_to(root)) for p in Path(root).rglob('*') if p.is_file()}
        require(set(expected) == actual and 'config.json' in actual and any(n.endswith('.safetensors') for n in actual), 'snapshot inventory mismatch')
        for name, digest in expected.items():
            require(sha_file(Path(root) / name) == digest, 'snapshot asset changed: ' + name)
    target = read_bound(Path(ROOT) / 'target-path.json', binding['target_path_json_sha256'])
    require(target['path'] == TARGET and target['revision'] == TARGET.rsplit('/', 1)[1], 'target pointer changed')
    return binding


def experiment_args(output, preflight=True):
    args = ['train', '--root', ROOT, '--output', str(output), '--checkpoint', INITIAL, '--mode', 'joint',
            '--rank', '64', '--seed', '20261016', '--chunk-size', '512', '--calibration-cases', '188',
            '--steps', '128', '--learning-rate', '3e-6', '--evaluate-every', '32', '--dev-cases', '12',
            '--training-budgets', '16384', '32768', '--training-index-policy', 'per-budget',
            '--cache-supervision-policy', 'fact-mixed', '--cache-loss-policy', 'norm-balanced']
    require(preflight, 'this staged operator cannot admit training')
    return args + ['--norm-balance-preflight']


def positive_preflight(row):
    require(all(row.get(k) is v for k, v in {'passed': True, 'checkpoint_saved': False, 'promotable': False}.items()), 'throwaway flags failed')
    require(row.get('train_cases') == 1 and row.get('dev_cases') == 0 and row.get('executed_optimizer_updates') == 1
            and row.get('training_schedule_step_index') == 1 and row.get('initialization_sha256') == INITIAL_SHA, 'preflight schedule/initialization mismatch')
    sample = row['row']
    require(sample.get('step') == 2 and sample.get('training_schedule_step_index') == 1
            and sample.get('budget') == 32768 and sample.get('execution') == 'throwaway-preflight', 'incorrect original schedule position')
    namespace = 'kvx-v1:20261016:train:b32768:i188:prose'
    suffix = hashlib.sha256((namespace + '\0id').encode()).hexdigest()[:10].upper()
    require(sample.get('case_id') == 'train-b32768-prose-00188-' + suffix, 'wrong TRAIN identity')
    probe = sample['norm_balance']
    require(probe.get('probe_state_unchanged') is True and probe.get('probe_gradients_released') is True
            and probe.get('probe_state_before') == probe.get('probe_state_after')
            and set(probe.get('probe_state_before', {})) == {'mapper', 'configuration', 'gradients', 'optimizer'}, 'probe state mutated/missing')
    for key in ('behavior_norm', 'cache_norm', 'unclamped_lambda', 'applied_lambda', 'nominal_achieved_ratio'):
        require(type(probe.get(key)) in (float, int) and math.isfinite(probe[key]) and probe[key] > 0, 'invalid probe norm/coefficient')
    ratio = .1 * probe['behavior_norm'] / probe['cache_norm']
    require(math.isclose(probe['unclamped_lambda'], ratio, rel_tol=1e-12)
            and probe['applied_lambda'] == min(5000., max(.05, ratio))
            and math.isclose(probe['nominal_achieved_ratio'], probe['applied_lambda'] * probe['cache_norm'] / probe['behavior_norm'], rel_tol=1e-12), 'balancing coefficient mismatch')
    require(sample.get('frozen_lms') == {n: dict(trainable_parameters=0, populated_gradients=0) for n in ('source', 'target')}, 'language model not frozen')
    require(type(sample.get('gradient_norm')) in (int, float) and math.isfinite(sample['gradient_norm']), 'invalid final gradient')
    require({m.get('device') for m in row['memory']} == {0, 1}
            and all(m['peak_allocated_bytes'] > 0 and m['peak_reserved_bytes'] >= m['peak_allocated_bytes'] for m in row['memory']), 'peak GPU memory missing')
    require(0 < row['elapsed_seconds'] <= STAGES['gpu_train_case_preflight'][0], 'preflight duration invalid')
    return row


def cpu_preflight(production, output):
    from transformers import AutoConfig
    import torch
    require(not torch.cuda.is_initialized(), 'CPU preflight initialized CUDA')
    exp = production.Experiment.__new__(production.Experiment)
    exp.args = production.parse_args(experiment_args(output))
    exp.source_tokenizer = production.AutoTokenizer.from_pretrained(SOURCE, local_files_only=True)
    exp.target_tokenizer = production.MistralCommonBackend.from_pretrained(TARGET, local_files_only=True)
    exp.source_protocol = production.ChatProtocol.build(exp.source_tokenizer)
    exp.target_protocol = production.ChatProtocol.build(exp.target_tokenizer)
    exp.source = SimpleNamespace(config=AutoConfig.from_pretrained(SOURCE, local_files_only=True))
    require(exp.source.config.max_position_embeddings == 40960, 'source context limit changed')
    checkpoint = torch.load(INITIAL, map_location='cpu', weights_only=True)
    require(checkpoint['mode'] == 'joint' and checkpoint['metadata']['step'] == 64
            and checkpoint['source_revision'] == SOURCE.rsplit('/', 1)[1]
            and checkpoint['target_revision'] == TARGET.rsplit('/', 1)[1], 'initial checkpoint payload mismatch')
    rows = []
    for budget in (16384, 32768):
        case = exp.case('train', 188, budget)
        tokens = exp.tokens(case)
        _, sampling = production.cache_supervision_positions('fact-mixed', len(exp.target_protocol.front),
            tokens['target_prefix'], case=case, tokenizer=exp.target_tokenizer, device='cpu')
        require(sampling['sample_count'] == 128 and sampling['fact_sample_count'] == 64
                and sampling['uniform_sample_count'] == 64, 'fact sampling changed')
        rows.append(dict(case_id=case['id'], budget=budget, case_hash=production.digest(case), sampling=sampling))
    require(not torch.cuda.is_initialized(), 'CPU preflight initialized CUDA')
    return dict(passed=True, models_loaded=False, cuda_used=False, rows=rows, initialization_sha256=INITIAL_SHA)


def validate_cpu(bundle, deployment_sha, directory):
    directory = Path(directory)
    require(directory.parent == Path(ROOT) / 'runs' and directory.name.startswith('norm-balanced-v008-lily-cpu_preflight-'), 'CPU attempt path invalid')
    status = json.loads((directory / 'supervisor-status.json').read_text())
    receipt = json.loads((directory / 'worker-receipt.json').read_text())
    require(status.get('stage') == 'completed' and status.get('returncode') == 0, 'CPU stage incomplete')
    expected = dict(stage='cpu_preflight', status='complete', deployment_sha256=deployment_sha,
                    asset_binding_sha256=ASSET_SHA, candidate_manifest_sha256=CANDIDATE_SHA)
    require(all(receipt.get(k) == v for k, v in expected.items()), 'CPU receipt provenance mismatch')
    result = read_bound(directory / 'result/cpu-preflight.json', receipt['result_sha256'])
    require(result.get('passed') is True and result.get('models_loaded') is False and result.get('cuda_used') is False
            and result.get('initialization_sha256') == INITIAL_SHA and len(result['rows']) == 2
            and [r['budget'] for r in result['rows']] == [16384, 32768], 'CPU invariants failed')
    return dict(directory=str(directory), receipt_sha256=sha_file(directory / 'worker-receipt.json'))


def admit(bundle, deployment_sha, stage, attempt, cpu_directory=None):
    bundle = Path(bundle)
    verify_deployment(bundle, deployment_sha)
    require(stage in STAGES, 'unsupported stage; no training/evaluation admission')
    require(Path(attempt).name == attempt and attempt.startswith('norm-balanced-v008-lily-' + stage + '-'), 'invalid attempt name')
    g = gradient(bundle)
    base, _ = g.helper_namespace(bundle)
    directory = Path(ROOT) / 'runs' / attempt
    directory.mkdir(exist_ok=False)
    receipt = dict(stage='checking', operation=stage, attempt=attempt, deployment_sha256=deployment_sha,
                   asset_binding_sha256=ASSET_SHA, candidate_manifest_sha256=CANDIDATE_SHA, time=time.time())
    write_json(directory / 'launch-receipt.json', receipt, True)
    fds = []
    try:
        write_json(Path(ROOT) / (VERSION + '-' + stage + '-intent.json'), receipt, True)
        if stage == 'gpu_train_case_preflight':
            require(cpu_directory is not None, 'GPU requires completed CPU preflight')
            receipt['cpu_proof'] = validate_cpu(bundle, deployment_sha, cpu_directory)
            locks = [Path(ROOT) / 'campaign-supervisor.lock', Path(ROOT) / 'source64-resource.lock',
                     Path('/tmp/onetriangle-gpu-0.lock'), Path('/tmp/onetriangle-gpu-1.lock')]
            fds = base['acquire_locks'](locks)
            receipt['gpu_admission'] = base['verify_empty_gpus']()
            require(g.mem_available() >= g.MIN_AVAILABLE, 'less than 48GiB host memory available')
            receipt['locks'] = list(map(str, locks))
        read_bound(ASSET_BINDING, ASSET_SHA)
        command = [ROOT + '/runtime/bin/python', '-u', str(bundle / OPERATOR), '_worker',
                   '--deployment-sha256', deployment_sha, '--stage', stage, '--directory', str(directory)]
        supervisor = ['/usr/bin/python3', str(bundle / OPERATOR), '_supervise', '--directory', str(directory),
                      '--descriptors', json.dumps(fds), '--command', json.dumps(command), '--stage', stage]
        receipt.update(stage='admitted', worker_command=command, supervisor_command=supervisor, limits=STAGES[stage])
        write_json(directory / 'launch-receipt.json', receipt)
        with (directory / 'supervisor.log').open('x') as log:
            process = subprocess.Popen(supervisor, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, close_fds=True, pass_fds=tuple(fds))
        receipt.update(stage='supervisor-started', supervisor_pid=process.pid)
        write_json(directory / 'launch-receipt.json', receipt)
        return receipt
    except BaseException:
        receipt.update(stage='admission-failed', error=traceback.format_exc())
        write_json(directory / 'launch-receipt.json', receipt)
        raise
    finally:
        for fd in fds:
            os.close(fd)  # Never LOCK_UN: supervisor/worker inherit the open description.


def worker(bundle, deployment_sha, stage, directory):
    directory = Path(directory)
    receipt = dict(stage=stage, status='running', deployment_sha256=deployment_sha,
                   asset_binding_sha256=ASSET_SHA, candidate_manifest_sha256=CANDIDATE_SHA)
    write_json(directory / 'worker-receipt.json', receipt, True)
    try:
        require(stage in STAGES, 'unsupported worker stage')
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == ('' if stage == 'cpu_preflight' else '0,1'), 'device visibility mismatch')
        verify_deployment(bundle, deployment_sha)
        verify_assets()
        core = Path(bundle) / 'core'
        require('experiment' not in sys.modules, 'fresh worker required')
        sys.path.insert(0, str(core))
        import experiment
        require(Path(experiment.__file__).resolve() == core / 'experiment.py', 'wrong experiment import')
        experiment.SOURCE_PATH = SOURCE
        output = directory / 'result'
        if stage == 'cpu_preflight':
            output.mkdir(exist_ok=False)
            result = cpu_preflight(experiment, output)
            result_path = output / 'cpu-preflight.json'
            write_json(result_path, result, True)
        else:
            experiment.main(experiment_args(output))
            result_path = output / 'preflight.json'
            positive_preflight(json.loads(result_path.read_text()))
            require(not list(output.glob('*.pt')) and not list(output.glob('dev*')), 'throwaway produced checkpoint/DEV artifacts')
        receipt.update(status='complete', result_sha256=sha_file(result_path), scientific_success=False)
    except BaseException:
        receipt.update(status='failed', error=traceback.format_exc(), scientific_success=False)
        raise
    finally:
        write_json(directory / 'worker-receipt.json', receipt)
    return receipt


def supervise(directory, descriptors, command, stage):
    require(stage in STAGES, 'unsupported supervisor stage')
    seconds, rss = STAGES[stage]
    return gradient(Path(__file__).resolve().parent).supervise(directory, descriptors, command,
        'gpu' if stage == 'gpu_train_case_preflight' else 'cpu-preflight', seconds=seconds, rss_limit=rss)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    package_parser = sub.add_parser('package')
    package_parser.add_argument('--campaign', default=str(Path(__file__).resolve().parent))
    package_parser.add_argument('--output', required=True)
    install_parser = sub.add_parser('install')
    install_parser.add_argument('--archive', required=True)
    install_parser.add_argument('--archive-sha256', required=True)
    launch = sub.add_parser('admit')
    for name in ('deployment-sha256', 'stage', 'attempt'):
        launch.add_argument('--' + name, required=True)
    launch.add_argument('--cpu-directory')
    work = sub.add_parser('_worker')
    for name in ('deployment-sha256', 'stage', 'directory'):
        work.add_argument('--' + name, required=True)
    supervisor = sub.add_parser('_supervise')
    for name in ('directory', 'descriptors', 'command', 'stage'):
        supervisor.add_argument('--' + name, required=True)
    args = p.parse_args(argv)
    bundle = Path(__file__).resolve().parent
    if args.action == 'package':
        result = package(args.campaign, args.output)
    elif args.action == 'install':
        result = install(args.archive, args.archive_sha256, ROOT + '/' + VERSION)
    elif args.action == 'admit':
        result = admit(bundle, args.deployment_sha256, args.stage, args.attempt, args.cpu_directory)
    elif args.action == '_worker':
        result = worker(bundle, args.deployment_sha256, args.stage, args.directory)
    else:
        result = supervise(args.directory, json.loads(args.descriptors), json.loads(args.command), args.stage)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
