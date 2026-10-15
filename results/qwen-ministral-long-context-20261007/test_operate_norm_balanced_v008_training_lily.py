"""Local admission/receipt tests; no campaign models, remote host, or GPU used."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
CORE = HERE / 'norm-balanced-candidate-v008'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


op = load('training_operator_test', HERE / 'operate_norm_balanced_v008_training_lily.py')
p = load('training_preflight_test', HERE / 'operate_norm_balanced_v008_lily.py')


def frozen_parse(argv):
    tree = ast.parse((CORE / 'experiment.py').read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('_positive_int', 'parse_args')]
    namespace = dict(argparse=argparse)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(CORE / 'experiment.py'), 'exec'), namespace)
    return namespace['parse_args'](argv)


def rows_fixture():
    return [dict(step=i + 1, training_schedule_step_index=i, budget=(16384, 32768)[i % 2],
                 execution='training', gradient_norm=1.,
                 norm_balance=dict(behavior_norm=10., cache_norm=2., applied_lambda=.5,
                                   probe_state_unchanged=True, probe_gradients_released=True,
                                   probe_state_before={k: 'a' * 64 for k in ('mapper', 'configuration', 'gradients', 'optimizer')},
                                   probe_state_after={k: 'a' * 64 for k in ('mapper', 'configuration', 'gradients', 'optimizer')}),
                 frozen_lms={n: dict(trainable_parameters=0, populated_gradients=0) for n in ('source', 'target')})
            for i in range(128)]


@pytest.fixture
def endpoint(tmp_path):
    result = tmp_path / 'result'
    result.mkdir()
    (result / 'training.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows_fixture()))
    p.write_json(result / 'selection.json', dict(policy='fixed-endpoint', selected_step=128,
                 checkpoint='step-00128.pt', final_set_used=False, dev_outcomes_used_for_selection=False))
    (result / 'step-00128.pt').write_bytes(b'test checkpoint')
    p.write_json(result / 'step-00128.json', dict(name='step-00128.pt', metadata=dict(step=128),
                 sha256=p.sha_file(result / 'step-00128.pt')))
    return result


def test_fixed_train_argv_is_accepted_by_frozen_parser():
    argv = op.arguments(p, 'train', '/tmp/output', p.INITIAL)
    assert argv == p.experiment_args('/tmp/output')[:-1]
    args = frozen_parse(argv)
    assert (args.steps, args.calibration_cases, args.learning_rate) == (128, 188, 3e-6)
    assert (args.training_budgets, args.training_index_policy) == ([16384, 32768], 'per-budget')
    assert args.cache_loss_policy == 'norm-balanced' and not args.norm_balance_preflight
    assert args.checkpoint == p.INITIAL


@pytest.mark.parametrize('stage', ['evaluate_control', 'evaluate_treatment'])
def test_evaluation_worker_consumes_frozen_producer_rows_filename(tmp_path, monkeypatch, stage):
    # Exercise the post-evaluation receipt path with the actual producer's filename.
    source = (CORE / 'experiment.py').read_text()
    assert "f'{label}-rows.jsonl'" in source
    bundle = tmp_path / 'preflight'
    core = bundle / 'core'
    core.mkdir(parents=True)
    directory = tmp_path / 'attempt'
    directory.mkdir()
    monkeypatch.setattr(op, 'PREFLIGHT', bundle)
    monkeypatch.setattr(op, 'helpers', lambda *_: p)
    monkeypatch.setattr(op, 'prerequisite', lambda *_: dict(checkpoint='/tmp/fixed.pt'))
    monkeypatch.setattr(p, 'verify_assets', lambda: None)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1')
    experiment = ModuleType('experiment')
    experiment.__file__ = str(core / 'experiment.py')

    def produce(argv):
        args = frozen_parse(argv)
        result = Path(args.output)
        result.mkdir()
        p.write_json(result / 'status.json', dict(stage='complete'))
        (result / 'dev-rows.jsonl').write_text(''.join(json.dumps(dict(split='dev')) + '\n' for _ in range(48)))

    experiment.main = produce
    monkeypatch.setitem(sys.modules, 'experiment', experiment)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    args = SimpleNamespace(deployment_sha256='d', operator_sha256='o', directory=str(directory),
                           stage=stage, preflight_directory='preflight', training_directory='training')
    assert op.worker(args)['status'] == 'complete'


@pytest.mark.parametrize('stage', ['evaluate_control', 'evaluate_treatment'])
def test_fixed_paired_dev_argv_is_accepted_by_frozen_parser(stage):
    args = frozen_parse(op.arguments(p, stage, '/tmp/output', '/tmp/endpoint.pt'))
    assert (args.phase, args.split, args.cases, args.evaluation_start_index) == ('evaluate', 'dev', 24, 36)
    assert (args.budgets, args.mode, args.rank, args.seed, args.chunk_size) == ([16384, 32768], 'joint', 64, 20261016, 512)
    assert args.checkpoint == '/tmp/endpoint.pt'


def test_unsupported_stage_refuses():
    with pytest.raises(ValueError, match='unsupported'):
        op.arguments(p, 'final', '/tmp/output', 'checkpoint')


def test_positive_fixed_endpoint_receipt(endpoint):
    result = op.training_result(p, endpoint)
    assert result['updates'] == 128
    assert result['checkpoint'] == str(endpoint / 'step-00128.pt')
    assert result['sha256'] == p.sha_file(endpoint / 'step-00128.pt')


@pytest.mark.parametrize('mutation', ['missing', 'duplicate', 'order', 'budget', 'lambda', 'probe', 'gradients', 'lm', 'norms', 'state', 'missing_state'])
def test_reject_invalid_training_rows(endpoint, mutation):
    rows = rows_fixture()
    if mutation == 'missing':
        rows.pop()
    elif mutation == 'duplicate':
        rows[-1]['step'] = 127
    elif mutation == 'order':
        rows[0]['training_schedule_step_index'] = 1
    elif mutation == 'budget':
        rows[0]['budget'] = 32768
    elif mutation == 'lambda':
        rows[0]['norm_balance']['applied_lambda'] = .6
    elif mutation == 'probe':
        rows[0]['norm_balance']['probe_state_unchanged'] = False
    elif mutation == 'gradients':
        rows[0]['norm_balance']['probe_gradients_released'] = False
    elif mutation == 'norms':
        rows[0]['norm_balance'].update(behavior_norm=-10., cache_norm=-2.)
    elif mutation == 'state':
        rows[0]['norm_balance']['probe_state_after']['mapper'] = 'b' * 64
    elif mutation == 'missing_state':
        rows[0]['norm_balance'].pop('probe_state_before')
    else:
        rows[0]['frozen_lms']['source']['populated_gradients'] = 1
    (endpoint / 'training.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(ValueError):
        op.training_result(p, endpoint)


@pytest.mark.parametrize('field,value', [('selected_step', 96), ('checkpoint', 'best.pt'),
    ('policy', 'best-dev'), ('final_set_used', True), ('dev_outcomes_used_for_selection', True)])
def test_reject_changed_selection(endpoint, field, value):
    path = endpoint / 'selection.json'
    selection = json.loads(path.read_text())
    selection[field] = value
    p.write_json(path, selection)
    with pytest.raises(ValueError):
        op.training_result(p, endpoint)


def test_reject_changed_checkpoint_and_sidecar(endpoint):
    path = endpoint / 'step-00128.pt'
    path.write_bytes(b'changed checkpoint')
    with pytest.raises(ValueError, match='checkpoint'):
        op.training_result(p, endpoint)


@pytest.fixture
def preflight_proof(tmp_path, monkeypatch):
    root = tmp_path / 'campaign'
    gpu = root / 'runs/norm-balanced-v008-lily-gpu_train_case_preflight-test'
    cpu = root / 'runs/norm-balanced-v008-lily-cpu_preflight-test'
    for directory in (gpu, cpu):
        (directory / 'result').mkdir(parents=True)
    monkeypatch.setattr(op, 'ROOT', root)
    monkeypatch.setattr(op, 'PREFLIGHT', root / 'bundle')
    monkeypatch.setattr(p, 'ROOT', str(root))
    prior = load('training_prior_test_helpers', HERE / 'test_operate_norm_balanced_v008_lily.py')
    result = prior.positive()
    sampling = dict(policy='fact-mixed', positions=list(range(128)))
    result['row'].update(case_hash='a' * 64, cache_supervision=sampling)
    p.write_json(gpu / 'result/preflight.json', result)
    cpu_result = dict(passed=True, models_loaded=False, cuda_used=False, initialization_sha256=p.INITIAL_SHA,
                     rows=[dict(budget=b, case_id=result['row']['case_id'], case_hash='a' * 64,
                                sampling=sampling) for b in (16384, 32768)])
    p.write_json(cpu / 'result/cpu-preflight.json', cpu_result)
    for directory, stage, filename in [(gpu, 'gpu_train_case_preflight', 'preflight.json'),
                                       (cpu, 'cpu_preflight', 'cpu-preflight.json')]:
        p.write_json(directory / 'supervisor-status.json', dict(stage='completed', returncode=0))
        p.write_json(directory / 'worker-receipt.json', dict(stage=stage, status='complete',
                     deployment_sha256='deployment', asset_binding_sha256=p.ASSET_SHA,
                     candidate_manifest_sha256=p.CANDIDATE_SHA,
                     result_sha256=p.sha_file(directory / 'result' / filename)))
    p.write_json(gpu / 'launch-receipt.json', dict(cpu_proof=dict(directory=str(cpu),
                 receipt_sha256=p.sha_file(cpu / 'worker-receipt.json'))))
    return gpu, cpu


def test_root_preflight_crosscheck_accepts_bound_cpu_gpu_case(preflight_proof):
    gpu, _ = preflight_proof
    assert op.check_preflight(p, gpu, 'deployment')['receipt_sha256'] == p.sha_file(gpu / 'worker-receipt.json')


@pytest.mark.parametrize('field,value', [('case_id', 'different'), ('case_hash', 'b' * 64),
                                         ('cache_supervision', {'policy': 'uniform'})])
def test_root_preflight_rejects_case_or_sampling_mismatch(preflight_proof, field, value):
    gpu, _ = preflight_proof
    path = gpu / 'result/preflight.json'
    result = json.loads(path.read_text())
    result['row'][field] = value
    p.write_json(path, result)
    receipt_path = gpu / 'worker-receipt.json'
    receipt = json.loads(receipt_path.read_text())
    receipt['result_sha256'] = p.sha_file(path)
    p.write_json(receipt_path, receipt)
    with pytest.raises(ValueError):
        op.check_preflight(p, gpu, 'deployment')


def test_changed_cpu_receipt_refuses(preflight_proof):
    gpu, cpu = preflight_proof
    (cpu / 'worker-receipt.json').write_text('{}')
    with pytest.raises(ValueError, match='CPU proof changed'):
        op.check_preflight(p, gpu, 'deployment')


@pytest.fixture
def admission(tmp_path, monkeypatch):
    root = tmp_path / 'campaign'
    (root / 'runs').mkdir(parents=True)
    monkeypatch.setattr(op, 'ROOT', root)
    monkeypatch.setattr(op, 'helpers', lambda *a: p)
    monkeypatch.setattr(op, 'prerequisite', lambda *a: {'checkpoint': 'fixed'})
    args = SimpleNamespace(stage='train', attempt='norm-balanced-v008-lily-train-test',
                           deployment_sha256='deployment', operator_sha256='operator',
                           preflight_directory='preflight', training_directory=None)
    return root, args


@pytest.mark.parametrize('failure', ['lock', 'gpu', 'ram'])
def test_admission_failure_never_spawns_or_preempts(admission, monkeypatch, failure):
    root, args = admission
    seen, fds = [], []
    def acquire(paths):
        seen.extend(paths)
        if failure == 'lock':
            raise BlockingIOError('lock busy')
        fds.extend(os.open(root / f'lock-{i}', os.O_CREAT | os.O_RDWR, 0o600) for i in range(4))
        return fds
    def empty():
        if failure == 'gpu':
            raise RuntimeError('GPU busy')
        return {'empty': True}
    fake = SimpleNamespace(helper_namespace=lambda _: ({'acquire_locks': acquire, 'verify_empty_gpus': empty}, {}),
                           MIN_AVAILABLE=48 * 1024**3, mem_available=lambda: 0)
    monkeypatch.setattr(p, 'gradient', lambda _: fake)
    monkeypatch.setattr(op.subprocess, 'Popen', lambda *a, **k: pytest.fail('must not spawn'))
    monkeypatch.setattr(os, 'killpg', lambda *a: pytest.fail('must not preempt'))
    with pytest.raises((BlockingIOError, RuntimeError, ValueError)):
        op.admit(args)
    assert seen == [root / 'campaign-supervisor.lock', root / 'source64-resource.lock',
                    Path('/tmp/onetriangle-gpu-0.lock'), Path('/tmp/onetriangle-gpu-1.lock')]
    assert json.loads((root / 'runs' / args.attempt / 'launch-receipt.json').read_text())['stage'] == 'admission-failed'
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_successful_admission_inherits_four_locks_and_refuses_retry(admission, monkeypatch):
    root, args = admission
    fds = [os.open(root / f'lock-{i}', os.O_CREAT | os.O_RDWR, 0o600) for i in range(4)]
    fake = SimpleNamespace(helper_namespace=lambda _: ({'acquire_locks': lambda _: fds,
                           'verify_empty_gpus': lambda: {'empty': True}}, {}),
                           MIN_AVAILABLE=48 * 1024**3, mem_available=lambda: 49 * 1024**3)
    monkeypatch.setattr(p, 'gradient', lambda _: fake)
    calls = []
    monkeypatch.setattr(op.subprocess, 'Popen', lambda *a, **kw: calls.append((a, kw)) or SimpleNamespace(pid=123))
    receipt = op.admit(args)
    assert receipt['stage'] == 'supervisor-started'
    assert receipt['hard_wall_seconds'] == 7200 and receipt['max_group_rss_bytes'] == 64 * 1024**3
    assert calls[0][1]['pass_fds'] == tuple(fds) and calls[0][1]['start_new_session'] is True
    args.attempt = 'norm-balanced-v008-lily-train-retry'
    with pytest.raises(FileExistsError):
        op.admit(args)
    assert len(calls) == 1


@pytest.mark.parametrize('stage,seconds', [('train', 7200), ('evaluate_control', 3600), ('evaluate_treatment', 3600)])
def test_supervisor_dispatch_has_fixed_gpu_wall_and_rss_limits(monkeypatch, stage, seconds):
    calls = []
    monkeypatch.setattr(op, 'helpers', lambda *a: p)
    monkeypatch.setattr(p, 'gradient', lambda _: SimpleNamespace(
        supervise=lambda *a, **k: calls.append((a, k)) or {'stage': 'completed'}))
    monkeypatch.setattr(sys, 'argv', ['operator', '_supervise', '--stage', stage,
        '--deployment-sha256', 'deployment', '--operator-sha256', 'operator',
        '--preflight-directory', 'preflight', '--directory', '/tmp/run',
        '--descriptors', '[9, 10, 11, 12]', '--command', '["worker"]'])
    op.main()
    assert calls == [(('/tmp/run', [9, 10, 11, 12], ['worker'], 'gpu'),
                      dict(seconds=seconds, rss_limit=64 * 1024**3))]


def test_actual_toy_training_rows_and_checkpoint_match_operator(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    # Extract frozen methods without importing optional model/tokenizer packages.
    # All executed training, norm balancing, objective and serializer bodies are
    # the actual candidate source; only its existing toy hardware fixture is used.
    candidate = ModuleType('training_core_methods')
    candidate.__dict__.update(torch=torch, Path=Path, json=json, hashlib=hashlib,
        SimpleNamespace=SimpleNamespace, parse_args=frozen_parse,
        SOURCE_REVISION='toy-source', TARGET_REVISION='toy-target')
    nb = load('training_actual_norm_balance', CORE / 'norm_balance.py')
    candidate.__dict__.update(balanced_weight=nb.balanced_weight, frozen_audit=nb.frozen_audit,
                             cache_supervision_positions=lambda *a, **k: None, synchronize=lambda: None)
    tree = ast.parse((CORE / 'experiment.py').read_text())
    methods = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Experiment')
    methods = copy.deepcopy(methods)
    methods.body = [n for n in methods.body if isinstance(n, ast.FunctionDef) and n.name in
                    ('train', 'synthetic_training_case', 'training_case_for_step', 'save_checkpoint')]
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in
             ('atomic_json', 'append_json', 'digest')]
    objective = next(n for n in ast.parse((CORE / 'modeling.py').read_text()).body
                     if isinstance(n, ast.FunctionDef) and n.name == 'supervised_objective')
    candidate.__dict__['F'] = torch.nn.functional
    exec(compile(ast.Module(body=nodes + [objective, methods], type_ignores=[]),
                 str(CORE / 'experiment.py'), 'exec'), candidate.__dict__)
    toy = ModuleType('training_core_toy')
    toy.__dict__.update(torch=torch, SimpleNamespace=SimpleNamespace, json=json,
                        pytest=pytest, Path=Path)
    tree = ast.parse((CORE / 'test_norm_balance.py').read_text())
    nodes = [copy.deepcopy(n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in
             ('setup_model', 'fixed_args', 'test_actual_train_control_flow_fixed_endpoint_and_throwaway_preflight')]
    for node in nodes:
        node.decorator_list = []
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(CORE / 'test_norm_balance.py'), 'exec'), toy.__dict__)
    toy.test_actual_train_control_flow_fixed_endpoint_and_throwaway_preflight(candidate, monkeypatch, tmp_path, False)
    # The existing toy exercises the actual 128-step train method; use the actual
    # checkpoint serializer too, with a CPU mapper instead of model weights.
    monkeypatch.setattr(candidate, 'hashlib', hashlib)
    experiment = candidate.Experiment.__new__(candidate.Experiment)
    experiment.out = tmp_path
    experiment.mapper = torch.nn.Linear(2, 1)
    experiment.mapper.geometry = {'toy': True}
    experiment.args = SimpleNamespace(mode='joint')
    experiment.save_checkpoint('step-00128.pt', step=128)
    assert op.training_result(p, tmp_path)['updates'] == 128
