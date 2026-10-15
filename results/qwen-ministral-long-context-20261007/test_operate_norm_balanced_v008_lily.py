import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('norm_operator_test', HERE / 'operate_norm_balanced_v008_lily.py')
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)


@pytest.fixture
def packaged(tmp_path, monkeypatch):
    root = tmp_path / 'campaign'
    root.mkdir()
    (root / 'runs').mkdir()
    monkeypatch.setattr(op, 'ROOT', str(root))
    archive = tmp_path / 'operator.tar'
    receipt = op.package(HERE, archive)
    bundle = root / op.VERSION
    op.install(archive, receipt['archive_sha256'], bundle)
    return root, bundle, receipt


def positive():
    namespace = 'kvx-v1:20261016:train:b32768:i188:prose'
    suffix = hashlib.sha256((namespace + '\0id').encode()).hexdigest()[:10].upper()
    states = {k: 'a' * 64 for k in ('mapper', 'configuration', 'gradients', 'optimizer')}
    probe = dict(behavior_norm=10., cache_norm=2., unclamped_lambda=.5, applied_lambda=.5,
                 nominal_achieved_ratio=.1, probe_state_unchanged=True, probe_gradients_released=True,
                 probe_state_before=states, probe_state_after=states.copy())
    return dict(passed=True, train_cases=1, dev_cases=0, checkpoint_saved=False, promotable=False,
                executed_optimizer_updates=1, training_schedule_step_index=1, initialization_sha256=op.INITIAL_SHA,
                elapsed_seconds=100., memory=[dict(device=i, peak_allocated_bytes=10, peak_reserved_bytes=12) for i in (0, 1)],
                row=dict(step=2, training_schedule_step_index=1, budget=32768, execution='throwaway-preflight',
                         case_id='train-b32768-prose-00188-' + suffix, norm_balance=probe, gradient_norm=1.,
                         frozen_lms={n: dict(trainable_parameters=0, populated_gradients=0) for n in ('source', 'target')}))


def cpu_receipts(root, deployment_sha):
    directory = root / 'runs/norm-balanced-v008-lily-cpu_preflight-test'
    (directory / 'result').mkdir(parents=True)
    result = dict(passed=True, models_loaded=False, cuda_used=False, initialization_sha256=op.INITIAL_SHA,
                  rows=[dict(budget=b) for b in (16384, 32768)])
    op.write_json(directory / 'result/cpu-preflight.json', result)
    op.write_json(directory / 'supervisor-status.json', dict(stage='completed', returncode=0))
    op.write_json(directory / 'worker-receipt.json', dict(stage='cpu_preflight', status='complete',
                  deployment_sha256=deployment_sha, asset_binding_sha256=op.ASSET_SHA,
                  candidate_manifest_sha256=op.CANDIDATE_SHA,
                  result_sha256=op.sha_file(directory / 'result/cpu-preflight.json')))
    return directory


def test_package_exact_core_and_reviewed_helpers(packaged):
    _, bundle, receipt = packaged
    manifest = op.verify_deployment(bundle, receipt['deployment_sha256'])
    assert len([n for n in manifest['files'] if n.startswith('core/')]) == 8
    assert op.gradient(bundle).BASE_SHA == 'ea0f09394794c74d5c6c3638237fa0919815409898aeb7e208e578ca68cea4cc'
    helper, _ = op.gradient(bundle).helper_namespace(bundle)
    assert helper['SOURCE'] == op.SOURCE
    assert helper['TARGET'] == op.TARGET
    assert helper['UUIDS'] == ['GPU-960126d8-8a7b-27c2-c572-a0d4c94bec60', 'GPU-13f1427c-47cf-ce2b-5d56-bf7cb73bd62d']


def test_immutable_install_refuses_overwrite(packaged):
    _, bundle, receipt = packaged
    with pytest.raises(FileExistsError):
        op.install(receipt['archive'], receipt['archive_sha256'], bundle)


def test_changed_code_refuses(packaged):
    _, bundle, receipt = packaged
    (bundle / 'core/norm_balance.py').write_text('changed')
    with pytest.raises(ValueError, match='deployed code changed'):
        op.verify_deployment(bundle, receipt['deployment_sha256'])


def test_wrong_deployment_identity_refuses(packaged):
    _, bundle, _ = packaged
    with pytest.raises(ValueError, match='hash mismatch'):
        op.verify_deployment(bundle, 'f' * 64)


def test_initial_checkpoint_and_exact_32k_preflight_cli():
    args = op.experiment_args('/tmp/output')
    assert args[0] == 'train' and args[-1] == '--norm-balance-preflight'
    assert args[args.index('--steps') + 1] == '128'
    assert args[args.index('--calibration-cases') + 1] == '188'
    assert args[args.index('--cache-loss-policy') + 1] == 'norm-balanced'
    assert args[args.index('--checkpoint') + 1] == op.INITIAL
    with pytest.raises(ValueError, match='cannot admit training'):
        op.experiment_args('/tmp/output', preflight=False)


def test_positive_receipt_original_step2_is_one_update():
    assert op.positive_preflight(positive())['executed_optimizer_updates'] == 1


@pytest.mark.parametrize('key,value', [('train_cases', 2), ('dev_cases', 1), ('checkpoint_saved', True),
    ('promotable', True), ('executed_optimizer_updates', 2), ('training_schedule_step_index', 0),
    ('initialization_sha256', 'wrong'), ('elapsed_seconds', 1801)])
def test_bad_preflight_top_level(key, value):
    row = positive()
    row[key] = value
    with pytest.raises(ValueError):
        op.positive_preflight(row)


@pytest.mark.parametrize('field,value', [('step', 1), ('budget', 16384), ('case_id', 'dev-case'),
    ('execution', 'training'), ('gradient_norm', float('nan'))])
def test_bad_preflight_sample(field, value):
    row = positive()
    row['row'][field] = value
    with pytest.raises(ValueError):
        op.positive_preflight(row)


@pytest.mark.parametrize('field,value', [('probe_state_unchanged', False), ('probe_gradients_released', False),
    ('behavior_norm', 0), ('cache_norm', float('inf')), ('applied_lambda', .05), ('nominal_achieved_ratio', .2)])
def test_bad_probe_invariant(field, value):
    row = positive()
    row['row']['norm_balance'][field] = value
    with pytest.raises(ValueError):
        op.positive_preflight(row)


def test_probe_mutation_and_lm_gradients_refuse():
    row = positive()
    row['row']['norm_balance']['probe_state_after']['mapper'] = 'b' * 64
    with pytest.raises(ValueError, match='probe state'):
        op.positive_preflight(row)
    row = positive()
    row['row']['frozen_lms']['source']['populated_gradients'] = 1
    with pytest.raises(ValueError, match='not frozen'):
        op.positive_preflight(row)


def test_cpu_receipt_requires_same_deployment_and_completed_status(packaged):
    root, bundle, info = packaged
    cpu = cpu_receipts(root, info['deployment_sha256'])
    op.validate_cpu(bundle, info['deployment_sha256'], cpu)
    with pytest.raises(ValueError, match='provenance'):
        op.validate_cpu(bundle, 'different', cpu)
    op.write_json(cpu / 'supervisor-status.json', dict(stage='failed', returncode=1))
    with pytest.raises(ValueError, match='incomplete'):
        op.validate_cpu(bundle, info['deployment_sha256'], cpu)


def test_cpu_result_mutation_refuses(packaged):
    root, bundle, info = packaged
    cpu = cpu_receipts(root, info['deployment_sha256'])
    (cpu / 'result/cpu-preflight.json').write_text('{}')
    with pytest.raises(ValueError, match='hash mismatch'):
        op.validate_cpu(bundle, info['deployment_sha256'], cpu)


def test_cpu_admission_unique_intent_and_no_gpu_checks(packaged, monkeypatch):
    root, bundle, info = packaged
    monkeypatch.setattr(op, 'ASSET_BINDING', bundle / 'candidate-manifest.json')
    monkeypatch.setattr(op, 'ASSET_SHA', op.CANDIDATE_SHA)
    # Preserve manifest check against original binding; mock only after this check.
    monkeypatch.setattr(op, 'verify_deployment', lambda *a: info['manifest'])
    calls = []
    monkeypatch.setattr(op.subprocess, 'Popen', lambda *a, **k: calls.append((a, k)) or SimpleNamespace(pid=123))
    receipt = op.admit(bundle, info['deployment_sha256'], 'cpu_preflight', 'norm-balanced-v008-lily-cpu_preflight-one')
    assert receipt['stage'] == 'supervisor-started' and calls[0][1]['pass_fds'] == ()
    with pytest.raises(FileExistsError):
        op.admit(bundle, info['deployment_sha256'], 'cpu_preflight', 'norm-balanced-v008-lily-cpu_preflight-two')
    assert len(calls) == 1
    assert json.loads((root / ('runs/norm-balanced-v008-lily-cpu_preflight-two/launch-receipt.json')).read_text())['stage'] == 'admission-failed'


def test_gpu_busy_preserves_attempt_and_does_not_spawn(packaged, monkeypatch):
    root, bundle, info = packaged
    cpu = cpu_receipts(root, info['deployment_sha256'])
    locks_seen = []
    def busy():
        raise RuntimeError('busy GPU')
    fake = SimpleNamespace(helper_namespace=lambda _: ({'acquire_locks': lambda paths: locks_seen.extend(paths) or [],
                                                       'verify_empty_gpus': busy}, {}))
    monkeypatch.setattr(op, 'gradient', lambda _: fake)
    monkeypatch.setattr(op.subprocess, 'Popen', lambda *a, **k: pytest.fail('must not spawn'))
    attempt = 'norm-balanced-v008-lily-gpu_train_case_preflight-busy'
    with pytest.raises(RuntimeError, match='busy GPU'):
        op.admit(bundle, info['deployment_sha256'], 'gpu_train_case_preflight', attempt, cpu)
    assert len(locks_seen) == 4
    assert locks_seen[-2:] == [Path('/tmp/onetriangle-gpu-0.lock'), Path('/tmp/onetriangle-gpu-1.lock')]
    assert (root / (op.VERSION + '-gpu_train_case_preflight-intent.json')).exists()
    assert json.loads((root / 'runs' / attempt / 'launch-receipt.json').read_text())['stage'] == 'admission-failed'


def test_train_and_eval_are_not_available(packaged):
    _, bundle, info = packaged
    for stage in ('train', 'evaluate_control', 'evaluate_treatment'):
        with pytest.raises(ValueError, match='unsupported stage'):
            op.admit(bundle, info['deployment_sha256'], stage, 'unused')


def test_supervisor_exact_limits_and_visibility(monkeypatch):
    calls = []
    monkeypatch.setattr(op, 'gradient', lambda _: SimpleNamespace(supervise=lambda *a, **k: calls.append((a, k))))
    for stage, limits in op.STAGES.items():
        op.supervise('/tmp/attempt', [9, 10, 11, 12], ['worker'], stage)
        assert calls[-1][0][1] == [9, 10, 11, 12]
        assert calls[-1][1] == dict(seconds=limits[0], rss_limit=limits[1])
    assert calls[0][0][3] == 'cpu-preflight' and calls[1][0][3] == 'gpu'


def test_actual_core_balancer_receipt_compatible(monkeypatch):
    torch = pytest.importorskip('torch')
    path = HERE / 'norm-balanced-candidate-v008/norm_balance.py'
    nb = op.load_module(path, 'norm_actual_core_test')
    mapper = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(mapper.parameters(), lr=3e-6, weight_decay=0)
    x = mapper(torch.tensor([[1., 2.]]))
    behavior, cache = (x - 1).square().sum(), (x + 1).square().sum()
    coefficient, probe = nb.balanced_weight(behavior, cache, mapper=mapper, optimizer=optimizer,
        case=dict(split='train', task='prose'))
    (behavior + coefficient * cache).backward()
    final_norm = torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.)
    row = positive()
    row['row']['norm_balance'] = probe
    row['row']['gradient_norm'] = float(final_norm)
    assert op.positive_preflight(row)['passed']
