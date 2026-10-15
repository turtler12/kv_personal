import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('nq_prompt_operator_tests', HERE / 'operate_prompt_lily.py')
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)


@pytest.fixture
def packaged(tmp_path, monkeypatch):
    root = tmp_path / 'campaign'
    root.mkdir()
    (root / 'runs').mkdir()
    monkeypatch.setattr(op, 'ROOT', str(root))
    archive = tmp_path / 'prompt.tar'
    receipt = op.package(HERE.parent, archive)
    bundle = root / op.VERSION
    op.install(archive, receipt['archive_sha256'], receipt['deployment_sha256'], bundle)
    return root, bundle, receipt


def derivation():
    ids = ['case-' + str(i) for i in range(48)]
    return dict(version='nq-native-prompt-v002', status='complete', split='dev', failures=[],
        plan_sha256=op.FILES['NQ-PROMPT-V002-DEVELOPMENT-PLAN.md'],
        prompt_sha256=op.FILES['nq-native-prompt-v002/prompt.txt'], original_case_ids=ids,
        cases=[dict(id=value) for value in ids], original_bundle_unchanged=True,
        cases_dropped=False, final_evaluated=False, original_partition_and_final_reservations_unchanged=True,
        scientific_gates_changed=False, model_outcomes_used=False)


def cpu_receipt(root, deployment_sha):
    directory = root / 'runs/nq-prompt-v002-lily-cpu-preflight-test'
    output = directory / 'result'
    (output / 'derivation').mkdir(parents=True)
    op.write_json(directory / 'supervisor-status.json', dict(stage='completed', returncode=0))
    op.write_json(output / 'derivation/derivation.json', derivation())
    op.write_json(output / 'original-preflight.json', dict(passed=True, models_loaded=False,
        source_weights_loaded=False, cuda_initialized=False))
    receipt = dict(status='completed', stage='cpu-preflight', deployment_sha256=deployment_sha,
        binding_sha256=op.BINDING_SHA, prior_deployment_sha256=op.PRIOR_DEPLOYMENT_SHA,
        models_loaded=False, source_weights_loaded=False, cuda_initialized=False,
        derivation_sha256=op.sha(output / 'derivation/derivation.json'),
        original_preflight_sha256=op.sha(output / 'original-preflight.json'))
    op.write_json(output / 'worker-receipt.json', receipt)
    return directory


def test_exact_package_layout_and_dependency_bindings(packaged):
    _, bundle, receipt = packaged
    manifest = op.verify_deployment(bundle, receipt['deployment_sha256'])
    assert set(manifest['files']) == set(op.FILES) | {'operate_prompt_lily.py'}
    assert manifest['prior_deployment_sha256'] == op.PRIOR_DEPLOYMENT_SHA
    assert manifest['binding_sha256'] == op.BINDING_SHA
    assert (bundle / 'nq-native-candidate-v001/harness.py').read_bytes() == (HERE.parent / 'nq-native-candidate-v001/harness.py').read_bytes()


def test_archive_and_deployment_mismatch(packaged, tmp_path):
    _, bundle, receipt = packaged
    with pytest.raises(ValueError, match='archive hash'):
        op.install(receipt['archive'], '0' * 64, receipt['deployment_sha256'], bundle)
    with pytest.raises(ValueError, match='deployment hash'):
        op.install(receipt['archive'], receipt['archive_sha256'], '0' * 64, bundle)
    with pytest.raises(FileExistsError):
        op.install(receipt['archive'], receipt['archive_sha256'], receipt['deployment_sha256'], bundle)


def test_prompt_mutation_and_cross_deployment_rejected(packaged):
    _, bundle, receipt = packaged
    with pytest.raises(ValueError, match='bound file changed'):
        op.verify_deployment(bundle, 'f' * 64)
    (bundle / 'nq-native-prompt-v002/prompt.txt').write_text('different')
    with pytest.raises(ValueError, match='payload changed'):
        op.verify_deployment(bundle, receipt['deployment_sha256'])


def test_new_payload_imports_exact_nested_core(packaged):
    _, bundle, _ = packaged
    # Fresh interpreter prevents pytest's separate harness imports shadowing the payload.
    script = '''import importlib.util,sys
from pathlib import Path
p=Path(sys.argv[1])/'nq-native-prompt-v002/prompt_variant.py'
s=importlib.util.spec_from_file_location('variant',p);v=importlib.util.module_from_spec(s);s.loader.exec_module(v)
assert v.CORE == Path(sys.argv[1])/'nq-native-candidate-v001'
assert v.frozen_prompt()
assert Path(v.h.__file__).resolve().parent == v.CORE
'''
    done = subprocess.run([sys.executable, '-c', script, str(bundle)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize('key,value', [('status', 'failed'), ('split', 'final'), ('failures', ['one']),
    ('cases_dropped', True), ('model_outcomes_used', True), ('scientific_gates_changed', True),
    ('prompt_sha256', 'wrong'), ('original_bundle_unchanged', False)])
def test_incomplete_or_mutated_derivation_refused(key, value):
    row = derivation()
    row[key] = value
    with pytest.raises(ValueError):
        op.validate_derivation(row)


def test_subset_and_reordered_cases_refused():
    row = derivation()
    row['cases'].pop()
    with pytest.raises(ValueError, match='panel identity'):
        op.validate_derivation(row)
    row = derivation()
    row['cases'].reverse()
    with pytest.raises(ValueError, match='panel identity'):
        op.validate_derivation(row)


def test_cpu_completed_bound_receipt_and_mutations(packaged):
    root, _, receipt = packaged
    directory = cpu_receipt(root, receipt['deployment_sha256'])
    op.validate_cpu(directory, receipt['deployment_sha256'])
    with pytest.raises(ValueError, match='binding mismatch'):
        op.validate_cpu(directory, 'wrong')
    (directory / 'result/derivation/derivation.json').write_text('{}')
    with pytest.raises(ValueError, match='bound file changed'):
        op.validate_cpu(directory, receipt['deployment_sha256'])


def test_failed_supervisor_is_not_cpu_success(packaged):
    root, _, receipt = packaged
    directory = cpu_receipt(root, receipt['deployment_sha256'])
    op.write_json(directory / 'supervisor-status.json', dict(stage='failed', returncode=-9))
    with pytest.raises(ValueError, match='incomplete'):
        op.validate_cpu(directory, receipt['deployment_sha256'])


def fake_native(monkeypatch, helper):
    g = SimpleNamespace(mem_available=lambda: 64 * 1024**3, MIN_AVAILABLE=48 * 1024**3)
    n = SimpleNamespace(helpers=lambda _: (g, helper, {}))
    monkeypatch.setattr(op, 'native', lambda: n)
    monkeypatch.setattr(op, 'check_binding', lambda _: {})
    return n, g


def test_cpu_launch_no_locks_and_persistent_duplicate_intent(packaged, monkeypatch):
    root, bundle, receipt = packaged
    fake_native(monkeypatch, {})
    calls = []
    monkeypatch.setattr(op.subprocess, 'Popen', lambda *a, **k: calls.append((a, k)) or SimpleNamespace(pid=7))
    one = op.admit(bundle, receipt['deployment_sha256'], 'cpu-preflight', 'nq-prompt-v002-lily-cpu-preflight-one')
    assert one['stage'] == 'supervisor-started' and calls[0][1]['pass_fds'] == ()
    with pytest.raises(FileExistsError):
        op.admit(bundle, receipt['deployment_sha256'], 'cpu-preflight', 'nq-prompt-v002-lily-cpu-preflight-two')
    assert len(calls) == 1
    assert (root / (op.VERSION + '-cpu-preflight-intent.json')).is_file()


def test_gpu_busy_preserves_attempt_without_spawning(packaged, monkeypatch):
    root, bundle, receipt = packaged
    cpu = cpu_receipt(root, receipt['deployment_sha256'])
    locks = []
    def busy():
        raise RuntimeError('busy GPUs')
    fake_native(monkeypatch, {'acquire_locks': lambda paths: locks.extend(paths) or [], 'verify_empty_gpus': busy})
    monkeypatch.setattr(op.subprocess, 'Popen', lambda *a, **k: pytest.fail('must not spawn'))
    attempt = 'nq-prompt-v002-lily-gpu-busy'
    with pytest.raises(RuntimeError, match='busy GPUs'):
        op.admit(bundle, receipt['deployment_sha256'], 'gpu', attempt, cpu)
    assert len(locks) == 4
    assert locks[-2:] == [Path('/tmp/onetriangle-gpu-0.lock'), Path('/tmp/onetriangle-gpu-1.lock')]
    assert json.loads((root / 'runs' / attempt / 'launch-receipt.json').read_text())['stage'] == 'admission-failed'


def test_gpu_inherits_all_four_locks_and_closes_parent_copies(packaged, monkeypatch):
    root, bundle, receipt = packaged
    cpu = cpu_receipt(root, receipt['deployment_sha256'])
    fake_native(monkeypatch, {'acquire_locks': lambda _: [20, 21, 22, 23], 'verify_empty_gpus': lambda: {'idle': True}})
    closed, calls = [], []
    monkeypatch.setattr(op.os, 'close', closed.append)
    monkeypatch.setattr(op.subprocess, 'Popen', lambda *a, **k: calls.append((a, k)) or SimpleNamespace(pid=9))
    result = op.admit(bundle, receipt['deployment_sha256'], 'gpu', 'nq-prompt-v002-lily-gpu-one', cpu)
    assert calls[0][1]['pass_fds'] == (20, 21, 22, 23)
    assert closed == [20, 21, 22, 23] and result['stage'] == 'supervisor-started'


def test_worker_visibility_failure_is_preserved(packaged, monkeypatch):
    root, bundle, receipt = packaged
    directory = root / 'runs/failure'
    directory.mkdir()
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '1')
    with pytest.raises(ValueError, match='visibility'):
        op.run_worker(bundle, receipt['deployment_sha256'], 'cpu-preflight', directory)
    assert json.loads((directory / 'result/worker-receipt.json').read_text())['status'] == 'failed'


def test_exact_supervisor_limits(monkeypatch):
    calls = []
    _, g = fake_native(monkeypatch, {})
    g.supervise = lambda *a, **k: calls.append((a, k))
    for stage in ('cpu-preflight', 'gpu'):
        op.supervise('/bundle', '/attempt', [1, 2, 3, 4], ['worker'], stage)
        assert calls[-1][0] == ('/attempt', [1, 2, 3, 4], ['worker'], stage)
        assert calls[-1][1] == dict(seconds=op.LIMITS[stage][0], rss_limit=op.LIMITS[stage][1])


def test_prior_native_operator_hash_matches_review():
    assert hashlib.sha256((HERE.parent / 'nq-native-candidate-v001/operate_native_lily.py').read_bytes()).hexdigest() == op.NATIVE_SHA


def test_real_packaged_cli_bootstrap_avoids_stdlib_shadowing(packaged):
    _, bundle, _ = packaged
    assert not (bundle / 'operator.py').exists()
    # -S gives a clean startup without site importing/caching stdlib operator first.
    done = subprocess.run([sys.executable, '-S', str(bundle / 'operate_prompt_lily.py'), '--help'],
                          cwd=bundle, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert 'cpu-preflight' in done.stdout or 'Explicit bounded prompt-v002' in done.stdout
    assert 'admit' in done.stdout and '_worker' in done.stdout


def test_preserved_operator_py_filename_reproduces_bootstrap_failure(tmp_path):
    original = HERE / 'pre-bootstrap-repair-v001/operate_prompt_lily.py'
    (tmp_path / 'operator.py').write_bytes(original.read_bytes())
    done = subprocess.run([sys.executable, '-S', str(tmp_path / 'operator.py'), '--help'],
                          cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode != 0
    assert 'operator.py' in done.stderr
    assert 'partially initialized module' in done.stderr and 'collections' in done.stderr


def test_new_deployment_rejects_old_identity(packaged):
    _, bundle, receipt = packaged
    manifest = json.loads((bundle / 'deployment.json').read_text())
    manifest['version'] = 'nq-native-prompt-v002-deployment-v001'
    with pytest.raises(ValueError, match='deployment identity'):
        op.identity(manifest, bundle)
    assert op.VERSION == 'nq-native-prompt-v002-deployment-v002'
    assert 'operator.py' not in receipt['manifest']['files']
