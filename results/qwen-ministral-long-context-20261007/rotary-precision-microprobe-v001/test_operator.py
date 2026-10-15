import copy
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('rotary_operator_tests', HERE / 'operate_probe_lily.py')
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)


@pytest.fixture
def packaged(tmp_path, monkeypatch):
    # Provisional fixture binding; final packaging still requires independent worker review.
    monkeypatch.setitem(op.FILES, 'worker.py', op.sha(HERE / 'worker.py'))
    root = tmp_path / 'campaign'
    (root / 'runs').mkdir(parents=True)
    monkeypatch.setattr(op, 'ROOT', str(root))
    receipt = op.package(HERE.parent, tmp_path / 'probe.tar')
    bundle = root / op.VERSION
    op.install(receipt['archive'], receipt['archive_sha256'], receipt['deployment_sha256'], bundle)
    return root, bundle, receipt


@pytest.fixture
def cpu_inputs(tmp_path, monkeypatch):
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    design = json.loads((HERE / 'design.json').read_text())
    config = tmp_path / 'config.json'
    config.write_text('{}')
    cpu = tmp_path / 'cpu'
    (cpu / 'result').mkdir(parents=True)
    path = cpu / 'result/derivation.json'
    inputs = dict(case_id=design['case_id'], case_sha256=design['case_sha256'],
                  prefix_ids=[1]*32557, suffix_ids=[2]*57, answer_ids=[3]*8)
    derivation = dict(status='complete', split='dev', models_loaded=False,
        source_weights_loaded=False, cuda_initialized=False, failures=[],
        cases=[dict(id=design['case_id'], case_sha256=design['case_sha256'], inputs=inputs)])
    op.write_json(path, derivation)
    design.update(config_path=str(config), config_sha256=op.sha(config), derivation_path=str(path), derivation_sha256=op.sha(path))
    op.write_json(bundle / 'design.json', design)
    monkeypatch.setitem(op.FILES, 'design.json', op.sha(bundle / 'design.json'))
    op.write_json(cpu / 'supervisor-status.json', dict(stage='completed', returncode=0))
    op.write_json(cpu / 'result/worker-receipt.json', dict(status='completed', stage='cpu-preflight',
        derivation_sha256=design['derivation_sha256'], binding_sha256=op.BINDING_SHA,
        models_loaded=False, source_weights_loaded=False, cuda_initialized=False))
    return bundle, design, derivation, cpu


def test_pending_worker_cannot_package(tmp_path, monkeypatch):
    monkeypatch.setitem(op.FILES, 'worker.py', 'PENDING_REVIEW')
    with pytest.raises(ValueError, match='freeze pending'):
        op.package(HERE.parent, tmp_path / 'no.tar')
    assert not (tmp_path / 'no.tar').exists()


def test_exact_small_package_and_extracted_bootstrap(packaged):
    _, bundle, receipt = packaged
    manifest = op.verify_deployment(bundle, receipt['deployment_sha256'])
    assert set(manifest['files']) == {'operate_probe_lily.py', 'worker.py', 'design.json', op.PLAN}
    assert manifest['scope'] == op.SCOPE and manifest['limits'] == {'gpu': [120, 4*1024**3]}
    assert not (bundle / 'operator.py').exists()
    done = subprocess.run([sys.executable, '-S', str(bundle / 'operate_probe_lily.py'), '--help'], cwd=bundle, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert 'admit' in done.stdout and '_supervise' in done.stdout
    child = subprocess.run([sys.executable, '-S', str(bundle / 'worker.py'), '--help'], cwd=bundle, capture_output=True, text=True)
    assert child.returncode == 0, child.stderr
    assert '--design' in child.stdout and '--output' in child.stdout


def test_hash_mutation_and_old_destination_refused(packaged):
    _, bundle, receipt = packaged
    with pytest.raises(FileExistsError):
        op.install(receipt['archive'], receipt['archive_sha256'], receipt['deployment_sha256'], bundle)
    with pytest.raises(ValueError, match='archive hash'):
        op.install(receipt['archive'], '0'*64, receipt['deployment_sha256'], bundle)
    manifest = json.loads((bundle / 'deployment.json').read_text())
    manifest['scope']['models_loaded'] = True
    with pytest.raises(ValueError, match='dependency/limits'):
        op.identity(manifest, bundle)
    (bundle / 'worker.py').write_text('changed')
    with pytest.raises(ValueError, match='payload changed'):
        op.verify_deployment(bundle, receipt['deployment_sha256'])


def test_cpu_prerequisite_lengths_only_evidence(cpu_inputs):
    bundle, _, _, _ = cpu_inputs
    _, evidence = op.design_inputs(bundle)
    assert evidence['prefix_length'] == 32557 and evidence['suffix_length'] == 57 and evidence['answer_length'] == 8
    assert evidence['gold_token_values_used'] is False
    assert not any(key.endswith('_ids') for key in evidence)


@pytest.mark.parametrize('change', ['config', 'derivation', 'supervisor', 'worker', 'answer_length', 'case_hash', 'prefix', 'suffix'])
def test_cpu_prerequisite_changes_refused(cpu_inputs, monkeypatch, change):
    bundle, design, derivation, cpu = cpu_inputs
    if change in ('config', 'derivation'):
        Path(design[change + '_path']).write_text('{}changed')
    elif change == 'supervisor':
        op.write_json(cpu / 'supervisor-status.json', dict(stage='failed', returncode=-9))
    elif change == 'worker':
        op.write_json(cpu / 'result/worker-receipt.json', dict(status='failed'))
    else:
        row = derivation['cases'][0]
        if change == 'case_hash':
            row['case_sha256'] = 'wrong'
        else:
            row['inputs'][{'answer_length': 'answer_ids', 'prefix': 'prefix_ids', 'suffix': 'suffix_ids'}[change]].pop()
        op.write_json(design['derivation_path'], derivation)
        design['derivation_sha256'] = op.sha(design['derivation_path'])
        worker = json.loads((cpu / 'result/worker-receipt.json').read_text())
        worker['derivation_sha256'] = design['derivation_sha256']
        op.write_json(cpu / 'result/worker-receipt.json', worker)
        op.write_json(bundle / 'design.json', design)
        monkeypatch.setitem(op.FILES, 'design.json', op.sha(bundle / 'design.json'))
    with pytest.raises(ValueError):
        op.design_inputs(bundle)


def fake_native(monkeypatch, helper):
    g = SimpleNamespace(mem_available=lambda: 64*1024**3, MIN_AVAILABLE=48*1024**3)
    n = SimpleNamespace(helpers=lambda _: (g, helper, {}))
    monkeypatch.setattr(op, 'native', lambda: n)
    monkeypatch.setattr(op, 'check_binding', lambda _: {})
    monkeypatch.setattr(op, 'design_inputs', lambda _: ({}, {'verified': True}))
    monkeypatch.setattr(op, 'verify_runtime', lambda *a: {'verified': True})
    return g


def test_prerequisite_failure_before_locks_and_preserved(packaged, monkeypatch):
    root, bundle, receipt = packaged
    fake_native(monkeypatch, {'acquire_locks': lambda _: pytest.fail('locks before prerequisite')})
    def failure(_):
        raise ValueError('CPU prerequisite failure')
    monkeypatch.setattr(op, 'design_inputs', failure)
    monkeypatch.setattr(op.subprocess, 'Popen', lambda *a, **k: pytest.fail('must not launch'))
    attempt = 'rotary-precision-v001-lily-gpu-bad-cpu'
    with pytest.raises(ValueError, match='CPU prerequisite'):
        op.admit(bundle, receipt['deployment_sha256'], attempt)
    assert json.loads((root / 'runs' / attempt / 'launch-receipt.json').read_text())['stage'] == 'admission-failed'


def test_exact_four_locks_and_group_command(packaged, monkeypatch):
    _, bundle, receipt = packaged
    locks, closed, calls = [], [], []
    fake_native(monkeypatch, {'acquire_locks': lambda paths: locks.extend(paths) or [20,21,22,23],
                             'verify_empty_gpus': lambda: {'idle': True}})
    monkeypatch.setattr(op.os, 'close', closed.append)
    monkeypatch.setattr(op.subprocess, 'Popen', lambda *a, **k: calls.append((a,k)) or SimpleNamespace(pid=8))
    result = op.admit(bundle, receipt['deployment_sha256'], 'rotary-precision-v001-lily-gpu-one')
    assert len(locks) == 4 and locks[-2:] == [Path('/tmp/onetriangle-gpu-0.lock'), Path('/tmp/onetriangle-gpu-1.lock')]
    assert calls[0][1]['pass_fds'] == (20,21,22,23) and closed == [20,21,22,23]
    assert result['worker_command'][2:] == [str(bundle/'worker.py'), '--design', str(bundle/'design.json'), '--output', str(Path(result['worker_command'][-1]))]
    assert result['limits'] == (120, 4*1024**3)
    with pytest.raises(FileExistsError):
        op.admit(bundle, receipt['deployment_sha256'], 'rotary-precision-v001-lily-gpu-two')
    assert len(calls) == 1


def test_busy_gpu_fail_no_spawn(packaged, monkeypatch):
    _, bundle, receipt = packaged
    def busy():
        raise RuntimeError('exact GPUs busy')
    fake_native(monkeypatch, {'acquire_locks': lambda _: [], 'verify_empty_gpus': busy})
    monkeypatch.setattr(op.subprocess, 'Popen', lambda *a, **k: pytest.fail('must not spawn'))
    with pytest.raises(RuntimeError, match='busy'):
        op.admit(bundle, receipt['deployment_sha256'], 'rotary-precision-v001-lily-gpu-busy')


def test_exact_gpu_supervisor_limits(monkeypatch):
    calls = []
    g = fake_native(monkeypatch, {})
    g.supervise = lambda *a, **k: calls.append((a,k))
    op.supervise('/attempt', [1,2,3,4], ['worker'])
    assert calls == [(('/attempt', [1,2,3,4], ['worker'], 'gpu'), dict(seconds=120, rss_limit=4*1024**3))]


def test_runtime_fingerprint_and_module_checks_never_touch_lm_shards(tmp_path, monkeypatch):
    root = tmp_path / 'campaign'
    python = root / 'runtime/bin/python'
    python.parent.mkdir(parents=True)
    python.write_text('runtime executable')
    module = tmp_path / 'transformers/models/ministral3/modeling_ministral3.py'
    module.parent.mkdir(parents=True)
    module.write_text('rotary implementation')
    target = tmp_path / 'model'
    target.mkdir()
    (target/'config.json').write_text('{}')
    (target/'weights.safetensors').write_text('must not hash')
    binding = dict(python_sha256=op.sha(python), torch_version='torch-test', transformers_version='tf-test',
        runtime_fingerprint={}, runtime_files={str(module):op.sha(module)}, target_path=str(target),
        target_files={'config.json':op.sha(target/'config.json'), 'weights.safetensors':'DO-NOT-READ'})
    prior = tmp_path/'prior.json'
    op.write_json(prior,binding)
    binding['prior_asset_binding'] = dict(path=str(prior), sha256=op.sha(prior))
    monkeypatch.setattr(op, 'ROOT', str(root))
    monkeypatch.setattr(op.sys, 'executable', str(python))
    monkeypatch.setattr(importlib.metadata, 'version', lambda name: {'torch':'torch-test','transformers':'tf-test'}[name])
    n = SimpleNamespace(helpers=lambda _: (None,None,dict(fingerprint_packages=[], fingerprint_source='def runtime_fingerprint(): return {}')))
    original_sha = op.sha
    seen=[]
    def guarded_sha(path):
        assert not str(path).endswith('.safetensors')
        seen.append(str(path))
        return original_sha(path)
    monkeypatch.setattr(op, 'sha', guarded_sha)
    design=dict(module_sha256=original_sha(module),config_path=str(target/'config.json'),config_sha256=original_sha(target/'config.json'))
    assert op.verify_runtime(binding,n,design)['model_weight_shards_hashed'] is False
    changed=copy.deepcopy(binding)
    changed['runtime_fingerprint']={'changed':True}
    with pytest.raises(ValueError,match='runtime binding inventory'):
        op.verify_runtime(changed,n,design)
    module.write_text('modified')
    with pytest.raises(ValueError,match='rotary implementation'):
        op.verify_runtime(binding,n,design)
    assert str(module) in seen


@pytest.mark.parametrize('key,value', [('max_wall_seconds',121), ('max_group_rss_bytes',5*1024**3),
    ('max_cuda_allocated_bytes',2*1024**3), ('max_artifact_bytes',1024**3)])
def test_resource_mutations_refused_before_admission(cpu_inputs, monkeypatch, key, value):
    bundle, design, _, _ = cpu_inputs
    design[key] = value
    op.write_json(bundle / 'design.json', design)
    monkeypatch.setitem(op.FILES, 'design.json', op.sha(bundle / 'design.json'))
    with pytest.raises(ValueError, match='resource limits'):
        op.design_inputs(bundle)


def test_bound_hf_config_symlink_only_same_model_blobs(tmp_path):
    cache = tmp_path / 'models--mistralai--pinned'
    blobs = cache / 'blobs'
    snapshot = cache / 'snapshots' / 'pinned-revision'
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    blob = blobs / 'config-content-hash'
    blob.write_text('{"head_dim":128}')
    config = snapshot / 'config.json'
    config.symlink_to('../../blobs/config-content-hash')
    expected = op.sha(blob)
    assert op.bound_config(config, expected) == {'head_dim':128}
    # The generic immutable reader must remain strict for all other bindings.
    with pytest.raises(ValueError, match='bound file changed'):
        op.bound_json(config, expected)
    blob.write_text('{"head_dim":64}')
    with pytest.raises(ValueError, match='config blob bytes changed'):
        op.bound_config(config, expected)
    outside = tmp_path / 'models--other' / 'blobs' / 'same-content'
    outside.parent.mkdir(parents=True)
    outside.write_text('{"head_dim":128}')
    config.unlink()
    config.symlink_to(outside)
    with pytest.raises(ValueError, match='escapes model cache blobs'):
        op.bound_config(config, expected)


def test_config_blob_link_chain_cannot_escape(tmp_path):
    cache = tmp_path / 'model'
    (cache / 'blobs').mkdir(parents=True)
    snapshot = cache / 'snapshots/revision'
    snapshot.mkdir(parents=True)
    outside = tmp_path / 'outside.json'
    outside.write_text('{}')
    (cache / 'blobs/redirect').symlink_to(outside)
    config = snapshot / 'config.json'
    config.symlink_to('../../blobs/redirect')
    with pytest.raises(ValueError, match='escapes model cache blobs'):
        op.bound_config(config, op.sha(outside))


def test_config_blobs_directory_cannot_redirect_outside_model(tmp_path):
    outside = tmp_path / 'outside'
    outside.mkdir()
    blob = outside / 'config-blob'
    blob.write_text('{}')
    cache = tmp_path / 'model'
    snapshot = cache / 'snapshots/revision'
    snapshot.mkdir(parents=True)
    (cache / 'blobs').symlink_to(outside, target_is_directory=True)
    config = snapshot / 'config.json'
    config.symlink_to('../../blobs/config-blob')
    with pytest.raises(ValueError, match='blobs directory is not regular'):
        op.bound_config(config, op.sha(blob))
