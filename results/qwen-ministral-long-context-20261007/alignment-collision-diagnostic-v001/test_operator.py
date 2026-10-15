import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('collision_operator_tests', HERE / 'operate_collision_lily.py')
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)
DESIGN = json.loads((HERE / 'design.json').read_text())


@pytest.fixture
def packaged(tmp_path, monkeypatch):
    # Fixture-only core binding exercises archive mechanics; it is not a reviewed deployment.
    monkeypatch.setitem(op.FILES, op.CORE, op.sha(HERE / 'diagnostic.py'))
    root = tmp_path / 'campaign'
    (root / 'runs').mkdir(parents=True)
    monkeypatch.setattr(op, 'ROOT', str(root))
    receipt = op.package(HERE.parent, tmp_path / 'collision.tar')
    bundle = root / op.VERSION
    op.install(receipt['archive'], receipt['archive_sha256'], receipt['deployment_sha256'], bundle)
    return root, bundle, receipt


def derivation():
    cases = []
    for entry in DESIGN['cases']:
        inputs = dict(case_id=entry['id'], prefix_ids=[1, 2], suffix_ids=[3], alignment=[0], front_length=1, answer_ids=[1])
        cases.append(dict(entry, inputs=inputs, source_prefix_ids=[4, 5], input_sha256=op.digest(inputs),
            alignment_sha256=op.digest([0]), source_prefix_sha256=op.digest([4, 5]),
            target_prefix_sha256=op.digest([1, 2]), suffix_sha256=op.digest([3])))
    result = dict(version=DESIGN['version'], status='complete', split='dev', failures=[],
        design_sha256=op.FILES[op.DESIGN], plan_sha256=op.FILES[op.PLAN],
        case_file_sha256=DESIGN['case_file_sha256'], cases=cases, models_loaded=False,
        source_weights_loaded=False, cuda_initialized=False, final_evaluated=False,
        training_updates=0, cases_dropped=False)
    result['artifact_feasibility'] = op.artifact_feasibility(cases, op.TARGET_GEOMETRY)
    return result


def cpu_receipt(root, deployment_sha):
    directory = root / 'runs/alignment-collision-v001-lily-cpu-preflight-test'
    output = directory / 'result'
    output.mkdir(parents=True)
    op.write_json(directory / 'supervisor-status.json', dict(stage='completed', returncode=0))
    op.write_json(output / 'derivation.json', derivation())
    op.write_json(output / 'worker-receipt.json', dict(status='completed', stage='cpu-preflight',
        deployment_sha256=deployment_sha, binding_sha256=op.BINDING_SHA,
        prior_deployment_sha256=op.PRIOR_DEPLOYMENT_SHA, models_loaded=False,
        source_weights_loaded=False, cuda_initialized=False,
        derivation_sha256=op.sha(output / 'derivation.json')))
    return directory


def test_core_freeze_is_required(tmp_path, monkeypatch):
    monkeypatch.setitem(op.FILES, op.CORE, 'PENDING_REVIEW')
    with pytest.raises(ValueError, match='freeze pending'):
        op.package(HERE.parent, tmp_path / 'must-not-exist.tar')
    assert not (tmp_path / 'must-not-exist.tar').exists()


def test_exact_package_and_real_extracted_cli(packaged):
    _, bundle, receipt = packaged
    manifest = op.verify_deployment(bundle, receipt['deployment_sha256'])
    assert set(manifest['files']) == set(op.FILES) | {'operate_collision_lily.py'}
    assert not (bundle / 'operator.py').exists()
    assert (bundle / 'native_helper.py').read_bytes() == (HERE.parent / op.SOURCES['native_helper.py']).read_bytes()
    done = subprocess.run([sys.executable, '-S', str(bundle / 'operate_collision_lily.py'), '--help'],
                          cwd=bundle, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert 'admit' in done.stdout and '_worker' in done.stdout


def test_archive_mutations_and_existing_destination_refused(packaged):
    _, bundle, receipt = packaged
    with pytest.raises(ValueError, match='archive hash'):
        op.install(receipt['archive'], '0'*64, receipt['deployment_sha256'], bundle)
    with pytest.raises(ValueError, match='deployment hash'):
        op.install(receipt['archive'], receipt['archive_sha256'], '0'*64, bundle)
    with pytest.raises(FileExistsError):
        op.install(receipt['archive'], receipt['archive_sha256'], receipt['deployment_sha256'], bundle)
    (bundle / 'native_helper.py').write_text('changed')
    with pytest.raises(ValueError, match='payload changed'):
        op.verify_deployment(bundle, receipt['deployment_sha256'])


@pytest.mark.parametrize('key,value', [('status', 'failed'), ('split', 'final'), ('failures', ['x']),
    ('models_loaded', True), ('source_weights_loaded', True), ('cuda_initialized', True),
    ('final_evaluated', True), ('training_updates', 1), ('cases_dropped', True), ('case_file_sha256', 'wrong')])
def test_derivation_invariants(key, value):
    row = derivation()
    row[key] = value
    with pytest.raises(ValueError):
        op.validate_derivation(row, DESIGN)


def test_case_order_subset_and_tokens_refused():
    for mutation in ('reverse', 'drop', 'token'):
        row = derivation()
        if mutation == 'reverse':
            row['cases'].reverse()
        elif mutation == 'drop':
            row['cases'].pop()
        else:
            row['cases'][0]['inputs']['alignment'] = [1]
        with pytest.raises(ValueError):
            op.validate_derivation(row, DESIGN)


def test_cpu_receipt_and_supervisor_guards(packaged):
    root, _, receipt = packaged
    directory = cpu_receipt(root, receipt['deployment_sha256'])
    op.validate_cpu(directory, receipt['deployment_sha256'], DESIGN)
    with pytest.raises(ValueError, match='binding mismatch'):
        op.validate_cpu(directory, 'wrong', DESIGN)
    op.write_json(directory / 'supervisor-status.json', dict(stage='failed', returncode=-9))
    with pytest.raises(ValueError, match='incomplete'):
        op.validate_cpu(directory, receipt['deployment_sha256'], DESIGN)


def fake_native(monkeypatch, helpers):
    g = SimpleNamespace(mem_available=lambda: 64*1024**3, MIN_AVAILABLE=48*1024**3)
    n = SimpleNamespace(helpers=lambda _: (g, helpers, {}), verify_assets=lambda *a: None)
    monkeypatch.setattr(op, 'native', lambda: n)
    monkeypatch.setattr(op, 'check_binding', lambda _: {})
    return n, g


def test_cpu_intent_duplicate_prevents_spawn(packaged, monkeypatch):
    root, bundle, receipt = packaged
    fake_native(monkeypatch, {})
    calls = []
    monkeypatch.setattr(op.subprocess, 'Popen', lambda *a, **k: calls.append((a, k)) or SimpleNamespace(pid=7))
    op.admit(bundle, receipt['deployment_sha256'], 'cpu-preflight', 'alignment-collision-v001-lily-cpu-preflight-one')
    with pytest.raises(FileExistsError):
        op.admit(bundle, receipt['deployment_sha256'], 'cpu-preflight', 'alignment-collision-v001-lily-cpu-preflight-two')
    assert len(calls) == 1 and calls[0][1]['pass_fds'] == ()
    assert (root / (op.VERSION + '-cpu-preflight-intent.json')).exists()


def test_gpu_busy_retains_failed_admission(packaged, monkeypatch):
    root, bundle, receipt = packaged
    cpu = cpu_receipt(root, receipt['deployment_sha256'])
    locks = []
    def busy():
        raise RuntimeError('busy exact GPUs')
    fake_native(monkeypatch, {'acquire_locks': lambda paths: locks.extend(paths) or [], 'verify_empty_gpus': busy})
    monkeypatch.setattr(op.subprocess, 'Popen', lambda *a, **k: pytest.fail('must not spawn'))
    attempt = 'alignment-collision-v001-lily-gpu-busy'
    with pytest.raises(RuntimeError, match='busy'):
        op.admit(bundle, receipt['deployment_sha256'], 'gpu', attempt, cpu)
    assert len(locks) == 4
    assert locks[-2:] == [Path('/tmp/onetriangle-gpu-0.lock'), Path('/tmp/onetriangle-gpu-1.lock')]
    assert json.loads((root / 'runs' / attempt / 'launch-receipt.json').read_text())['stage'] == 'admission-failed'


def test_gpu_inherits_and_closes_four_locks(packaged, monkeypatch):
    root, bundle, receipt = packaged
    cpu = cpu_receipt(root, receipt['deployment_sha256'])
    fake_native(monkeypatch, {'acquire_locks': lambda _: [20, 21, 22, 23], 'verify_empty_gpus': lambda: {'idle': True}})
    calls, closed = [], []
    monkeypatch.setattr(op.os, 'close', closed.append)
    monkeypatch.setattr(op.subprocess, 'Popen', lambda *a, **k: calls.append((a, k)) or SimpleNamespace(pid=9))
    op.admit(bundle, receipt['deployment_sha256'], 'gpu', 'alignment-collision-v001-lily-gpu-one', cpu)
    assert calls[0][1]['pass_fds'] == (20, 21, 22, 23) and closed == [20, 21, 22, 23]


def test_supervisor_exact_limits(monkeypatch):
    _, g = fake_native(monkeypatch, {})
    calls = []
    g.supervise = lambda *a, **k: calls.append(k)
    for stage in op.LIMITS:
        op.supervise('/bundle', '/attempt', [], ['worker'], stage)
    assert calls == [dict(seconds=600, rss_limit=8*1024**3), dict(seconds=1800, rss_limit=64*1024**3)]


def test_gpu_receipt_difference_blocks_target_load(packaged, monkeypatch):
    root, bundle, receipt = packaged
    cpu = cpu_receipt(root, receipt['deployment_sha256'])
    directory = root / 'runs/worker-test'
    directory.mkdir()
    fake_native(monkeypatch, {})
    monkeypatch.setattr(op, 'load_helpers', lambda _: None)
    changed = derivation()
    changed['tokenizer_identity'] = 'changed'
    monkeypatch.setattr(op, 'prepare', lambda *a: (changed, [], {}, {}))
    fake_torch = SimpleNamespace(set_num_threads=lambda _: None, set_float32_matmul_precision=lambda _: None,
                                cuda=SimpleNamespace(is_initialized=lambda: False, device_count=lambda: pytest.fail('CUDA queried before CPU equality')))
    monkeypatch.setitem(sys.modules, 'torch', fake_torch)
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(AutoModelForImageTextToText=SimpleNamespace(
        from_pretrained=lambda *a, **k: pytest.fail('model loaded before CPU equality'))))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1')
    with pytest.raises(ValueError, match='exact CPU receipt'):
        op.run_worker(bundle, receipt['deployment_sha256'], 'gpu', directory, cpu)
    state = json.loads((directory / 'result/worker-receipt.json').read_text())
    assert state['status'] == 'failed' and state['models_loaded'] is False


def test_cpu_worker_never_loads_model(packaged, monkeypatch):
    root, bundle, receipt = packaged
    directory = root / 'runs/cpu-worker-test'
    directory.mkdir()
    fake_native(monkeypatch, {})
    monkeypatch.setattr(op, 'load_helpers', lambda _: None)
    monkeypatch.setattr(op, 'prepare', lambda *a: (derivation(), [], {}, {}))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(set_num_threads=lambda _: None,
        set_float32_matmul_precision=lambda _: None, cuda=SimpleNamespace(is_initialized=lambda: False)))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(AutoModelForImageTextToText=SimpleNamespace(
        from_pretrained=lambda *a, **k: pytest.fail('CPU loaded model'))))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    state = op.run_worker(bundle, receipt['deployment_sha256'], 'cpu-preflight', directory)
    assert state['status'] == 'completed' and state['models_loaded'] is False


def test_actual_token_semantics_and_fact_positions():
    class Protocol:
        front = [90]
        def prefix(self, ids):
            return self.front + ids
        def suffix(self, ids):
            return ids + [91]
    questions = []
    tokenizer = SimpleNamespace(encode=lambda s, **k: questions.append(s) or list(range(len(s))))
    runtime = dict(source_tokenizer=tokenizer, target_tokenizer=tokenizer, source_protocol=Protocol(),
        target_protocol=Protocol(), encode=lambda tok, s: ([1, 2, 3], [(0, 1), (1, 2), (2, 3)]),
        align=lambda s, t: [0, 0, 2], source_max_positions=40960, eos=[2])
    case = dict(id='x', prefix='abc', suffix='Q?', answer='yes', budget=16384, task='lookup',
                fact_positions=[dict(char_start=1, char_end=3)])
    row = op.tokenize_case(case, runtime)
    assert questions[0] == '\n\nQ?\nGive only the exact answer, with no explanation.'
    assert row['inputs']['alignment'] == [0, 0, 2]
    assert row['inputs']['fact_token_positions'] == [2, 3]
    assert row['source_positions'] == row['target_positions'] == 4
    assert row['target_total_with_reserve'] == 4 + len(questions[0]) + 1 + 64
    assert op.normalized_answer('  "hello  world." ') == 'hello world'


def test_resource_limits(tmp_path):
    torch = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 2, max_memory_allocated=lambda _: 0))
    op.resources(tmp_path, torch)
    torch.cuda.max_memory_allocated = lambda i: op.PEAK_BYTES + int(i == 1)
    with pytest.raises(ValueError, match='65GiB'):
        op.resources(tmp_path, torch)
    torch.cuda.max_memory_allocated = lambda _: 0
    with (tmp_path / 'sparse').open('wb') as stream:
        stream.truncate(op.ARTIFACT_BYTES + 1)
    with pytest.raises(ValueError, match='16GiB'):
        op.resources(tmp_path, torch)


def test_prior_helpers_match_review():
    assert op.sha(HERE.parent / 'nq-native-candidate-v001/operate_native_lily.py') == op.NATIVE_SHA
    assert op.sha(HERE.parent / op.SOURCES['native_helper.py']) == op.FILES['native_helper.py']


def test_fake_gpu_loads_only_target_after_exact_cpu_match(packaged, monkeypatch):
    root, bundle, receipt = packaged
    cpu = cpu_receipt(root, receipt['deployment_sha256'])
    directory = root / 'runs/gpu-worker-test'
    directory.mkdir()
    n, _ = fake_native(monkeypatch, {})
    n.TARGET, n.TARGET_REVISION = '/snapshot/revision', 'revision'
    evidence = dict(devices=['cuda:1'], source_model_loaded=False)
    harness = SimpleNamespace(frozen_evidence=lambda _: evidence)
    monkeypatch.setattr(op, 'load_helpers', lambda _: harness)
    model = SimpleNamespace(config=SimpleNamespace(_name_or_path=n.TARGET), generation_config=SimpleNamespace(eos_token_id=2))
    calls = []
    def load(*a, **k):
        calls.append((a, k))
        return model
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(AutoModelForImageTextToText=SimpleNamespace(from_pretrained=load)))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(bfloat16='BF16', set_num_threads=lambda _: None,
        set_float32_matmul_precision=lambda _: None, cuda=SimpleNamespace(is_initialized=lambda: bool(calls), device_count=lambda: 2)))
    monkeypatch.setattr(op, 'prepare', lambda *a: (derivation(), [], dict(eos=[2]), {'modeling': SimpleNamespace(FrozenLM=lambda m: m)}))
    monkeypatch.setattr(op, 'load_module', lambda *a: None)
    monkeypatch.setattr(op, 'run_panel', lambda *a: dict(resources={'checked': True}))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1')
    state = op.run_worker(bundle, receipt['deployment_sha256'], 'gpu', directory, cpu)
    assert calls == [((n.TARGET,), dict(local_files_only=True, dtype='BF16', device_map={'': 'cuda:1'}, attn_implementation='sdpa'))]
    assert state['status'] == 'completed' and state['models_loaded'] is True and state['source_weights_loaded'] is False


def test_panel_fixed_order_and_failure_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(op, 'resources', lambda *a: {})
    monkeypatch.setattr(op, 'repeat_summary', lambda *a: {})
    cases = [dict(id=str(i), answer='yes', budget=16384, task='lookup') for i in range(12)]
    rows = [dict(inputs={'case_id': c['id']}) for c in cases]
    calls = []
    def run(lm, inputs, directory, **kwargs):
        calls.append((inputs['repeat'], inputs['case_id']))
        assert kwargs['decode_and_score']([1]) == {'text': 'yes.', 'exact': True}
        result = dict(status='complete', arms={'full-native': dict(exact=True, ended=True, token_ids=[1],
            actual_positions=list(range(5000)))}, native_integrity={'passed': False}, position_integrity={'passed': True})
        directory.mkdir()
        op.write_json(directory / 'metrics.json', result)
        return result
    runtime = {'target_tokenizer': SimpleNamespace(decode=lambda *a, **k: 'yes.')}
    op.run_panel(SimpleNamespace(run_case=run), None, rows, cases, runtime, tmp_path, None, None, None)
    assert calls == [(r, str(i)) for r in range(2) for i in range(12)]
    progress_file = tmp_path / 'panel-progress.json'
    progress = json.loads(progress_file.read_text())
    assert progress_file.stat().st_size < 30000
    for row in progress['cases']:
        assert 'result' not in row and 'actual_positions' not in row['arms']['full-native']
        assert row['arms']['full-native'] == {'exact': True, 'ended': True, 'token_ids': [1]}
        assert row['native_integrity'] == {'passed': False} and row['position_integrity'] == {'passed': True}
        assert op.sha(tmp_path / 'panel' / row['metrics']['path']) == row['metrics']['sha256']
    failed = tmp_path / 'failure'
    failed.mkdir()
    def fail(*a, **k):
        raise RuntimeError('preserved case failure')
    with pytest.raises(RuntimeError, match='preserved case failure'):
        op.run_panel(SimpleNamespace(run_case=fail), None, rows, cases, runtime, failed, None, None, None)
    report = json.loads((failed / 'panel-progress.json').read_text())
    assert report['status'] == 'failed' and report['cases'][0]['case_id'] == '0'
    assert 'preserved case failure' in report['cases'][0]['error']


def test_repeat_summary_compares_tensor_values_and_preserves_integrity(tmp_path):
    artifact = tmp_path / 'tensor.json'
    artifact.write_text('[1, 2, 3]')
    ref = dict(path=artifact.name, sha256=op.sha(artifact))
    results = []
    for repeat in range(2):
        for entry in DESIGN['cases']:
            arms = {arm: dict(token_ids=[1], ended=True, exact=arm != 'collision-projected-native',
                forced_expected_token_ids=[1, 2], first_logits=ref, forced_logits=ref)
                for arm in DESIGN['arms']}
            results.append(dict(case_id=entry['id'], result=dict(entry, arms=arms, native_integrity={'passed': False})))
    fake_torch = SimpleNamespace(load=lambda p, **k: json.loads(p.read_text()), equal=lambda a, b: a == b)
    report = op.repeat_summary(results, tmp_path, fake_torch)
    assert report['hard_case_losses'] == {'16384': [4, 4], '32768': [4, 4]}
    assert report['descriptive_conclusion'] == 'material-contribution-both-budgets'
    assert all(gate == {'passed': False} for gate in report['native_integrity_gates'])
    fake_torch.equal = lambda a, b: False
    assert op.repeat_summary(results, tmp_path, fake_torch)['descriptive_conclusion'] == 'inconclusive-nonreproducible'


def test_feasibility_exact_collision_and_logit_formula():
    rows = [dict(id='case', inputs=dict(alignment=[0, 0, 1, 2, 2, 2], answer_ids=[7, 8]))]
    evidence = op.artifact_feasibility(rows, op.TARGET_GEOMETRY)
    per_row = 2 * 2 * 40 * 8 * 128 * 2
    row = evidence['cases'][0]
    assert row['native_collision_rows'] == 5 and row['collision_groups'] == 2
    assert row['native_rows_bytes'] == 5 * per_row
    assert row['projected_bf16_means_bytes'] == 2 * per_row
    assert row['removed_redundant_fp32_means_bytes'] == 4 * per_row
    assert row['first_and_forced_logits_bytes'] == 2 * 3 * 4 * 131072 * 4
    assert evidence['required_with_reserve_bytes'] == evidence['required_tensor_bytes'] + 2 * 1024**3
    op.require_artifact_feasibility(evidence)
    with pytest.raises(ValueError, match='geometry changed'):
        op.artifact_feasibility(rows, dict(op.TARGET_GEOMETRY, head_dim=64))


def test_cpu_feasibility_must_be_present_exact_and_fit():
    row = derivation()
    row.pop('artifact_feasibility')
    with pytest.raises(ValueError, match='feasibility evidence changed'):
        op.validate_derivation(row, DESIGN)
    row = derivation()
    row['artifact_feasibility']['required_tensor_bytes'] += 1
    with pytest.raises(ValueError, match='feasibility evidence changed'):
        op.validate_derivation(row, DESIGN)
    huge = [dict(id='huge', inputs=dict(alignment=[0] * 100000, answer_ids=[1]))]
    evidence = op.artifact_feasibility(huge, op.TARGET_GEOMETRY)
    assert not evidence['fits']
    with pytest.raises(ValueError, match='GPU forbidden'):
        op.require_artifact_feasibility(evidence)


def test_original_cpu_inputs_old_layout_fails_repaired_layout_fits():
    # Immutable CPU-only evidence collected before any diagnostic model outcomes.
    path = HERE / 'transport-v001/status-20261014T183116822721Z/result/derivation.json'
    original = json.loads(path.read_text())
    evidence = op.artifact_feasibility(original['cases'], op.TARGET_GEOMETRY)
    assert evidence['old_layout_tensor_bytes'] > op.ARTIFACT_BYTES
    assert evidence['required_with_reserve_bytes'] <= op.ARTIFACT_BYTES
    op.require_artifact_feasibility(evidence)
