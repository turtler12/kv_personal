import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('oracle_operator_tests', HERE / 'operate_oracle_cpu_lily.py')
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)
ORIGINAL = HERE.parent / 'nq-native-export-v001/evidence-dev48-20261014T080046446458Z/bundle'


@pytest.fixture
def packaged(tmp_path, monkeypatch):
    root = tmp_path / 'campaign'
    (root / 'runs').mkdir(parents=True)
    monkeypatch.setattr(op, 'ROOT', str(root))
    receipt = op.package(HERE.parent, tmp_path / 'oracle.tar')
    bundle = root / op.VERSION
    op.install(receipt['archive'], receipt['archive_sha256'], receipt['deployment_sha256'], bundle)
    return root, bundle, receipt


def fake_runtime():
    class Protocol:
        front, back = [1], [2]
        def prefix(self, ids):
            return self.front + ids
        def suffix(self, ids):
            return ids + self.back
    def encode(tokenizer, text):
        return list(range((len(text) + 3) // 4)), [(i, min(i + 4, len(text))) for i in range(0, len(text), 4)]
    return dict(source_tokenizer=None, target_tokenizer=None, source_protocol=Protocol(),
        target_protocol=Protocol(), encode=encode, tokenizer_identity={'fake': 'CPU unit test only'})


def complete_receipt():
    ids = [str(i) for i in range(48)]
    return dict(version=op.VERSION, status='complete', split='dev', transform_sha256=op.FILES[op.CORE],
        prompt_sha256=op.FILES[op.PROMPT], models_loaded=False, source_weights_loaded=False,
        cuda_initialized=False, final_accessed=False, model_token_lengths_verified=True,
        original_case_ids=ids, cases=[dict(id=i, status='complete') for i in ids], failures=[], **op.SCOPE)


def test_package_identity_and_real_extracted_cli(packaged):
    _, bundle, receipt = packaged
    manifest = op.verify_deployment(bundle, receipt['deployment_sha256'])
    assert manifest['scope'] == op.SCOPE
    assert set(manifest['files']) == set(op.FILES) | {'operate_oracle_cpu_lily.py'}
    assert not (bundle / 'operator.py').exists()
    done = subprocess.run([sys.executable, '-S', str(bundle / 'operate_oracle_cpu_lily.py'), '--help'], cwd=bundle, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert 'admit' in done.stdout and '_worker' in done.stdout
    done = subprocess.run([sys.executable, '-S', str(bundle / 'operate_oracle_cpu_lily.py'), 'admit', '--stage', 'gpu'], capture_output=True, text=True)
    assert done.returncode != 0


def test_hash_scope_and_exclusive_destination_guards(packaged):
    _, bundle, receipt = packaged
    with pytest.raises(ValueError, match='archive hash'):
        op.install(receipt['archive'], '0'*64, receipt['deployment_sha256'], bundle)
    with pytest.raises(FileExistsError):
        op.install(receipt['archive'], receipt['archive_sha256'], receipt['deployment_sha256'], bundle)
    manifest = json.loads((bundle / 'deployment.json').read_text())
    manifest['scope']['benchmark_eligible'] = True
    with pytest.raises(ValueError, match='dependency/limits mismatch'):
        op.identity(manifest, bundle)
    (bundle / op.PROMPT).write_text('modified')
    with pytest.raises(ValueError, match='payload changed'):
        op.verify_deployment(bundle, receipt['deployment_sha256'])


@pytest.mark.parametrize('key', ['gold_assisted', 'benchmark_eligible', 'training_eligible',
    'headroom_certification_eligible', 'final_eligible', 'transfer_success', 'original_budget_is_provenance_only',
    'long_context_benchmark', 'selection_uses_model_outcomes', 'original_gates_changed', 'cases_dropped',
    'models_loaded', 'source_weights_loaded', 'cuda_initialized', 'final_accessed', 'model_token_lengths_verified'])
def test_receipt_scope_guards(key):
    row = complete_receipt()
    row[key] = not row[key]
    with pytest.raises(ValueError):
        op.validate_preparation(row)


def test_failures_and_subsets_not_success():
    for kind in ('failed', 'subset', 'reordered'):
        row = complete_receipt()
        if kind == 'failed':
            row['failures'] = [{'id': '0'}]
        elif kind == 'subset':
            row['cases'].pop()
        else:
            row['cases'].reverse()
        with pytest.raises(ValueError, match='all48'):
            op.validate_preparation(row)


def test_short_excerpts_do_not_require_ninety_percent_budget():
    core = op.load_module(HERE / 'support_oracle.py', op.FILES[op.CORE], 'oracle_test_core')
    case = dict(id='short', split='dev', question='Where?', prefix='Here.', original_budget=32768,
        gold_assisted=True, benchmark_eligible=False, training_eligible=False,
        headroom_certification_eligible=False, final_eligible=False)
    row = op.tokenize_case(case, fake_runtime(), 'Q:{question}', core)
    assert row['streams']['target']['total_with_reserve'] < 32768 * 0.9
    op.validate_token_lengths(row)
    assert row['query_sha256'] == core.sha('Q:Where?')
    assert row['streams']['target']['chat_front_tokens'] == row['streams']['target']['chat_back_tokens'] == 1
    bad = copy.deepcopy(row)
    bad['streams']['source']['total_with_reserve'] = 40961
    with pytest.raises(ValueError, match='source resource cap'):
        op.validate_token_lengths(bad)
    bad = copy.deepcopy(row)
    bad['streams']['target']['total_with_reserve'] = 32769
    with pytest.raises(ValueError, match='target resource upper'):
        op.validate_token_lengths(bad)
    case['budget'] = 32768
    with pytest.raises(ValueError, match='provenance'):
        op.tokenize_case(case, fake_runtime(), 'Q:{question}', core)


def test_real_all48_core_roundtrips_with_fake_cpu_tokenization(packaged, tmp_path, monkeypatch):
    _, bundle, _ = packaged
    prior = tmp_path / 'prior'
    prior.mkdir()
    (prior / 'scoring').symlink_to(HERE.parent / 'nq-scoring-adapter-v001', target_is_directory=True)
    monkeypatch.setattr(op, 'PRIOR', str(prior))
    output = tmp_path / 'derived'
    receipt = op.derive(bundle, {'manifest_path': str(ORIGINAL / 'manifest.json')}, fake_runtime(), output)
    assert len(receipt['cases']) == 48 and receipt['failures'] == []
    assert sum(c['positive_annotation_span_sets'] for c in receipt['cases']) == 187
    assert sum(c['short_spans_roundtripped'] for c in receipt['cases']) == 243
    for row in receipt['cases']:
        for key in ('cases', 'fixtures', 'token_receipt'):
            assert op.sha(output / row[key]['path']) == row[key]['sha256']
    with pytest.raises(FileExistsError):
        op.derive(bundle, {'manifest_path': str(ORIGINAL / 'manifest.json')}, fake_runtime(), output)


def test_length_failure_retains_all48_inputs_fixtures_and_token_evidence(packaged, tmp_path, monkeypatch):
    _, bundle, _ = packaged
    prior = tmp_path / 'prior'
    prior.mkdir()
    (prior / 'scoring').symlink_to(HERE.parent / 'nq-scoring-adapter-v001', target_is_directory=True)
    monkeypatch.setattr(op, 'PRIOR', str(prior))
    def fail(_):
        raise ValueError('forced resource failure')
    monkeypatch.setattr(op, 'validate_token_lengths', fail)
    output = tmp_path / 'failure'
    with pytest.raises(ValueError, match='completion mismatch'):
        op.derive(bundle, {'manifest_path': str(ORIGINAL / 'manifest.json')}, fake_runtime(), output)
    receipt = json.loads((output / 'preparation.json').read_text())
    assert len(receipt['cases']) == len(receipt['failures']) == 48
    assert all(row['status'] == 'failed' and 'actual_lengths' in row and 'token_receipt' in row for row in receipt['cases'])
    assert len(list((output / 'cases').glob('*.json'))) == len(list((output / 'fixtures').glob('*.json'))) == 48


def fake_native(monkeypatch):
    n = SimpleNamespace(verify_assets=lambda *a: None)
    monkeypatch.setattr(op, 'native', lambda: n)
    monkeypatch.setattr(op, 'check_binding', lambda _: {})
    return n


def test_one_persistent_intent_no_repeat_launch(packaged, monkeypatch):
    root, bundle, receipt = packaged
    fake_native(monkeypatch)
    calls = []
    monkeypatch.setattr(op.subprocess, 'Popen', lambda *a, **k: calls.append((a, k)) or SimpleNamespace(pid=9))
    op.admit(bundle, receipt['deployment_sha256'], 'nq-support-oracle-v001-lily-cpu-preflight-one')
    with pytest.raises(FileExistsError):
        op.admit(bundle, receipt['deployment_sha256'], 'nq-support-oracle-v001-lily-cpu-preflight-two')
    assert len(calls) == 1
    assert (root / (op.VERSION + '-cpu-preflight-intent.json')).exists()


def test_exact_cpu_supervisor_no_gpu_locks(monkeypatch):
    n = fake_native(monkeypatch)
    calls = []
    n.helpers = lambda _: (SimpleNamespace(supervise=lambda *a, **k: calls.append((a, k))), {}, {})
    op.supervise('/attempt', ['worker'])
    assert calls == [(('/attempt', [], ['worker'], 'cpu-preflight'), dict(seconds=600, rss_limit=8*1024**3))]


@pytest.mark.parametrize('cuda_before,cuda_after,hidden', [(True, True, ''), (False, True, ''), (False, False, '0,1')])
def test_worker_cuda_guards_preserve_failure(packaged, monkeypatch, cuda_before, cuda_after, hidden):
    root, bundle, receipt = packaged
    directory = root / 'runs/worker'
    directory.mkdir()
    fake_native(monkeypatch)
    flag = [cuda_before]
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(set_num_threads=lambda _: None,
        cuda=SimpleNamespace(is_initialized=lambda: flag[0])))
    monkeypatch.setattr(op, 'load_runtime', lambda *a: flag.__setitem__(0, cuda_after) or {})
    monkeypatch.setattr(op, 'derive', lambda *a: pytest.fail('unsafe preparation started'))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', hidden)
    with pytest.raises(ValueError, match='CUDA'):
        op.run_worker(bundle, receipt['deployment_sha256'], directory)
    state = json.loads((directory / 'result/worker-receipt.json').read_text())
    assert state['status'] == 'failed' and state['models_loaded'] is False


def test_worker_success_no_model_loading(packaged, monkeypatch):
    root, bundle, receipt = packaged
    directory = root / 'runs/worker'
    directory.mkdir()
    fake_native(monkeypatch)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(set_num_threads=lambda _: None,
        cuda=SimpleNamespace(is_initialized=lambda: False)))
    monkeypatch.setattr(op, 'load_runtime', lambda *a: {})
    def derive(*args):
        output = args[-1]
        output.mkdir()
        op.write_json(output / 'preparation.json', complete_receipt())
    monkeypatch.setattr(op, 'derive', derive)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    state = op.run_worker(bundle, receipt['deployment_sha256'], directory)
    assert state['status'] == 'completed'
    assert state['models_loaded'] is state['cuda_initialized'] is False
