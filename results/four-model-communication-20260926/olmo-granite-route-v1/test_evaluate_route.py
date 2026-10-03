"""Do not classify stale, incomplete, or unaccepted GPU evaluation artifacts."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

STUDY = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('route_evaluator_test', STUDY / 'evaluate_route.py')
assert spec and spec.loader
subject = importlib.util.module_from_spec(spec)
spec.loader.exec_module(subject)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + '\n')
    return subject.binding(path)


def fixture_tree(tmp_path, monkeypatch, *, kl_end=0.2):
    root = tmp_path / 'evaluation-v1'
    run = root / 'retrieved-evaluation-v1/run-v1'
    run.mkdir(parents=True)
    monkeypatch.setattr(subject, 'STUDY', tmp_path)
    monkeypatch.setattr(subject, 'ROOT', root)
    shutil.copyfile(STUDY / 'compare_route.py', tmp_path / 'compare_route.py')
    flags = subject.FLAGS
    cases = [{'id': f'case-{i}', 'article_sha256': hashlib.sha256(str(i).encode()).hexdigest(),
              'prefix_bucket': 'approximately-256' if i < 32 else 'approximately-512'} for i in range(64)]
    data = put(tmp_path / 'data-v1/cases-v1.json', {'validation_cases': cases})
    config = put(root / 'protocol-h100-v1.json', {'data': data})
    measurements = {}
    for label in subject.LABELS:
        rows = []
        for case in cases:
            rows.append({'case_id': case['id'], 'article_sha256': case['article_sha256'],
                         'bucket': case['prefix_bucket'], 'parity': {'passed': True},
                         'arms': {'mapped_correct_source': {'kl': 0.5 if label == 'initialized_start' else kl_end,
                                                            'nll_delta': 0.1},
                                  **{arm: {'kl': 0.9, 'nll_delta': 0.3} for arm in ('physical_source_zero', 'within_bucket_wrong_source', 'seeded_untrained')}},
                         **flags})
        path = run / f'evaluation/{label}-measurements.jsonl'
        path.parent.mkdir(exist_ok=True)
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        measurements[label] = subject.binding(path)
    result = put(run / 'result.json', {'schema': 'olmo-granite-route-evaluation-result/v1',
                                      'config_sha256': config['sha256'], 'evaluation_rows': 128,
                                      'training_performed': False, 'dev_evaluation_performed': True,
                                      'evaluations': {label: {'measurements': item} for label, item in measurements.items()}, **flags})
    physical = put(root / 'evaluation-physical-closure-v1.json', {
        'schema': 'olmo-granite-route-evaluation-physical-closure/v1',
        'verdict': 'PASS_ROUTE_EVALUATION_PHYSICAL_CLOSURE', 'config': config,
        'result': result, 'prehash_metadata_validated': True, 'new_native_reference_files_rehashed': 64,
        'source_files_statted': 64, 'checkpoint_files_statted': 3, 'historical_source_files_rehashed': 0,
        'historical_checkpoint_files_rehashed': 0, 'strict_zero_cleanup': True,
        'files': {f'run-v1/evaluation/{label}-measurements.jsonl': item for label, item in measurements.items()}, **flags})
    acceptance = {'schema': 'olmo-granite-route-evaluation-independent-acceptance/v1',
                  'verdict': 'ACCEPT_VALID_ROUTE_EVALUATION_PHASE', 'approved': True,
                  'config_sha256': config['sha256'], 'result': result, 'physical_closure': physical, **flags}
    put(root / 'evaluation-independent-acceptance-v1.json', acceptance)
    return root


def test_accepted_relative_gain_does_not_certify_quality(tmp_path, monkeypatch):
    fixture_tree(tmp_path, monkeypatch)
    result = subject.evaluate()
    assert result['classification'] == 'OLMO_GRANITE_ROUTE_GENERALIZATION_SUPPORTED'
    assert result['quality_certified'] is False
    assert result['route_qualified'] is False
    for bucket in result['buckets'].values():
        assert bucket['all_gates_passed'] is True
        assert bucket['absolute_endpoint_references']['mean_kl_at_most_0_02'] is False


def test_failure_is_reported_without_reselection(tmp_path, monkeypatch):
    fixture_tree(tmp_path, monkeypatch, kl_end=0.45)
    assert subject.evaluate()['classification'] == 'OLMO_GRANITE_ROUTE_GENERALIZATION_NOT_SUPPORTED'


@pytest.mark.parametrize('target', ['result', 'physical_closure', 'measurements', 'data', 'comparator'])
def test_changed_accepted_bytes_are_rejected(tmp_path, monkeypatch, target):
    root = fixture_tree(tmp_path, monkeypatch)
    paths = {'result': root / 'retrieved-evaluation-v1/run-v1/result.json',
             'physical_closure': root / 'evaluation-physical-closure-v1.json',
             'measurements': root / 'retrieved-evaluation-v1/run-v1/evaluation/endpoint-measurements.jsonl',
             'data': tmp_path / 'data-v1/cases-v1.json', 'comparator': tmp_path / 'compare_route.py'}
    with paths[target].open('a') as stream:
        stream.write('\n')
    with pytest.raises(ValueError):
        subject.evaluate()


def test_physical_closure_alone_cannot_replace_independent_acceptance(tmp_path, monkeypatch):
    root = fixture_tree(tmp_path, monkeypatch)
    (root / 'evaluation-independent-acceptance-v1.json').unlink()
    with pytest.raises(ValueError, match='regular nonsymlink'):
        subject.evaluate()
