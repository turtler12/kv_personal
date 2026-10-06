from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent


def module(name: str):
    spec = importlib.util.spec_from_file_location('tested_' + name, ROOT / (name + '.py'))
    assert spec is not None and spec.loader is not None
    item = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(item)
    return item


def fixture():
    evaluator = module('evaluate_replay')
    selection = json.loads((ROOT / 'data-freeze-v1/selection-v1.json').read_text())
    path = evaluator.ROUTE / 'training-admission-retry-v1/retrieved-training-v1/run-v1/training/updates.jsonl'
    updates = [json.loads(line) for line in path.read_text().splitlines()]
    rows = {name: [] for name in evaluator.LABELS}
    for index, record in enumerate(selection['records']):
        original_kl = updates[record['original_step'] - 1]['kl_native_to_mapped']
        for label in evaluator.LABELS:
            kl = 9.0 if label == 'initialized_start' else (7.0 if index == 0 else .5)
            rows[label].append({
                'case_id': record['case_id'], 'article_sha256': record['article_sha256'],
                'bucket': record['prefix_bucket'], 'scope': 'training_replay', 'selection': deepcopy(record),
                'original_encounter': {'original_step': record['original_step'], 'kl_native_to_mapped': original_kl},
                'parity': {'passed': True},
                'arms': {name: {'kl': kl if name == 'mapped_correct_source' else 10.0,
                                'nll_delta': .2 if name == 'mapped_correct_source' else 1.0}
                         for name in ('mapped_correct_source', 'physical_source_zero',
                                      'within_bucket_wrong_source', 'seeded_untrained')}, **evaluator.FLAGS})
    return evaluator, rows, selection, updates


def test_fixed_denominators_tail_boundary_and_no_generalization_label():
    evaluator, rows, selection, updates = fixture()
    summary = evaluator.descriptive_summary(rows, selection, updates)
    short = summary['encounter_comparison']['by_bucket']['approximately-256']
    assert short['cases'] == 32
    assert short['endpoint_kl_at_least_7'] == 1
    assert short['mean_endpoint_kl'] == pytest.approx((7 + 31 * .5) / 32)
    for bucket in evaluator.BUCKETS:
        quartiles = summary['encounter_comparison']['by_bucket_and_order_quartile'][bucket]
        assert [quartiles[str(q)]['cases'] for q in range(1, 5)] == [8] * 4
    assert summary['classification'] == 'TRAIN_REPLAY_COMPLETE_UNQUALIFIED'
    assert 'GENERALIZATION' not in json.dumps(summary)
    assert all(summary[key] is False for key in evaluator.FLAGS)


@pytest.mark.parametrize('mutation', ['reorder', 'encounter', 'dev_scope', 'denominator', 'nan'])
def test_rejects_unpaired_or_corrupted_diagnostic(mutation):
    evaluator, rows, selection, updates = fixture()
    if mutation == 'reorder':
        rows['endpoint'][0], rows['endpoint'][1] = rows['endpoint'][1], rows['endpoint'][0]
    elif mutation == 'encounter':
        updates[selection['records'][0]['original_step'] - 1]['case_id'] = 'wrong-case'
    elif mutation == 'dev_scope':
        rows['endpoint'][0]['scope'] = 'candidate_validation'
    elif mutation == 'denominator':
        selection['records'][0]['order_quartile'] = 2
        for label in evaluator.LABELS:
            rows[label][0]['selection']['order_quartile'] = 2
    else:
        rows['endpoint'][0]['arms']['mapped_correct_source']['kl'] = float('nan')
    with pytest.raises(ValueError):
        evaluator.descriptive_summary(rows, selection, updates)


def test_refuses_to_report_without_independent_acceptance(tmp_path, monkeypatch):
    evaluator = module('evaluate_replay')
    monkeypatch.setattr(evaluator, 'ROOT', tmp_path)
    with pytest.raises(ValueError, match='regular nonsymlink'):
        evaluator.evaluate()


def test_operator_rejects_stale_or_qualifying_readiness():
    operator = module('operate')
    files = {'replay_phase.py': {'sha256': 'driver'}, 'launch_replay.py': {'sha256': 'launcher'}}
    review = {'schema': 'olmo-granite-train-replay-independent-readiness/v1',
              'verdict': 'APPROVE_FROZEN_TRAIN_REPLAY_RUN', 'approved': True,
              'config_sha256': 'config', 'manifest_sha256': 'manifest', 'archive_sha256': 'archive',
              'driver_sha256': 'driver', 'launcher_sha256': 'launcher',
              **module('evaluate_replay').FLAGS}
    operator.validate_review(review, 'config', 'manifest', 'archive', files)
    for key, value in (('quality_certified', True), ('config_sha256', 'stale')):
        with pytest.raises(ValueError):
            operator.validate_review({**review, key: value}, 'config', 'manifest', 'archive', files)


def test_builder_refuses_existing_payload_before_inspecting_prerequisites(tmp_path, monkeypatch):
    builder = module('build_bundle')
    monkeypatch.setattr(builder, 'ROOT', tmp_path)
    (tmp_path / 'protocol-h100-v1.json').write_text('original')
    with pytest.raises(FileExistsError):
        builder.build()
    assert (tmp_path / 'protocol-h100-v1.json').read_text() == 'original'


def test_builder_binding_rejects_symlink(tmp_path):
    builder = module('build_bundle')
    real = tmp_path / 'real.json'
    real.write_text('{}')
    link = tmp_path / 'link.json'
    link.symlink_to(real)
    with pytest.raises(ValueError):
        builder.bind(link)


def test_actual_postprocess_contract_roundtrip(tmp_path, monkeypatch):
    evaluator, rows, selection, _updates = fixture()
    original_root = evaluator.ROOT
    monkeypatch.setattr(evaluator, 'ROOT', tmp_path)
    data = tmp_path / 'data-freeze-v1'
    data.mkdir()
    selection_path = data / 'selection-v1.json'
    selection_path.write_bytes(
        (original_root / 'data-freeze-v1/selection-v1.json').read_bytes()
    )
    updates_path = (
        evaluator.ROUTE
        / 'training-admission-retry-v1/retrieved-training-v1/run-v1/training/updates.jsonl'
    )
    run = tmp_path / 'retrieved-replay-v1/run-v1'
    replay = run / 'replay'
    replay.mkdir(parents=True)
    evidence = {}
    for label in evaluator.LABELS:
        path = replay / f'{label}-measurements.jsonl'
        path.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows[label]))
        evidence[label] = {'measurements': evaluator.binding(path)}
    config_path = tmp_path / 'protocol-h100-v1.json'
    config = {
        'selection': evaluator.binding(selection_path),
        'training_updates': evaluator.binding(updates_path),
    }
    config_path.write_text(json.dumps(config, sort_keys=True) + '\n')
    config_sha = evaluator.binding(config_path)['sha256']
    result_path = run / 'result.json'
    result = {
        'schema': 'olmo-granite-train-replay-result/v1',
        'config_sha256': config_sha,
        'replay_rows': 128,
        'replay_cases': 64,
        'training_performed': False,
        'train_replay_performed': True,
        'dev_evaluation_performed': False,
        'classification': 'TRAIN_REPLAY_COMPLETE_UNQUALIFIED',
        'selection': config['selection'],
        'training_updates': config['training_updates'],
        'replays': evidence,
        **evaluator.FLAGS,
    }
    result_path.write_text(json.dumps(result, sort_keys=True) + '\n')
    physical_path = tmp_path / 'replay-physical-closure-v1.json'
    physical = {
        'schema': 'olmo-granite-train-replay-physical-closure/v1',
        'verdict': 'PASS_TRAIN_REPLAY_PHYSICAL_CLOSURE',
        'result': evaluator.binding(result_path),
        'config': evaluator.binding(config_path),
        'prehash_metadata_validated': True,
        'new_native_reference_files_rehashed': 64,
        'source_files_statted': 64,
        'checkpoint_files_statted': 3,
        'historical_source_files_rehashed': 0,
        'historical_checkpoint_files_rehashed': 0,
        'strict_zero_cleanup': True,
        'files': {
            f'run-v1/replay/{label}-measurements.jsonl': evidence[label]['measurements']
            for label in evaluator.LABELS
        },
        **evaluator.FLAGS,
    }
    physical_path.write_text(json.dumps(physical, sort_keys=True) + '\n')
    acceptance_path = tmp_path / 'replay-independent-acceptance-v1.json'
    acceptance = {
        'schema': 'olmo-granite-train-replay-independent-acceptance/v1',
        'verdict': 'ACCEPT_VALID_TRAIN_REPLAY',
        'approved': True,
        'config_sha256': config_sha,
        'result': evaluator.binding(result_path),
        'physical_closure': evaluator.binding(physical_path),
        **evaluator.FLAGS,
    }
    acceptance_path.write_text(json.dumps(acceptance, sort_keys=True) + '\n')
    observed = evaluator.evaluate()
    assert observed['classification'] == 'TRAIN_REPLAY_COMPLETE_UNQUALIFIED'
    assert observed['encounter_comparison']['by_bucket']['approximately-256']['cases'] == 32
    assert set(observed['measurements']) == set(evaluator.LABELS)
