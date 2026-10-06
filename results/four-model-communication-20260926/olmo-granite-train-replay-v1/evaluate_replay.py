"""Publish fixed TRAIN replay diagnostics after independent execution acceptance."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import fmean
from typing import Any

ROOT = Path(__file__).resolve().parent
ROUTE = ROOT.parent / 'olmo-granite-route-v1'
COMPARATOR_SHA = '248f9f70f8ecc699d7f8875124ea862a67d60855d5da1d1aff4710df33cdc85c'
FLAGS = {key: False for key in ('quality_certified', 'qualification_allowed',
                              'route_qualified', 'promotion_allowed', 'winner_selected')}
LABELS = ('initialized_start', 'endpoint')
BUCKETS = ('approximately-256', 'approximately-512')


def binding(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError('evidence must be a regular nonsymlink file')
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def same_content(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return all(left.get(key) == right.get(key) for key in ('bytes', 'sha256'))


def read(path: Path) -> Any:
    binding(path)
    return json.loads(path.read_text())


def frozen_comparator() -> Any:
    path = ROUTE / 'compare_route.py'
    if binding(path)['sha256'] != COMPARATOR_SHA:
        raise ValueError('frozen comparator changed')
    spec = importlib.util.spec_from_file_location('train_replay_relative_arithmetic', path)
    if spec is None or spec.loader is None:
        raise ValueError('cannot load frozen comparator')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def finite(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError('expected finite KL')
    if value < -1e-5:
        raise ValueError('KL below frozen roundoff tolerance')
    return float(value)


def descriptive_summary(rows: dict[str, list[dict[str, Any]]],
                        selection: dict[str, Any], updates: list[dict[str, Any]]) -> dict[str, Any]:
    records = selection['records']
    ids = [record['case_id'] for record in records]
    if (len(ids) != 64 or len(set(ids)) != 64 or len(updates) != 2048
            or set(rows) != set(LABELS) or selection['selected_ids'] != ids):
        raise ValueError('fixed TRAIN inventory changed')
    if any([row['case_id'] for row in rows[label]] != ids for label in LABELS):
        raise ValueError('paired TRAIN case order changed')
    paired = []
    for index, record in enumerate(records):
        step = record['original_step']
        if type(step) is not int or not 1 <= step <= 2048:
            raise ValueError('original step changed')
        original = updates[step - 1]
        if original['step'] != step or original['case_id'] != record['case_id']:
            raise ValueError('historical case/step crosslink changed')
        original_kl = finite(original['kl_native_to_mapped'])
        for label in LABELS:
            row = rows[label][index]
            if (row['scope'] != 'training_replay' or row['selection'] != record
                    or row['article_sha256'] != record['article_sha256']
                    or row['bucket'] != record['prefix_bucket']
                    or row['original_encounter']['original_step'] != step
                    or row['original_encounter']['kl_native_to_mapped'] != original_kl
                    or any(row.get(key) is not value for key, value in FLAGS.items())):
                raise ValueError('TRAIN provenance changed')
        endpoint_kl = finite(rows['endpoint'][index]['arms']['mapped_correct_source']['kl'])
        paired.append({**record, 'original_preupdate_kl': original_kl,
                       'endpoint_kl': endpoint_kl,
                       'endpoint_minus_original_preupdate_kl': endpoint_kl - original_kl})

    def group(items: list[dict[str, Any]], count: int) -> dict[str, Any]:
        if len(items) != count:
            raise ValueError('fixed order-quartile denominator changed')
        deltas = [item['endpoint_minus_original_preupdate_kl'] for item in items]
        return {'cases': count,
                'mean_original_preupdate_kl': fmean(item['original_preupdate_kl'] for item in items),
                'mean_endpoint_kl': fmean(item['endpoint_kl'] for item in items),
                'mean_endpoint_minus_original_preupdate_kl': fmean(deltas),
                'endpoint_kl_lower_than_encounter': sum(value < 0 for value in deltas),
                'endpoint_kl_equal_to_encounter': sum(value == 0 for value in deltas),
                'endpoint_kl_higher_than_encounter': sum(value > 0 for value in deltas),
                'endpoint_kl_at_least_7': sum(item['endpoint_kl'] >= 7 for item in items)}

    relative = frozen_comparator().summarize(rows)
    # Only reuse gate arithmetic: the DEV comparator's generalization label does
    # not describe this TRAIN cohort and must not leak into its report.
    return {'classification': 'TRAIN_REPLAY_COMPLETE_UNQUALIFIED',
            'relative_training_diagnostics': {
                'buckets': relative['buckets'], 'relative_gates': relative['relative_gates'],
                'absolute_references_descriptive_only': True},
            'encounter_comparison': {
                'by_bucket': {bucket: group([p for p in paired if p['prefix_bucket'] == bucket], 32)
                              for bucket in BUCKETS},
                'by_bucket_and_order_quartile': {
                    bucket: {str(q): group([p for p in paired if p['prefix_bucket'] == bucket
                                            and p['order_quartile'] == q], 8)
                             for q in range(1, 5)} for bucket in BUCKETS},
                'cases': paired, 'descriptive_only': True,
                'causal_forgetting_or_interference_inference_allowed': False},
            **FLAGS}


def evaluate() -> dict[str, Any]:
    acceptance_path = ROOT / 'replay-independent-acceptance-v1.json'
    config_path = ROOT / 'protocol-h100-v1.json'
    result_path = ROOT / 'retrieved-replay-v1/run-v1/result.json'
    physical_path = ROOT / 'replay-physical-closure-v1.json'
    acceptance, config, result, physical = map(read, (acceptance_path, config_path, result_path, physical_path))
    config_sha = binding(config_path)['sha256']
    if (acceptance.get('schema') != 'olmo-granite-train-replay-independent-acceptance/v1'
            or acceptance.get('verdict') != 'ACCEPT_VALID_TRAIN_REPLAY'
            or acceptance.get('approved') is not True
            or acceptance.get('config_sha256') != config_sha
            or not same_content(acceptance.get('result', {}), binding(result_path))
            or not same_content(acceptance.get('physical_closure', {}), binding(physical_path))
            or result.get('schema') != 'olmo-granite-train-replay-result/v1'
            or result.get('config_sha256') != config_sha
            or result.get('replay_rows') != 128 or result.get('replay_cases') != 64
            or result.get('training_performed') is not False
            or result.get('train_replay_performed') is not True
            or result.get('dev_evaluation_performed') is not False
            or result.get('classification') != 'TRAIN_REPLAY_COMPLETE_UNQUALIFIED'
            or physical.get('schema') != 'olmo-granite-train-replay-physical-closure/v1'
            or physical.get('verdict') != 'PASS_TRAIN_REPLAY_PHYSICAL_CLOSURE'
            or not same_content(physical.get('result', {}), binding(result_path))
            or physical.get('config', {}).get('sha256') != config_sha
            or physical.get('prehash_metadata_validated') is not True
            or physical.get('new_native_reference_files_rehashed') != 64
            or physical.get('source_files_statted') != 64
            or physical.get('checkpoint_files_statted') != 3
            or physical.get('historical_source_files_rehashed') != 0
            or physical.get('historical_checkpoint_files_rehashed') != 0
            or physical.get('strict_zero_cleanup') is not True):
        raise ValueError('TRAIN replay execution has not been independently accepted')
    for record in (acceptance, result, physical):
        if any(record.get(key) is not value for key, value in FLAGS.items()):
            raise ValueError('nonqualifying replay flags changed')
    selection_path = ROOT / 'data-freeze-v1/selection-v1.json'
    updates_path = ROUTE / 'training-admission-retry-v1/retrieved-training-v1/run-v1/training/updates.jsonl'
    for key, path in (('selection', selection_path), ('training_updates', updates_path)):
        if not same_content(config[key], binding(path)) or result[key] != config[key]:
            raise ValueError('frozen TRAIN evidence changed: ' + key)
    selection = read(selection_path)
    rows, evidence = {}, {}
    for label in LABELS:
        relative = f'run-v1/replay/{label}-measurements.jsonl'
        path = ROOT / 'retrieved-replay-v1' / relative
        actual = binding(path)
        if (not same_content(physical['files'][relative], actual)
                or not same_content(result['replays'][label]['measurements'], actual)):
            raise ValueError('accepted measurements changed: ' + label)
        rows[label] = [json.loads(line) for line in path.read_text().splitlines()]
        evidence[label] = actual
    updates = [json.loads(line) for line in updates_path.read_text().splitlines()]
    return {'schema': 'olmo-granite-train-replay-comparison/v1',
            **descriptive_summary(rows, selection, updates),
            'comparator': binding(ROUTE / 'compare_route.py'),
            'config': binding(config_path), 'selection': binding(selection_path),
            'training_updates': binding(updates_path), 'execution_acceptance': binding(acceptance_path),
            'physical_closure': binding(physical_path), 'result': binding(result_path),
            'measurements': evidence,
            'scope': '64 fixed TRAIN cases; diagnostic only; no causal retention or route-quality certification.'}


if __name__ == '__main__':
    destination = ROOT / 'comparison-v1.json'
    if destination.exists():
        raise FileExistsError('preserve the original TRAIN replay result')
    result = evaluate()
    with destination.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'classification': result['classification'], 'file': str(destination), **FLAGS}))
