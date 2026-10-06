"""Apply frozen route gates only to independently accepted evaluation evidence."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

STUDY = Path(__file__).resolve().parent
ROOT = STUDY / 'evaluation-manifest-device-retry-v1'
COMPARATOR_SHA = '248f9f70f8ecc699d7f8875124ea862a67d60855d5da1d1aff4710df33cdc85c'
FLAGS = {key: False for key in ('quality_certified', 'qualification_allowed',
                              'route_qualified', 'promotion_allowed', 'winner_selected')}
LABELS = ('initialized_start', 'endpoint')


def binding(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError('evidence must be a regular nonsymlink file')
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def same_content(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return left.get('bytes') == right.get('bytes') and left.get('sha256') == right.get('sha256')


def read(path: Path) -> Any:
    binding(path)
    return json.loads(path.read_text())


def frozen_comparator() -> Any:
    path = STUDY / 'compare_route.py'
    if binding(path)['sha256'] != COMPARATOR_SHA:
        raise ValueError('frozen comparator changed')
    spec = importlib.util.spec_from_file_location('olmo_route_gates', path)
    if spec is None or spec.loader is None:
        raise ValueError('cannot load frozen comparator')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate() -> dict[str, Any]:
    acceptance_path = ROOT / 'evaluation-independent-acceptance-v1.json'
    acceptance = read(acceptance_path)
    config_path = ROOT / 'protocol-h100-v1.json'
    config = read(config_path)
    result_path = ROOT / 'retrieved-evaluation-v1/run-v1/result.json'
    result = read(result_path)
    physical_path = ROOT / 'evaluation-physical-closure-v1.json'
    physical = read(physical_path)
    config_sha = binding(config_path)['sha256']
    if (acceptance.get('schema') != 'olmo-granite-route-evaluation-independent-acceptance/v1'
            or acceptance.get('verdict') != 'ACCEPT_VALID_ROUTE_EVALUATION_PHASE'
            or acceptance.get('approved') is not True
            or acceptance.get('config_sha256') != config_sha
            or not same_content(acceptance.get('result', {}), binding(result_path))
            or not same_content(acceptance.get('physical_closure', {}), binding(physical_path))
            or result.get('schema') != 'olmo-granite-route-evaluation-result/v1'
            or result.get('config_sha256') != config_sha
            or result.get('evaluation_rows') != 128
            or result.get('training_performed') is not False
            or result.get('dev_evaluation_performed') is not True
            or physical.get('schema') != 'olmo-granite-route-evaluation-physical-closure/v1'
            or physical.get('verdict') != 'PASS_ROUTE_EVALUATION_PHYSICAL_CLOSURE'
            or not same_content(physical.get('result', {}), binding(result_path))
            or physical.get('config', {}).get('sha256') != config_sha
            or physical.get('prehash_metadata_validated') is not True
            or physical.get('new_native_reference_files_rehashed') != 64
            or physical.get('source_files_statted') != 64
            or physical.get('checkpoint_files_statted') != 3
            or physical.get('historical_source_files_rehashed') != 0
            or physical.get('historical_checkpoint_files_rehashed') != 0
            or physical.get('strict_zero_cleanup') is not True):
        raise ValueError('evaluation execution/provenance has not been independently accepted')
    for record in (acceptance, result, physical):
        if any(record.get(key) is not value for key, value in FLAGS.items()):
            raise ValueError('nonqualifying evaluation flags changed')
    data_path = STUDY / 'data-v1/cases-v1.json'
    if not same_content(config['data'], binding(data_path)):
        raise ValueError('frozen DEV inventory changed')
    cases = read(data_path)['validation_cases']
    if len(cases) != 64 or len({case['id'] for case in cases}) != 64:
        raise ValueError('expected 64 unique frozen DEV cases')
    rows: dict[str, Any] = {}
    evidence: dict[str, Any] = {}
    for label in LABELS:
        relative = f'run-v1/evaluation/{label}-measurements.jsonl'
        path = ROOT / 'retrieved-evaluation-v1' / relative
        actual = binding(path)
        if (not same_content(physical['files'][relative], actual)
                or not same_content(result['evaluations'][label]['measurements'], actual)):
            raise ValueError('accepted measurements changed: ' + label)
        values = [json.loads(line) for line in path.read_text().splitlines()]
        if len(values) != 64:
            raise ValueError('evaluation row inventory changed')
        for row, case in zip(values, cases, strict=True):
            if (row.get('case_id') != case['id'] or row.get('article_sha256') != case['article_sha256']
                    or row.get('bucket') != case['prefix_bucket']
                    or any(row.get(key) is not value for key, value in FLAGS.items())):
                raise ValueError('frozen case identity or flags changed')
        rows[label] = values
        evidence[label] = actual
    summary = frozen_comparator().summarize(rows)
    return {'schema': 'olmo-granite-route-comparison/v1', **summary,
            'comparator': binding(STUDY / 'compare_route.py'),
            'config': binding(config_path), 'data': binding(data_path),
            'execution_acceptance': binding(acceptance_path), 'physical_closure': binding(physical_path),
            'result': binding(result_path), 'measurements': evidence,
            'scope': 'Fixed 2048-update OLMo2-to-Granite experiment on 64 frozen DEV cases; not full protocol-v2 route certification.',
            **FLAGS}


if __name__ == '__main__':
    destination = ROOT / 'comparison-v1.json'
    if destination.exists():
        raise FileExistsError('comparison already exists; preserve the original result')
    result = evaluate()
    with destination.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'classification': result['classification'], 'file': str(destination), **FLAGS}, sort_keys=True))
