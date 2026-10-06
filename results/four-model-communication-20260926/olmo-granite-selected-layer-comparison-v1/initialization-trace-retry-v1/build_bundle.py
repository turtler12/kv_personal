"""Freeze the reviewed map-specific initialization package; never copy tensors."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
RESULTS = STUDY.parent
REMOTE_ROOT = Path('/home/ubuntu/model-mesh-20260926/olmo-granite-selected-layer-comparison-v1/initialization-trace-retry-v1')
REMOTE = REMOTE_ROOT / 'code-v1'
FLAGS = {k: False for k in ('quality_certified', 'qualification_allowed', 'route_qualified', 'promotion_allowed', 'winner_selected')}
FILES = ('initialize_adapter.py', 'launch_initialization.py', 'collect_initialization.py', 'operate.py', 'build_bundle.py')


def bind(path: Path, destination: Path | None = None) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or path.suffix not in {'.py', '.json', '.md'}:
        raise ValueError('regular metadata/code file required')
    raw = path.read_bytes()
    return {'path': str(destination or path.resolve()), 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def same(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return all(left.get(k) == right.get(k) for k in ('bytes', 'sha256'))


def read(path: Path) -> dict[str, Any]:
    bind(path)
    result = json.loads(path.read_bytes())
    if not isinstance(result, dict):
        raise ValueError('object required')
    return result


def write(path: Path, value: Any) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def flags(record: Mapping[str, Any]) -> None:
    if any(record.get(k) is not v for k, v in FLAGS.items()):
        raise ValueError('nonqualifying flags changed')


def inputs() -> dict[str, Any]:
    failure_path = STUDY / 'initialization-v1/initialization-failure-closure-v1.json'
    failure = read(failure_path)
    if (bind(failure_path)['sha256'] != 'e0031a24b639ca9989435c04ef8634750443d05992c7f97817ba9b95214ea821'
            or failure.get('verdict') != 'FAILED_TRACE_VALIDATION_PRESERVED'
            or failure.get('strict_zero_cleanup') is not True
            or failure.get('new_tensor_files_hashed') != 0
            or failure.get('historical_tensor_files_hashed') != 0):
        raise ValueError('preserved initializer failure changed')
    flags(failure)
    approval = read(STUDY / 'prospective-plan-review-v1.json')
    if (approval.get('verdict') != 'APPROVE_FIXED_SELECTED_LAYER_STUDY_PLAN'
            or approval.get('approved') is not True
            or not same(approval['plan'], bind(STUDY / 'PLAN.md'))
            or not same(approval['prospective_inputs'], bind(STUDY / 'prospective-inputs-v1.json'))):
        raise ValueError('prospective plan approval changed')
    flags(approval)
    calibration = STUDY / 'calibration-v1'
    acceptance = read(calibration / 'calibration-independent-acceptance-v1.json')
    if (acceptance.get('approved') is not True
            or acceptance.get('verdict') != 'ACCEPT_VALID_TRAIN_ONLY_LAYER_CALIBRATION'
            or not same(acceptance['result'], bind(calibration / 'retrieved-calibration-v1/run-v1/result.json'))
            or not same(acceptance['physical_closure'], bind(calibration / 'calibration-physical-closure-v1.json'))):
        raise ValueError('calibration not independently accepted')
    flags(acceptance)
    fresh = read(STUDY / 'fresh-dev-independent-acceptance-v1.json')
    if (fresh.get('schema') != 'olmo-granite-selected-layer-fresh-dev-independent-acceptance/v1'
            or fresh.get('verdict') != 'ACCEPT_FROZEN_FRESH_DEV_COHORT'
            or fresh.get('approved') is not True or fresh.get('final_dev_frozen') is not True
            or fresh.get('cases') != 64):
        raise ValueError('fresh DEV not independently accepted and frozen')
    flags(fresh)
    fresh_path = Path(fresh['candidate']['path'])
    if not same(fresh['candidate'], bind(fresh_path)):
        raise ValueError('fresh DEV cohort changed')
    prerequisites = read(STUDY / 'initialization-source-prerequisites-v1.json')
    if (prerequisites.get('metadata_prerequisites_verified') is not True
            or prerequisites.get('initialization_cases') != 16
            or prerequisites.get('initialization_case_ids_sha256') != '5ee5681611b3b5058a1c50acd8d6b5a6217dc0446776948017bd0866a6dc9b74'):
        raise ValueError('original initializer sources changed')
    flags(prerequisites)
    prospective = read(STUDY / 'prospective-inputs-v1.json')
    evidence = prospective['local_evidence_bindings']
    resolved: dict[str, Path] = {}
    for key in ('original_training_protocol', 'original_training_result'):
        record = evidence[key]
        path = (STUDY / record['path']).resolve()
        if not same(record, bind(path)):
            raise ValueError('accepted training changed: ' + key)
        resolved[key] = path
    review = read(ROOT / 'code-review-v1.json')
    if (review.get('schema') != 'olmo-granite-selected-layer-initialization-code-review/v1'
            or review.get('verdict') != 'APPROVE_MAP_SPECIFIC_INITIALIZATION_CODE'
            or review.get('approved') is not True or set(review.get('files', {})) != set(FILES)):
        raise ValueError('exact independent code review absent')
    flags(review)
    for name in FILES:
        if not same(review['files'][name], bind(ROOT / name)):
            raise ValueError('code changed after review: ' + name)
    return {'train': read(resolved['original_training_protocol']),
            'train_result': read(resolved['original_training_result']), 'fresh_path': fresh_path}


def protocol(resolved: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Path]]:
    train = resolved['train']
    calibration = STUDY / 'calibration-v1'
    files = {name: ROOT / name for name in FILES[:3]}
    files.update({
        'PLAN.md': STUDY / 'PLAN.md', 'prospective-inputs-v1.json': STUDY / 'prospective-inputs-v1.json',
        'prospective-plan-review-v1.json': STUDY / 'prospective-plan-review-v1.json',
        'calibration-independent-acceptance-v1.json': calibration / 'calibration-independent-acceptance-v1.json',
        'calibration-result-v1.json': calibration / 'retrieved-calibration-v1/run-v1/result.json',
        'calibration-physical-closure-v1.json': calibration / 'calibration-physical-closure-v1.json',
        'fresh-dev-independent-acceptance-v1.json': STUDY / 'fresh-dev-independent-acceptance-v1.json',
        'fresh-dev-cases-v1.json': resolved['fresh_path'],
        'initialization-source-prerequisites-v1.json': STUDY / 'initialization-source-prerequisites-v1.json',
        'selected_layer_training.py': STUDY / 'selected_layer_training.py',
        'code-review-v1.json': ROOT / 'code-review-v1.json',
        'previous-failure-closure-v1.json': STUDY / 'initialization-v1/initialization-failure-closure-v1.json',
    })

    def staged(name: str) -> dict[str, Any]:
        return bind(files[name], REMOTE / name)

    helpers = {name: train['helpers'][name] for name in ('roster_runtime', 'resource_guard', 'mesh_architectures', 'mesh_rendering', 'transfer_runtime', 'mesh_adapter', 'fit_probe')}
    helpers['selected_layer_training'] = staged('selected_layer_training.py')
    return {
        'schema': 'olmo-granite-selected-layer-initialization-config/v1', 'worker_id': 'h100', 'seed': 2026100222,
        'previous_failure': staged('previous-failure-closure-v1.json'),
        'helpers': helpers, 'code': {key: staged(name) for key, name in zip(('driver', 'launcher', 'collector'), FILES[:3], strict=True)},
        'plan': staged('PLAN.md'), 'prospective_inputs': staged('prospective-inputs-v1.json'),
        'plan_approval': staged('prospective-plan-review-v1.json'),
        'calibration_acceptance': staged('calibration-independent-acceptance-v1.json'),
        'calibration_result': staged('calibration-result-v1.json'),
        'calibration_physical_closure': staged('calibration-physical-closure-v1.json'),
        'fresh_dev_acceptance': staged('fresh-dev-independent-acceptance-v1.json'),
        'fresh_dev_cases': staged('fresh-dev-cases-v1.json'),
        'source_prerequisites': staged('initialization-source-prerequisites-v1.json'),
        'accepted_target_model_manifest': resolved['train_result']['model_before'],
        'models': train['models'], 'manifest': train['manifest'], 'cases': train['data'],
        'cuda': train['cuda'], 'lock': train['lock'], 'output_root': str(REMOTE_ROOT / 'attempt-v1'),
        'timeout_seconds': 1800, 'inner_timeout_seconds': 1680, 'dimensions': train['dimensions'],
        'initializer': {'arm': 'primary_monotone', 'ridge': 0.01, 'max_tokens': 16384, 'cases': 16,
                        'case_ids_sha256': '5ee5681611b3b5058a1c50acd8d6b5a6217dc0446776948017bd0866a6dc9b74'},
        'flags': FLAGS,
    }, files


def build() -> dict[str, Any]:
    for name in ('protocol-h100-v1.json', 'upload-v1', 'upload-manifest-v1.json', 'code-config-data-v1.tar.gz'):
        if (ROOT / name).exists():
            raise FileExistsError(name)
    config, files = protocol(inputs())
    path = ROOT / 'protocol-h100-v1.json'
    write(path, config)
    files[path.name] = path
    staging = ROOT / 'upload-v1'
    staging.mkdir()
    for name, source in files.items():
        bind(source)
        shutil.copyfile(source, staging / name)
    manifest = {'schema': 'selected-layer-upload/v1', 'remote_directory': str(REMOTE), 'contains_tensors': False,
                'files': {name: bind(staging / name, REMOTE / name) for name in sorted(files)}}
    write(ROOT / 'upload-manifest-v1.json', manifest)
    with (ROOT / 'code-config-data-v1.tar.gz').open('xb') as raw:
        with gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode='w') as archive:
                for name in sorted(files):
                    archive.add(staging / name, arcname=name, recursive=False)
    return {'config': bind(path), 'manifest': bind(ROOT / 'upload-manifest-v1.json'),
            'archive': {'bytes': (ROOT / 'code-config-data-v1.tar.gz').stat().st_size, 'sha256': hashlib.sha256((ROOT / 'code-config-data-v1.tar.gz').read_bytes()).hexdigest()}, 'files': len(files), **FLAGS}


if __name__ == '__main__':
    print(json.dumps(build(), sort_keys=True))
