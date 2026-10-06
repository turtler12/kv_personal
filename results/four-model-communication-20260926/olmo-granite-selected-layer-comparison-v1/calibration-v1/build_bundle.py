"""Freeze the reviewed TRAIN-only layer-calibration metadata/code package."""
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
REMOTE_ROOT = Path('/home/ubuntu/model-mesh-20260926/olmo-granite-selected-layer-comparison-v1/calibration-v1')
REMOTE = REMOTE_ROOT / 'code-v1'
FLAGS = {k: False for k in ('quality_certified', 'qualification_allowed', 'route_qualified', 'promotion_allowed', 'winner_selected')}
FILES = ('calibrate_layers.py', 'launch_calibration.py', 'collect_calibration.py', 'operate.py', 'build_bundle.py')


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
    approval = read(STUDY / 'prospective-plan-review-v1.json')
    if (approval.get('verdict') != 'APPROVE_FIXED_SELECTED_LAYER_STUDY_PLAN'
            or approval.get('approved') is not True
            or not same(approval['plan'], bind(STUDY / 'PLAN.md'))
            or not same(approval['prospective_inputs'], bind(STUDY / 'prospective-inputs-v1.json'))):
        raise ValueError('prospective plan approval changed')
    flags(approval)
    prospective = read(STUDY / 'prospective-inputs-v1.json')
    evidence = prospective['local_evidence_bindings']
    accepted: dict[str, Path] = {}
    for key in ('original_training_protocol', 'original_training_physical_closure', 'original_training_acceptance', 'original_training_result', 'position_selector_code'):
        record = evidence[key]
        path = (STUDY / record['path']).resolve()
        if not same(record, bind(path)):
            raise ValueError('accepted input changed: ' + key)
        accepted[key] = path
    if bind(RESULTS / 'layer-correspondence-audit-v2/layer_metrics.py')['sha256'] != 'd7523c1aaa72b676fc5881a3ee486c81cd7555484064c3d5e0b495233e99b972':
        raise ValueError('accepted layer algorithm changed')
    train = read(accepted['original_training_protocol'])
    acceptance = read(accepted['original_training_acceptance'])
    if (acceptance.get('approved') is not True
            or not same(acceptance['result'], bind(accepted['original_training_result']))
            or not same(acceptance['physical_closure'], bind(accepted['original_training_physical_closure']))):
        raise ValueError('original training not accepted')
    flags(acceptance)
    data = read(STUDY / 'calibration-data-v1.json')
    data_review = read(STUDY / 'calibration-data-review-v1.json')
    if (data_review.get('schema') != 'olmo-granite-selected-layer-calibration-data-review/v1'
            or data_review.get('verdict') != 'ACCEPT_FROZEN_TRAIN_ONLY_CALIBRATION_DATA'
            or data_review.get('approved') is not True
            or not same(data_review['data'], bind(STUDY / 'calibration-data-v1.json'))
            or not same(data_review['plan'], bind(STUDY / 'PLAN.md'))
            or not same(data_review['preparer'], bind(STUDY / 'prepare_calibration.py'))):
        raise ValueError('calibration data not independently accepted')
    flags(data_review)
    flags(data)
    for name, local in (('plan', STUDY / 'PLAN.md'), ('prospective_inputs', STUDY / 'prospective-inputs-v1.json'), ('prospective_approval', STUDY / 'prospective-plan-review-v1.json'), ('preparer', STUDY / 'prepare_calibration.py'), ('training_physical_closure', accepted['original_training_physical_closure'])):
        if not same(data['bindings'][name], bind(local)):
            raise ValueError('calibration binding changed: ' + name)
    if not same(data['bindings']['cases'], train['data']) or not same(data['bindings']['source_manifest'], train['source_manifest']):
        raise ValueError('calibration historical inputs changed')
    review = read(ROOT / 'code-review-v1.json')
    if (review.get('schema') != 'olmo-granite-selected-layer-calibration-code-review/v1'
            or review.get('verdict') != 'APPROVE_TRAIN_ONLY_LAYER_CALIBRATION_CODE'
            or review.get('approved') is not True or set(review.get('files', {})) != set(FILES)):
        raise ValueError('exact independent code review absent')
    flags(review)
    for name in FILES:
        if not same(review['files'][name], bind(ROOT / name)):
            raise ValueError('code changed after review: ' + name)
    return {'train': train, 'accepted': accepted}


def protocol(resolved: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Path]]:
    train, accepted = resolved['train'], resolved['accepted']
    files = {name: ROOT / name for name in FILES[:3]}
    files.update({
        'PLAN.md': STUDY / 'PLAN.md', 'prospective-inputs-v1.json': STUDY / 'prospective-inputs-v1.json',
        'prospective-plan-review-v1.json': STUDY / 'prospective-plan-review-v1.json',
        'prepare_calibration.py': STUDY / 'prepare_calibration.py',
        'calibration-data-v1.json': STUDY / 'calibration-data-v1.json',
        'calibration-data-review-v1.json': STUDY / 'calibration-data-review-v1.json',
        'training-physical-closure-v1.json': accepted['original_training_physical_closure'],
        'layer_metrics.py': RESULTS / 'layer-correspondence-audit-v2/layer_metrics.py',
        'prepare_audit.py': accepted['position_selector_code'], 'code-review-v1.json': ROOT / 'code-review-v1.json',
    })
    def staged(name: str) -> dict[str, Any]:
        return bind(files[name], REMOTE / name)
    helpers = {name: train['helpers'][name] for name in ('roster_runtime', 'resource_guard', 'mesh_architectures', 'mesh_rendering', 'transfer_runtime', 'selected_layer_training', 'fit_probe')}
    helpers.update({name: staged(name + '.py') for name in ('layer_metrics', 'prepare_audit')})
    accepted_model = read(accepted['original_training_result'])['model_before']
    return {
        'schema': 'olmo-granite-selected-layer-calibration-config/v1', 'worker_id': 'h100', 'seed': 2026100304,
        'helpers': helpers, 'code': {key: staged(name) for key, name in zip(('driver', 'launcher', 'collector'), FILES[:3], strict=True)},
        'calibration_data': staged('calibration-data-v1.json'), 'cases': train['data'], 'source_manifest': train['source_manifest'],
        'training_physical_closure': staged('training-physical-closure-v1.json'), 'manifest': train['manifest'],
        'plan': staged('PLAN.md'), 'prospective_inputs': staged('prospective-inputs-v1.json'),
        'prospective_approval': staged('prospective-plan-review-v1.json'), 'preparer': staged('prepare_calibration.py'),
        'target_snapshot': '/home/ubuntu/model-mesh-20260926/models/models--ibm-granite--granite-3.3-8b-instruct/snapshots/51dd4bc2ade4059a6bd87649d68aa11e4fb2529b',
        'accepted_target_model_manifest': accepted_model,
        'algorithm': {'fit_documents': 32, 'selection_documents': 32, 'outer_documents': 64, 'samples_per_document': 8,
                      'regular_positions': 128, 'position_indices': [7, 23, 39, 55, 71, 87, 103, 119], 'ridge_fraction': 0.01,
                      'mapping': 'monotone_maximum_sum', 'forced_endpoints': False, 'tie_break': 'lowest_source_index',
                      'selection_normalization': 'fit32_only', 'outer_refit_normalization': 'fit_plus_selection64_only'},
        'cuda': train['cuda'], 'lock': train['lock'], 'output_root': str(REMOTE_ROOT / 'attempt-v1'),
        'timeout_seconds': 1800, 'inner_timeout_seconds': 1680,
        'tensor_budget': {'metadata_max_bytes': 256 << 20, 'disk_reserve_bytes': 30 << 30, 'tensor_files_created': 0}, 'flags': FLAGS,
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
