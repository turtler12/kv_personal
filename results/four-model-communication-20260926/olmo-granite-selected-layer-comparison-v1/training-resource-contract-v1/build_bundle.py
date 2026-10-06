"""Freeze a training-only package after accepted map-specific initialization."""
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
INIT = STUDY / 'initialization-trace-retry-v1'
REMOTE_ROOT = Path('/home/ubuntu/model-mesh-20260926/olmo-granite-selected-layer-comparison-v1/training-resource-contract-v1')
REMOTE = REMOTE_ROOT / 'code-v1'
FLAGS = {k: False for k in ('quality_certified', 'qualification_allowed', 'route_qualified', 'promotion_allowed', 'winner_selected')}
FILES = ('training_phase.py', 'launch_training.py', 'collect_training.py', 'operate.py', 'build_bundle.py')


def bind(path: Path, destination: Path | None = None) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or path.suffix not in {'.py', '.json', '.md'}:
        raise ValueError('regular metadata/code file required')
    raw = path.read_bytes()
    return {'path': str(destination or path.resolve()), 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def same(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return all(left.get(k) == right.get(k) for k in ('bytes', 'sha256'))


def read(path: Path) -> dict[str, Any]:
    bind(path)
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError('object required')
    return value


def write(path: Path, value: Any) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def flags(record: Mapping[str, Any]) -> None:
    if any(record.get(k) is not v for k, v in FLAGS.items()):
        raise ValueError('nonqualifying flags changed')


def inputs() -> dict[str, Any]:
    prospective = read(STUDY / 'prospective-inputs-v1.json')
    approval = read(STUDY / 'prospective-plan-review-v1.json')
    if (approval.get('approved') is not True
            or approval.get('verdict') != 'APPROVE_FIXED_SELECTED_LAYER_STUDY_PLAN'
            or not same(approval['plan'], bind(STUDY / 'PLAN.md'))
            or not same(approval['prospective_inputs'], bind(STUDY / 'prospective-inputs-v1.json'))):
        raise ValueError('prospective plan approval changed')
    flags(approval)
    original_binding = prospective['local_evidence_bindings']['original_training_protocol']
    original_path = (STUDY / original_binding['path']).resolve()
    if not same(original_binding, bind(original_path)):
        raise ValueError('accepted original training protocol changed')
    init_acceptance = read(INIT / 'initialization-independent-acceptance-v1.json')
    result_path = INIT / 'retrieved-initialization-v1/run-v1/result.json'
    closure_path = INIT / 'initialization-physical-closure-v1.json'
    if (init_acceptance.get('schema') != 'olmo-granite-selected-layer-initialization-independent-acceptance/v1'
            or init_acceptance.get('verdict') != 'ACCEPT_VALID_MAP_SPECIFIC_INITIALIZATION'
            or init_acceptance.get('approved') is not True
            or not same(init_acceptance['result'], bind(result_path))
            or not same(init_acceptance['physical_closure'], bind(closure_path))):
        raise ValueError('initialization not independently accepted')
    flags(init_acceptance)
    result = read(result_path)
    closure = read(closure_path)
    init_config = read(INIT / 'protocol-h100-v1.json')
    if (result.get('config_sha256') != bind(INIT / 'protocol-h100-v1.json')['sha256']
            or closure.get('strict_zero_cleanup') is not True
            or closure.get('new_checkpoint_files_hashed') != 2
            or closure.get('historical_tensor_files_rehashed') != 0):
        raise ValueError('initializer physical evidence changed')
    flags(result)
    flags(closure)
    metadata = {}
    for key in ('initialized_checkpoint', 'seeded_control'):
        record = result[key]
        relative = Path(record['path']).relative_to(Path(init_config['output_root']))
        path = INIT / 'retrieved-initialization-v1' / relative
        if not same(record, bind(path)):
            raise ValueError('initializer metadata changed: ' + key)
        metadata[key] = read(path)
    review = read(ROOT / 'code-review-v1.json')
    if (review.get('schema') != 'olmo-granite-selected-layer-training-code-review/v1'
            or review.get('verdict') != 'APPROVE_FIXED_SELECTED_LAYER_TRAINING_CODE'
            or review.get('approved') is not True or set(review.get('files', {})) != set(FILES)):
        raise ValueError('exact independent code review absent')
    flags(review)
    for name in FILES:
        if not same(review['files'][name], bind(ROOT / name)):
            raise ValueError('code changed after review: ' + name)
    return {'train': read(original_path), 'init_config': init_config,
            'init_result': result, 'metadata': metadata}


def protocol(resolved: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Path]]:
    train, initial = resolved['train'], resolved['init_config']
    result, metadata = resolved['init_result'], resolved['metadata']
    files = {name: ROOT / name for name in FILES[:3]}
    files.update({
        'initialization-independent-acceptance-v1.json': INIT / 'initialization-independent-acceptance-v1.json',
        'initialization-physical-closure-v1.json': INIT / 'initialization-physical-closure-v1.json',
        'initialized-adapter-manifest.json': ROOT / 'initialized-adapter-manifest.json',
        'code-review-v1.json': ROOT / 'code-review-v1.json',
    })

    def staged(name: str) -> dict[str, Any]:
        return bind(files[name], REMOTE / name)

    report_record = result['report']
    report_relative = Path(report_record['path']).relative_to(Path(initial['output_root']))
    report_path = INIT / 'retrieved-initialization-v1' / report_relative
    if not same(report_record, bind(report_path)):
        raise ValueError('initialization report changed')
    report = read(report_path)
    helpers = dict(train['helpers'])
    helpers['selected_layer_training'] = initial['helpers']['selected_layer_training']
    return {
        'schema': 'olmo-granite-selected-layer-training-config/v1', 'worker_id': 'h100', 'seed': 2026100222,
        'helpers': helpers,
        **{key: train[key] for key in ('data', 'data_readiness', 'capture_acceptance', 'capture_result',
                                     'capture_physical_closure', 'source_manifest', 'models', 'dimensions',
                                     'training', 'tensor_budget', 'manifest', 'cuda', 'lock')},
        **{key: initial[key] for key in ('plan', 'plan_approval', 'prospective_inputs',
                                       'fresh_dev_acceptance', 'fresh_dev_cases')},
        'initialization_acceptance': staged('initialization-independent-acceptance-v1.json'),
        'initialization_result': bind(INIT / 'retrieved-initialization-v1/run-v1/result.json', Path(initial['output_root']) / 'run-v1/result.json'),
        'initialization_physical_closure': staged('initialization-physical-closure-v1.json'),
        'initialized_checkpoint': metadata['initialized_checkpoint']['checkpoint'],
        'initialized_checkpoint_metadata': result['initialized_checkpoint'],
        'initialized_adapter_manifest': staged('initialized-adapter-manifest.json'),
        'seeded_control_checkpoint': metadata['seeded_control']['checkpoint'],
        'seeded_control_metadata': result['seeded_control'],
        'seeded_control_proof': report['seeded_control_proof'],
        'primary_mapping': report['mapping'],
        'code': {'driver': staged('training_phase.py'), 'launcher': staged('launch_training.py')},
        'output_root': str(REMOTE_ROOT / 'attempt-v1'), 'timeout_seconds': 3600,
        'inner_timeout_seconds': 3480, 'flags': FLAGS,
    }, files


def build() -> dict[str, Any]:
    for name in ('protocol-h100-v1.json', 'upload-v1', 'upload-manifest-v1.json', 'code-config-data-v1.tar.gz'):
        if (ROOT / name).exists():
            raise FileExistsError(name)
    resolved = inputs()
    write(ROOT / 'initialized-adapter-manifest.json', resolved['metadata']['initialized_checkpoint']['adapter_manifest'])
    config, files = protocol(resolved)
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
            'archive': {'bytes': (ROOT / 'code-config-data-v1.tar.gz').stat().st_size,
                        'sha256': hashlib.sha256((ROOT / 'code-config-data-v1.tar.gz').read_bytes()).hexdigest()},
            'files': len(files), **FLAGS}


if __name__ == '__main__':
    print(json.dumps(build(), sort_keys=True))
