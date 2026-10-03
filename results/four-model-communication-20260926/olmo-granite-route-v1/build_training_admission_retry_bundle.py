"""Prepare a training-only payload after accepted capture and code review exist.

This builder never uploads tensors, launches a job, or substitutes the fit endpoint.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any

STUDY = Path(__file__).resolve().parent
ROOT = STUDY / 'training-admission-retry-v1'
REMOTE_ROOT = Path('/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/training-admission-retry-v1')
REMOTE = REMOTE_ROOT / 'code-v1'
FIT = STUDY.parent / 'olmo-granite-adapter-fit-v1'
FIT_REMOTE = Path('/home/ubuntu/model-mesh-20260926/olmo-granite-adapter-fit-v1')
FIT_CONFIG_SHA = '6b7f792c2fa902d7f539c67490f8480ae6bfd111e384b91b31a93f6eab260230'
CAPTURE_CONFIG_SHA = '6cd841502494ef140868dcb21915e4cb25fc296606b048359569e40dee27a921'
FLAGS = {key: False for key in ('quality_certified', 'qualification_allowed',
                              'route_qualified', 'promotion_allowed', 'winner_selected')}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(local: Path, remote: Path) -> dict[str, Any]:
    if local.is_symlink() or not local.is_file():
        raise ValueError('not a regular nonsymlink file: ' + str(local))
    return {'path': str(remote), 'bytes': local.stat().st_size, 'sha256': digest(local)}


def write(path: Path, value: Any) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def same_content(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return left.get('bytes') == right.get('bytes') and left.get('sha256') == right.get('sha256')


def inputs() -> dict[str, Any]:
    """Resolve accepted physical evidence without loading any tensor file."""
    capture_path = STUDY / 'protocol-h100-v1.json'
    fit_path = FIT / 'protocol-h100-v1.json'
    if digest(capture_path) != CAPTURE_CONFIG_SHA or digest(fit_path) != FIT_CONFIG_SHA:
        raise ValueError('accepted prerequisite configuration changed')
    capture = json.loads(capture_path.read_text())
    fit = json.loads(fit_path.read_text())
    acceptance_path = STUDY / 'capture-independent-acceptance-v1.json'
    acceptance = json.loads(acceptance_path.read_text())
    result_path = STUDY / 'retrieved-capture-v1/run-v1/result.json'
    result = json.loads(result_path.read_text())
    physical_path = STUDY / 'capture-physical-closure-v1.json'
    physical = json.loads(physical_path.read_text())
    if (acceptance.get('schema') != 'olmo-granite-route-source-capture-independent-acceptance/v1'
            or acceptance.get('verdict') != 'ACCEPT_VALID_SOURCE_CAPTURE_PHASE'
            or acceptance.get('approved') is not True
            or acceptance.get('config_sha256') != CAPTURE_CONFIG_SHA
            or not same_content(acceptance.get('result', {}), binding(result_path, result_path))
            or not same_content(acceptance.get('physical_closure', {}), binding(physical_path, physical_path))
            or physical.get('verdict') != 'PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE'
            or result.get('config_sha256') != CAPTURE_CONFIG_SHA):
        raise ValueError('capture phase lacks independent accepted physical closure')
    for record in (acceptance, physical, result):
        if any(record.get(key) is not expected for key, expected in FLAGS.items()):
            raise ValueError('prerequisite quality flags changed')
    review_path = ROOT / 'training-code-review-v2.json'
    review = json.loads(review_path.read_text())
    if (review.get('schema') != 'olmo-granite-route-training-code-review/v1'
            or review.get('verdict') != 'APPROVE_FIXED_TRAINING_CODE'
            or review.get('approved') is not True
            or any(review.get(key) is not value for key, value in FLAGS.items())):
        raise ValueError('training code review is not approved')
    for label, name in (('driver', 'train_phase_admission_retry.py'), ('launcher', 'launch_training_admission_retry.py'),
                        ('collector', 'collect_training_admission_retry.py'), ('operator', 'operate_training_admission_retry.py')):
        if not same_content(review.get(label, {}), binding(STUDY / name, STUDY / name)):
            raise ValueError('training code changed after review: ' + name)
    metadata_path = FIT / 'retrieved-v4/run-v1/training/adapter-initialized-start.json'
    metadata = json.loads(metadata_path.read_text())
    fit_physical = json.loads((STUDY / 'fit-physical-closure-v1.json').read_text())
    accepted_metadata = fit_physical['files']['run-v1/training/adapter-initialized-start.json']
    if (metadata.get('label') != 'initialized-start' or metadata.get('step') != 0
            or not same_content(accepted_metadata, binding(metadata_path, metadata_path))
            or fit_physical['tensor_bindings'].get(metadata['checkpoint']['path']) != metadata['checkpoint']):
        raise ValueError('initialized-start metadata lacks accepted physical binding')
    return {'capture': capture, 'fit': fit, 'capture_result': result,
            'capture_acceptance_path': acceptance_path, 'capture_physical_path': physical_path,
            'capture_result_path': result_path, 'metadata': metadata, 'metadata_path': metadata_path,
            'review_path': review_path}


def protocol(resolved: dict[str, Any]) -> dict[str, Any]:
    capture, fit = resolved['capture'], resolved['fit']
    capture_run = Path(capture['output_root']) / 'run-v1'
    source_local = STUDY / 'retrieved-capture-v1/run-v1/source/combined-manifest.json'
    source = binding(source_local, capture_run / 'source/combined-manifest.json')
    if source != resolved['capture_result']['combined_manifest']:
        raise ValueError('accepted source manifest changed')
    helper_names = ('resource_guard', 'roster_runtime', 'mesh_adapter', 'mesh_architectures',
                    'mesh_rendering', 'continuation_scoring', 'transfer_runtime',
                    'selected_layer_training', 'objective_switch', 'train_core')
    helpers = {name: fit['helpers'][name] for name in helper_names}
    helpers['fit_probe'] = fit['code']['driver']
    fit_result = json.loads((FIT / 'retrieved-v4/run-v1/result.json').read_text())
    initialization_path = FIT / 'retrieved-v4/run-v1/initialization/report.json'
    initialization = json.loads(initialization_path.read_text())
    if not same_content(fit_result['initialization'], binding(initialization_path, initialization_path)):
        raise ValueError('accepted initialization report changed')
    return {
        'schema': 'olmo-granite-route-training-config/v1', 'worker_id': 'h100', 'seed': 2026100222,
        'helpers': helpers, 'data': capture['data'], 'data_readiness': capture['data_readiness'],
        'capture_acceptance': binding(resolved['capture_acceptance_path'], REMOTE / 'capture-independent-acceptance-v1.json'),
        'capture_physical_closure': binding(resolved['capture_physical_path'], REMOTE / 'capture-physical-closure-v1.json'),
        'capture_result': binding(resolved['capture_result_path'], capture_run / 'result.json'),
        'source_manifest': source,
        'fit_acceptance': capture['fit_acceptance'], 'fit_result': capture['fit_result'],
        'fit_physical_closure': capture['fit_physical_closure'],
        'initialization_report': fit_result['initialization'],
        'seeded_control_proof': initialization['seeded_control_proof'],
        'initialized_checkpoint': resolved['metadata']['checkpoint'],
        'initialized_checkpoint_metadata': binding(resolved['metadata_path'], FIT_REMOTE / 'attempt-v1/run-v1/training/adapter-initialized-start.json'),
        'initialized_adapter_manifest': binding(ROOT / 'initialized-adapter-manifest.json', REMOTE / 'initialized-adapter-manifest.json'),
        'manifest': capture['manifest'], 'plan': capture['plan'], 'plan_approval': capture['plan_approval'],
        'code': {'driver': binding(STUDY / 'train_phase_admission_retry.py', REMOTE / 'train_phase.py'),
                 'launcher': binding(STUDY / 'launch_training_admission_retry.py', REMOTE / 'launch_training.py')},
        'cuda': capture['cuda'], 'lock': capture['lock'],
        'output_root': str(REMOTE_ROOT / 'attempt-v1'), 'timeout_seconds': 5400, 'inner_timeout_seconds': 5280,
        'models': {
            'source': {key: fit['models']['source'][key] for key in ('identity', 'load_dtype', 'execution_dtype')},
            'target': {key: fit['models']['target'][key] for key in ('identity', 'artifact_manifest_sha256', 'load_dtype', 'execution_dtype')},
        },
        'dimensions': fit['dimensions'],
        'training': {'updates': 2048, 'epochs': 1, 'cases': 2048, 'objective': 'pure_kl', 'scored_tokens': 64},
        'tensor_budget': {'endpoint_bytes_maximum': 1 << 30, 'disk_reserve_bytes': 30 << 30},
        'flags': FLAGS,
    }


def build() -> dict[str, Any]:
    if any((ROOT / name).exists() for name in ('upload-v1', 'protocol-h100-v1.json', 'code-config-data-v1.tar.gz')):
        raise FileExistsError('training payload already exists')
    resolved = inputs()
    derived = ROOT / 'initialized-adapter-manifest.json'
    if derived.exists():
        if json.loads(derived.read_text()) != resolved['metadata']['adapter_manifest']:
            raise ValueError('derived initialized adapter manifest changed')
    else:
        write(derived, resolved['metadata']['adapter_manifest'])
    config = protocol(resolved)
    config_path = ROOT / 'protocol-h100-v1.json'
    write(config_path, config)
    sources = [STUDY / 'train_phase_admission_retry.py', STUDY / 'launch_training_admission_retry.py', config_path,
               resolved['capture_acceptance_path'], resolved['capture_physical_path'],
               derived, resolved['review_path']]
    stage = ROOT / 'upload-v1'
    stage.mkdir(exist_ok=False)
    names = {'train_phase_admission_retry.py': 'train_phase.py',
             'launch_training_admission_retry.py': 'launch_training.py'}

    def staged_name(path: Path) -> str:
        return names.get(path.name, path.name)

    for path in sources:
        shutil.copyfile(path, stage / staged_name(path))
    files = {staged_name(path):
             binding(stage / staged_name(path), REMOTE / staged_name(path))
             for path in sources}
    manifest = {'schema': 'selected-layer-upload/v1', 'remote_directory': str(REMOTE),
                'contains_tensors': False, 'files': files}
    write(ROOT / 'upload-manifest-v1.json', manifest)
    archive = ROOT / 'code-config-data-v1.tar.gz'
    with archive.open('xb') as file, gzip.GzipFile(fileobj=file, mode='wb', mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w|') as tar:
            for name in files:
                info = tar.gettarinfo(str(stage / name), arcname=name)
                info.mtime = info.uid = info.gid = 0
                info.uname = info.gname = ''
                with (stage / name).open('rb') as stream:
                    tar.addfile(info, stream)
    return {'config': binding(config_path, REMOTE / config_path.name),
            'manifest': binding(ROOT / 'upload-manifest-v1.json', REMOTE_ROOT / 'upload-manifest-v1.json'),
            'archive': binding(archive, REMOTE_ROOT / archive.name)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.parse_args()
    print(json.dumps(build(), indent=2, sort_keys=True))
