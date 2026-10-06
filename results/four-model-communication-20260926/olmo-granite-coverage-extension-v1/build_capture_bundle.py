"""Freeze the reviewed coverage capture code/config/data payload, without tensors."""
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
ROOT = STUDY / 'capture-v1'
REMOTE_ROOT = Path('/home/ubuntu/model-mesh-20260926/olmo-granite-coverage-extension-v1/capture-v1')
REMOTE = REMOTE_ROOT / 'code-v1'
FIT = STUDY.parent / 'olmo-granite-adapter-fit-v1'
HELPERS = STUDY.parent / 'phi-granite-selected-layer-comparison-v1/admission-retry-v1/upload-v1'
FIT_CONFIG_SHA = '6b7f792c2fa902d7f539c67490f8480ae6bfd111e384b91b31a93f6eab260230'
HELPER_NAMES = ('roster_runtime', 'resource_guard', 'mesh_architectures',
                'mesh_rendering', 'continuation_scoring', 'transfer_runtime')
INPUTS = {
    'data': 'data-v1/cases-v1.json',
    'data_readiness': 'data-v1/data-readiness-v1.json',
    'data_construction': 'data-v1/data-construction-v1.json',
    'exclusions': 'data-v1/exclusions-v1.json',
    'data_audit': 'data-audit-v1/candidate-selection-audit-v1.json',
    'exposure_closure': 'exposure-closure-v1.json',
    'plan': 'PLAN.md', 'plan_approval': 'prospective-plan-approval-v1.json',
}
SOURCES = (*INPUTS.values(), 'capture_phase.py', 'launch_capture.py')
REVIEWED_FILES = (*SOURCES, 'operate_capture.py', 'collect_capture.py',
                  'build_capture_bundle.py', 'freeze_data.py')
FLAGS = {key: False for key in ('quality_certified', 'qualification_allowed',
                               'route_qualified', 'promotion_allowed', 'winner_selected')}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(path: Path, remote: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError('not a regular nonsymlink file: ' + str(path))
    return {'path': str(remote), 'bytes': path.stat().st_size, 'sha256': digest(path)}


def write(path: Path, value: Any) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def validate_review() -> None:
    review = json.loads((STUDY / 'capture-code-review-v1.json').read_bytes())
    if (review.get('schema') != 'olmo-granite-coverage-extension-capture-code-review/v1'
            or review.get('verdict') != 'APPROVE_SOURCE_CAPTURE_IMPLEMENTATION'
            or review.get('approved') is not True
            or any(review.get(key) is not value for key, value in FLAGS.items())
            or set(review.get('files', {})) != set(REVIEWED_FILES)):
        raise ValueError('exact independent code review missing')
    for name in REVIEWED_FILES:
        observed = binding(STUDY / name, STUDY / name)
        expected = review['files'][name]
        if observed['sha256'] != expected.get('sha256') or observed['bytes'] != expected.get('bytes'):
            raise ValueError('reviewed input changed: ' + name)


def protocol() -> dict[str, Any]:
    validate_review()
    fit_path = FIT / 'protocol-h100-v1.json'
    if digest(fit_path) != FIT_CONFIG_SHA:
        raise ValueError('accepted fit config changed')
    fit = json.loads(fit_path.read_bytes())
    for name in HELPER_NAMES:
        expected = fit['helpers'][name]
        if binding(HELPERS / (name + '.py'), Path(expected['path'])) != expected:
            raise ValueError('installed helper changed: ' + name)
    if binding(HELPERS / 'roster-manifest-v1.json', Path(fit['manifest']['path'])) != fit['manifest']:
        raise ValueError('frozen model roster changed')
    audit = json.loads((STUDY / INPUTS['data_audit']).read_bytes())
    if (audit['source_prefix_tokens_total'] != 830340
            or audit['projected_source_capture_raw_bytes'] != 870674595840):
        raise ValueError('prospective capture size changed')
    inputs = {name: binding(STUDY / local, REMOTE / Path(local).name)
              for name, local in INPUTS.items()}
    return {
        'schema': 'olmo-granite-coverage-extension-source-capture-config/v1',
        'worker_id': 'h100', 'seed': 2026100222,
        'helpers': {name: fit['helpers'][name] for name in HELPER_NAMES},
        **inputs, 'manifest': fit['manifest'],
        'code': {'driver': binding(STUDY / 'capture_phase.py', REMOTE / 'capture_phase.py'),
                 'launcher': binding(STUDY / 'launch_capture.py', REMOTE / 'launch_capture.py')},
        'cuda': fit['cuda'], 'lock': fit['lock'],
        'output_root': str(REMOTE_ROOT / 'attempt-v1'),
        'timeout_seconds': 7200, 'inner_timeout_seconds': 7080,
        'model': fit['models']['source'],
        'capture': {'total_cases': 2112, 'training_cases': 2048, 'dev_cases': 64,
                    'reused_cases': 0, 'new_cases': 2112,
                    'content_dtype': 'float32', 'source_only': True, 'scored_tokens': 64,
                    'total_source_tokens': 830340, 'total_raw_bytes': 870674595840,
                    'new_source_tokens': 830340, 'new_raw_bytes': 870674595840,
                    'dev_prefix_preprocessing_allowed': True,
                    'dev_continuation_or_target_forward_allowed': False,
                    'recipient_forward_allowed': False},
        'tensor_budget': {'new_files': 2112, 'new_bytes_maximum': 1 << 40,
                          'disk_reserve_bytes': 30 << 30},
        'flags': FLAGS,
    }


def build() -> dict[str, Any]:
    if (ROOT / 'upload-v1').exists():
        raise FileExistsError('immutable bundle already exists')
    config = protocol()
    ROOT.mkdir(exist_ok=True)
    path = ROOT / 'protocol-h100-v1.json'
    write(path, config)
    stage = ROOT / 'upload-v1'
    stage.mkdir(exist_ok=False)
    names = [Path(name).name for name in SOURCES] + [path.name]
    if len(names) != len(set(names)):
        raise ValueError('flat payload filename collision')
    for source in SOURCES:
        shutil.copyfile(STUDY / source, stage / Path(source).name)
    shutil.copyfile(path, stage / path.name)
    manifest = {'schema': 'selected-layer-upload/v1', 'remote_directory': str(REMOTE),
                'contains_tensors': False,
                'files': {name: binding(stage / name, REMOTE / name) for name in names}}
    write(ROOT / 'upload-manifest-v1.json', manifest)
    archive = ROOT / 'code-config-data-v1.tar.gz'
    with archive.open('xb') as file, gzip.GzipFile(fileobj=file, mode='wb', mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w|') as tar:
            for name in names:
                info = tar.gettarinfo(str(stage / name), arcname=name)
                info.mtime = info.uid = info.gid = 0
                info.uname = info.gname = ''
                with (stage / name).open('rb') as stream:
                    tar.addfile(info, stream)
    return {'config': binding(path, REMOTE / path.name),
            'manifest': binding(ROOT / 'upload-manifest-v1.json', REMOTE_ROOT / 'upload-manifest-v1.json'),
            'archive': binding(archive, REMOTE_ROOT / archive.name)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    print(json.dumps(protocol() if args.preview else build(), indent=2, sort_keys=True))
