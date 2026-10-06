"""Stage the fixed TRAIN replay without copying model or cache tensors."""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any

ROOT = Path(__file__).resolve().parent
ROUTE = ROOT.parent / 'olmo-granite-route-v1'
BASE = ROUTE / 'evaluation-manifest-device-retry-v1'
TRAIN = ROUTE / 'training-admission-retry-v1'
REMOTE_ROOT = Path('/home/ubuntu/model-mesh-20260926/olmo-granite-train-replay-v1')
REMOTE = REMOTE_ROOT / 'code-v1'
BASE_CONFIG_SHA = '1b5a5ee905303a45a867ce5fbdb700604f9adfc10a138dce2deac9f648d4b150'
BASE_DRIVER_SHA = '85002457ad66e2eeb11470d6a94e6a9395d00e535cfdc9bf3a2bfd97c8888703'
SELECTOR_SHA = '523dc4e4c26f617935171238ea7b9174e7cfae7ee8e7fa421c17e64fdd33fa73'
FLAGS = {key: False for key in ('quality_certified', 'qualification_allowed',
                              'route_qualified', 'promotion_allowed', 'winner_selected')}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind(path: Path, destination: Path | None = None) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError('expected a regular nonsymlink metadata/code file')
    return {'path': str(destination or path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def same_content(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return all(left.get(key) == right.get(key) for key in ('bytes', 'sha256'))


def write(path: Path, value: Any) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def inputs() -> dict[str, Any]:
    base_path = BASE / 'protocol-h100-v1.json'
    if sha(base_path) != BASE_CONFIG_SHA:
        raise ValueError('accepted evaluation config changed')
    base = json.loads(base_path.read_text())
    if base['code']['driver']['sha256'] != BASE_DRIVER_SHA:
        raise ValueError('accepted helper driver changed')
    prior_builder_path = ROUTE / 'build_evaluation_manifest_device_retry_bundle.py'
    if sha(prior_builder_path) != 'd4dc9367f0f76a0ae2b98613f8a97ae55b323e660be5d4f5fa9a94e27b8d2551':
        raise ValueError('accepted prerequisite validator changed')
    spec = importlib.util.spec_from_file_location('accepted_route_prerequisites', prior_builder_path)
    if spec is None or spec.loader is None:
        raise ValueError('prerequisite validator unavailable')
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    prior.inputs()
    physical = json.loads((TRAIN / 'training-physical-closure-v1.json').read_text())
    updates = TRAIN / 'retrieved-training-v1/run-v1/training/updates.jsonl'
    original_updates = physical['files']['run-v1/training/updates.jsonl']
    if not same_content(original_updates, bind(updates)):
        raise ValueError('accepted online TRAIN measurements changed')
    selection_path = ROOT / 'data-freeze-v1/selection-v1.json'
    selection = json.loads(selection_path.read_text())
    if sha(ROOT / 'freeze_cases.py') != SELECTOR_SHA:
        raise ValueError('outcome-blind selector changed')
    approval = json.loads((ROOT / 'prospective-plan-approval-v1.json').read_text())
    expected_approval = {
        'schema': 'olmo-granite-train-replay-plan-approval/v1',
        'verdict': 'APPROVE_FROZEN_TRAIN_REPLAY_PLAN', 'approved': True,
        'plan_sha256': sha(ROOT / 'PLAN.md'), 'selection_sha256': sha(selection_path),
        'source_selector_sha256': SELECTOR_SHA, **FLAGS,
    }
    if approval != expected_approval or selection.get('cases') != 64:
        raise ValueError('prospective TRAIN replay plan is not independently accepted')
    review = json.loads((ROOT / 'code-review-v1.json').read_text())
    if (review.get('schema') != 'olmo-granite-train-replay-code-review/v1'
            or review.get('verdict') != 'APPROVE_FROZEN_TRAIN_REPLAY_CODE'
            or review.get('approved') is not True
            or any(review.get(key) is not value for key, value in FLAGS.items())):
        raise ValueError('replay code is not independently reviewed')
    for key, name in (('driver', 'replay_phase.py'), ('launcher', 'launch_replay.py'),
                      ('operator', 'operate.py'), ('collector', 'collector.py')):
        if not same_content(review.get(key, {}), bind(ROOT / name)):
            raise ValueError('code changed after review: ' + name)
    return {'base': base, 'base_path': base_path, 'original_updates': original_updates,
            'selection_path': selection_path}


def protocol(resolved: dict[str, Any]) -> dict[str, Any]:
    base = resolved['base']
    base_remote = Path(base['output_root']).parent / 'code-v1/protocol-h100-v1.json'
    return {
        'schema': 'olmo-granite-train-replay-config/v1', 'worker_id': 'h100',
        'seed': 2026100222, 'base_evaluation_driver': base['code']['driver'],
        'base_evaluation_config': bind(resolved['base_path'], base_remote),
        'selection': bind(resolved['selection_path'], REMOTE / 'selection-v1.json'),
        'training_updates': resolved['original_updates'], 'manifest': base['manifest'],
        'plan': bind(ROOT / 'PLAN.md', REMOTE / 'PLAN.md'),
        'plan_approval': bind(ROOT / 'prospective-plan-approval-v1.json', REMOTE / 'prospective-plan-approval-v1.json'),
        'code': {'driver': bind(ROOT / 'replay_phase.py', REMOTE / 'replay_phase.py'),
                 'launcher': bind(ROOT / 'launch_replay.py', REMOTE / 'launch_replay.py')},
        'cuda': base['cuda'], 'lock': base['lock'],
        'output_root': str(REMOTE_ROOT / 'attempt-v1'),
        'timeout_seconds': 1800, 'inner_timeout_seconds': 1680, 'flags': FLAGS,
    }


def build() -> dict[str, Any]:
    if any((ROOT / name).exists() for name in ('upload-v1', 'protocol-h100-v1.json', 'code-config-data-v1.tar.gz')):
        raise FileExistsError('preserve the original replay payload')
    resolved = inputs()
    config_path = ROOT / 'protocol-h100-v1.json'
    write(config_path, protocol(resolved))
    sources = {name: ROOT / name for name in ('replay_phase.py', 'launch_replay.py',
               'protocol-h100-v1.json', 'PLAN.md', 'prospective-plan-approval-v1.json', 'code-review-v1.json')}
    sources['selection-v1.json'] = resolved['selection_path']
    stage = ROOT / 'upload-v1'
    stage.mkdir(exist_ok=False)
    for name, source in sources.items():
        shutil.copyfile(source, stage / name)
    files = {name: bind(stage / name, REMOTE / name) for name in sources}
    manifest = {'schema': 'selected-layer-upload/v1', 'remote_directory': str(REMOTE),
                'contains_tensors': False, 'files': files}
    write(ROOT / 'upload-manifest-v1.json', manifest)
    archive = ROOT / 'code-config-data-v1.tar.gz'
    with archive.open('xb') as stream, gzip.GzipFile(fileobj=stream, mode='wb', mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w|') as tar:
            for name in files:
                info = tar.gettarinfo(str(stage / name), arcname=name)
                info.mtime = info.uid = info.gid = 0
                info.uname = info.gname = ''
                with (stage / name).open('rb') as source:
                    tar.addfile(info, source)
    return {'config': bind(config_path), 'manifest': bind(ROOT / 'upload-manifest-v1.json'),
            'archive': bind(archive)}


if __name__ == '__main__':
    print(json.dumps(build(), indent=2, sort_keys=True))
