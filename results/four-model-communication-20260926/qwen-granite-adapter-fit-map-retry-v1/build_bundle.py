"""Freeze the new bounded route with self-contained code and metadata only."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any

ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = Path('/home/ubuntu/model-mesh-20260926/qwen-granite-adapter-fit-map-retry-v1')
REMOTE = REMOTE_ROOT / 'code-v1'
HELPERS = ROOT.parent / 'phi-granite-selected-layer-comparison-v1/admission-retry-v1/upload-v1'
EVIDENCE = ('PLAN.md', 'cases-v1.json', 'selection-v1.json', 'storage-plan-v1.json',
            'prospective-plan-approval-v1.json', 'source-feasibility-acceptance-v1.json',
            'precision-acceptance-v1.json')


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(path: Path, remote: Path) -> dict[str, Any]:
    return {'path': str(remote), 'bytes': path.stat().st_size, 'sha256': digest(path)}


def write(path: Path, value: Any) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def protocol() -> dict[str, Any]:
    base = json.loads((ROOT.parent / 'olmo-granite-adapter-fit-v1/protocol-h100-v1.json').read_bytes())
    for entry in [*base['helpers'].values(), base['manifest']]:
        local = HELPERS / Path(entry['path']).name
        if local.stat().st_size != entry['bytes'] or digest(local) != entry['sha256']:
            raise ValueError('accepted helper or roster changed')
    review = json.loads((ROOT / 'prospective-plan-approval-v1.json').read_bytes())
    if (review.get('approved') is not True
            or review.get('plan_sha256') != digest(ROOT / 'PLAN.md')
            or review.get('data_sha256') != digest(ROOT / 'cases-v1.json')
            or review.get('selection_sha256') != digest(ROOT / 'selection-v1.json')
            or review.get('storage_sha256') != digest(ROOT / 'storage-plan-v1.json')):
        raise ValueError('new prospective plan/data approval is missing')
    config = dict(base)
    config.update(schema='qwen-granite-adapter-fit-config/v1', worker_id='gh200',
                  output_root=str(REMOTE_ROOT / 'attempt-v1'))
    config['helpers'] = {k: binding(HELPERS / Path(v['path']).name, REMOTE / Path(v['path']).name)
                         for k, v in base['helpers'].items()}
    config['helpers']['selected_layer_training'] = binding(ROOT / 'selected_layer_training.py', REMOTE / 'selected_layer_training.py')
    config['manifest'] = binding(HELPERS / 'roster-manifest-v1.json', REMOTE / 'roster-manifest-v1.json')
    for key, name in [('data', 'cases-v1.json'), ('selection', 'selection-v1.json'),
                      ('storage_plan', 'storage-plan-v1.json'), ('plan', 'PLAN.md'),
                      ('plan_approval', 'prospective-plan-approval-v1.json'),
                      ('source_feasibility_acceptance', 'source-feasibility-acceptance-v1.json'),
                      ('precision_acceptance', 'precision-acceptance-v1.json')]:
        config[key] = binding(ROOT / name, REMOTE / name)
    config['code'] = {k: binding(ROOT / name, REMOTE / name)
                      for k, name in [('driver', 'fit_probe.py'), ('launcher', 'launch_probe.py')]}
    config['cuda'] = {**base['cuda'], 'gpu_uuid': 'GPU-6921986c-762e-7cca-b03f-abc354e13109', 'protected_pid': 25085}
    config['lock'] = {**base['lock'], 'inode': 19190451}
    config['dimensions'] = {**base['dimensions'], 'source_layers': 36, 'source_width': 2048}
    config['models'] = {**base['models'], 'source': {
        'alias': 'qwen3', 'load_dtype': 'float16', 'execution_dtype': 'float32',
        'identity': 'Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554',
        'artifact_manifest_sha256': '52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553'}}
    return config


def build() -> dict[str, Any]:
    stage = ROOT / 'upload-v1'
    if stage.exists():
        raise FileExistsError('immutable payload already exists')
    config = protocol()
    path = ROOT / 'protocol-gh200-v1.json'
    write(path, config)
    sources = {name: ROOT / name for name in (*EVIDENCE, 'fit_probe.py', 'launch_probe.py', 'render_preflight.py', path.name)}
    sources.update({Path(v['path']).name: HELPERS / Path(v['path']).name for v in config['helpers'].values()})
    sources['selected_layer_training.py'] = ROOT / 'selected_layer_training.py'
    sources['roster-manifest-v1.json'] = HELPERS / 'roster-manifest-v1.json'
    stage.mkdir(exist_ok=False)
    for name, source in sources.items():
        shutil.copyfile(source, stage / name)
    manifest = {'schema': 'selected-layer-upload/v1', 'remote_directory': str(REMOTE), 'contains_tensors': False,
                'files': {n: binding(stage / n, REMOTE / n) for n in sorted(sources)}}
    write(ROOT / 'upload-manifest-v1.json', manifest)
    archive = ROOT / 'code-config-data-v1.tar.gz'
    with archive.open('xb') as file, gzip.GzipFile(fileobj=file, mode='wb', mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w|') as tar:
            for name in sorted(sources):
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
