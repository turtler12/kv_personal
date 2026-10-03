"""Freeze the approved source-capture payload; transport metadata and code only."""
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
REMOTE_ROOT = Path('/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/capture-import-retry-v1')
REMOTE = REMOTE_ROOT / 'code-v1'
FIT = ROOT.parent / 'olmo-granite-adapter-fit-v1'
FIT_REMOTE = Path('/home/ubuntu/model-mesh-20260926/olmo-granite-adapter-fit-v1')
HELPERS = ROOT.parent / 'phi-granite-selected-layer-comparison-v1/admission-retry-v1/upload-v1'
FIT_CONFIG_SHA = '6b7f792c2fa902d7f539c67490f8480ae6bfd111e384b91b31a93f6eab260230'
HELPER_NAMES = ('roster_runtime', 'resource_guard', 'mesh_architectures',
                'mesh_rendering', 'continuation_scoring', 'transfer_runtime')
PINS = {
    'PLAN.md': '25c437c81ccff2af01ce01f7c6aefc5988dda3da64b7884a39f1b6c88ed89c5e',
    'prospective-plan-approval-v1.json': '40622193da5101c2419a1ed7872d11a55ce2fc2386996c2f69ec37f789e72e44',
    'fit-acceptance-v1.json': 'e1327b930c8384630334c6af373e79be013fd3c4939305ba4500c43bb9b45f7f',
    'fit-physical-closure-v1.json': '5feb2f1c4981f07be83797ff791ea99a8a54ab0cc75f5a43c1638d538f11a184',
    'data-v1/cases-v1.json': '97720edec35e67686046342f0264d2e29244472987a051b7edceec32c9d10266',
    'data-v1/data-construction-v1.json': 'db502da194ed9dbedd93e3659c5b326c4060827738f7a43949e92783f15393fc',
    'data-v1/data-readiness-v1.json': '1e96c7e2472d33843ad83df0b5d81227806a1ea21760db490d25375788591606',
    'data-v1/exclusions-v1.json': 'b8b12f800cb38f248b5d12a614e8c7e6142e274d6216d3224b77bfb0d99d876b',
    'wrong-source-plan-v1.json': '8a1eeb24e76df0ade093c32dad90efe2938dbdc24b4265af455014fe8fd1fea5',
    'compare_route.py': '248f9f70f8ecc699d7f8875124ea862a67d60855d5da1d1aff4710df33cdc85c',
    'capture_phase.py': '15732881b4ce7eadcc221a7a12ceddadc10f5f3955ac5f663f4e9546f78ff823',
    'launch_capture.py': '60c4cae82c221aa24ec99051e3bbd8fbb668fec435879b5970c7df0c7abafa60',
}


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


def protocol() -> dict[str, Any]:
    for name, pin in PINS.items():
        if digest(ROOT / name) != pin:
            raise ValueError('frozen payload changed: ' + name)
    fit_path = FIT / 'protocol-h100-v1.json'
    if digest(fit_path) != FIT_CONFIG_SHA:
        raise ValueError('accepted fit config changed')
    fit = json.loads(fit_path.read_bytes())
    for name in (*HELPER_NAMES,):
        expected = fit['helpers'][name]
        actual = binding(HELPERS / (name + '.py'), Path(expected['path']))
        if actual != expected:
            raise ValueError('installed helper changed: ' + name)
    result_path = FIT / 'retrieved-v4/run-v1/result.json'
    result = json.loads(result_path.read_bytes())
    acceptance = json.loads((ROOT / 'fit-acceptance-v1.json').read_bytes())
    fit_result = binding(result_path, FIT_REMOTE / 'attempt-v1/run-v1/result.json')
    if fit_result['sha256'] != acceptance['result']['sha256']:
        raise ValueError('accepted fit result changed')
    source = binding(FIT / 'retrieved-v4/run-v1/source/captures.json',
                     FIT_REMOTE / 'attempt-v1/run-v1/source/captures.json')
    if source != result['source_captures']:
        raise ValueError('accepted source manifest changed')
    inputs = {name: binding(ROOT / local, REMOTE / Path(local).name) for name, local in {
        'data': 'data-v1/cases-v1.json',
        'data_readiness': 'data-v1/data-readiness-v1.json',
        'data_construction': 'data-v1/data-construction-v1.json',
        'exclusions': 'data-v1/exclusions-v1.json',
        'fit_acceptance': 'fit-acceptance-v1.json',
        'fit_physical_closure': 'fit-physical-closure-v1.json',
        'plan': 'PLAN.md', 'plan_approval': 'prospective-plan-approval-v1.json',
    }.items()}
    return {
        'schema': 'olmo-granite-route-source-capture-config/v1',
        'worker_id': 'h100', 'seed': 2026100222,
        'helpers': {name: fit['helpers'][name] for name in HELPER_NAMES},
        **inputs,
        'fit_config': binding(fit_path, FIT_REMOTE / 'code-v1/protocol-h100-v1.json'),
        'fit_result': fit_result, 'fit_source_manifest': source,
        'manifest': fit['manifest'],
        'code': {'driver': binding(ROOT / 'capture_phase.py', REMOTE / 'capture_phase.py'),
                 'launcher': binding(ROOT / 'launch_capture.py', REMOTE / 'launch_capture.py')},
        'cuda': fit['cuda'], 'lock': fit['lock'],
        'output_root': str(REMOTE_ROOT / 'attempt-v1'),
        'timeout_seconds': 7200, 'inner_timeout_seconds': 7080,
        'model': fit['models']['source'],
        'capture': {'total_cases': 2112, 'reused_cases': 20, 'new_cases': 2092,
                    'content_dtype': 'float32', 'source_only': True, 'scored_tokens': 64,
                    'total_source_tokens': 830832, 'total_raw_bytes': 871190495232,
                    'new_source_tokens': 822999, 'new_raw_bytes': 862976999424},
        'tensor_budget': {'new_files': 2092, 'new_bytes_maximum': 1 << 40,
                          'disk_reserve_bytes': 30 << 30},
        'flags': fit['flags'],
    }


def build() -> dict[str, Any]:
    if (ROOT / 'upload-v1').exists():
        raise FileExistsError('immutable bundle already exists')
    config = protocol()
    path = ROOT / 'protocol-h100-v1.json'
    write(path, config)
    stage = ROOT / 'upload-v1'
    stage.mkdir(exist_ok=False)
    sources = [*PINS, path.name]
    names = [Path(name).name for name in sources]
    if len(names) != len(set(names)):
        raise ValueError('flat payload filename collision')
    for source, name in zip(sources, names, strict=True):
        shutil.copyfile(ROOT / source, stage / name)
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
