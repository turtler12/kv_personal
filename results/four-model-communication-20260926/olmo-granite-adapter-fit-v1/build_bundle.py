"""Build the bounded TRAIN fit payload without moving model or cache tensors."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any

ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = Path('/home/ubuntu/model-mesh-20260926/olmo-granite-adapter-fit-v1')
REMOTE = REMOTE_ROOT / 'code-v1'
HELPERS = ROOT.parent / 'phi-granite-selected-layer-comparison-v1/admission-retry-v1/upload-v1'
REMOTE_HELPERS = Path('/home/ubuntu/model-mesh-20260926/phi-granite-selected-layer-comparison-v1-admission-retry-v1/code-v1')
EXTRA_PINS = {
    'mesh_adapter.py': '9ecff4481e3e849f7f1992339661f79386681f6d22b87dddf78e727b96182840',
    'selected_layer_training.py': '25d0f2922e3f987dfebd0da4f1c73602bc782d7d6dcf26b42ccb6f72d6dee866',
    'train_core.py': '5ada9e9ed4572b8655744e6e355ad74b2806ebc7129631ea638e4a9c6a264e3a',
    'objective_switch.py': '49f536697651785bd1eb0d2576c483acd7f3350ac0f240b344161e13ee2fb58c',
    'transfer_controls.py': 'b7f2c03b2e81a8120f2b0f1173a34e0c7e579fae7e9b85c6e83732dcc2b421f8',
}
EVIDENCE_PINS = {
    'storage-plan-v1.json': '6e557b6bee9b09310d6c4569340568e2f6c1aa108ade378a967a29bd52c6de4d',
    'PLAN.md': '7eb0c5780d2e1bdb87e06409370d7db315efc6f2b387da180df7f29f9d5a2999',
    'selection-v1.json': 'b1f0ad5f4fa7c76da26bf05522f7173dfb07b1a126dab1028fc761445780337d',
    'prospective-plan-approval-v1.json': 'c095e96e6a292bed436d17d451c124e879be4e10cf87e332248385d451124fff',
    'source-feasibility-acceptance-v1.json': '270728ef8c3030123ec2980f93c8e5d929c2f6fd9633484748f8970a6f968f8a',
    'precision-acceptance-v1.json': '19bbac907dd1cf504e2b14325efa0ba080e487a2776b5c80b31e65e2ee83ed94',
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(path: Path, remote: Path) -> dict[str, Any]:
    return {'path': str(remote), 'bytes': path.stat().st_size, 'sha256': digest(path)}


def write(path: Path, value: Any) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def protocol() -> dict[str, Any]:
    parent = ROOT.parent / 'olmo-granite-source-capacity-v1'
    spec = importlib.util.spec_from_file_location('accepted_source_builder', parent / 'build_bundle.py')
    if spec is None or spec.loader is None:
        raise RuntimeError('accepted source builder missing')
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    pins = {**old.PINS, **EXTRA_PINS}
    for name, pin in pins.items():
        if digest(HELPERS / name) != pin:
            raise ValueError('installed helper/input changed: ' + name)
    for name, pin in EVIDENCE_PINS.items():
        if digest(ROOT / name) != pin:
            raise ValueError('prospective evidence changed: ' + name)
    base = json.loads((parent / 'protocol-h100-v1.json').read_bytes())
    flags = base['flags']
    return {
        'schema': 'olmo-granite-adapter-fit-config/v1', 'worker_id': 'h100',
        'seed': 2026100222,
        'helpers': {Path(n).stem: binding(HELPERS / n, REMOTE_HELPERS / n)
                    for n in pins if n.endswith('.py')},
        'data': base['data'], 'manifest': base['manifest'],
        'selection': binding(ROOT / 'selection-v1.json', REMOTE / 'selection-v1.json'),
        'storage_plan': binding(ROOT / 'storage-plan-v1.json', REMOTE / 'storage-plan-v1.json'),
        'plan': binding(ROOT / 'PLAN.md', REMOTE / 'PLAN.md'),
        'plan_approval': binding(ROOT / 'prospective-plan-approval-v1.json', REMOTE / 'prospective-plan-approval-v1.json'),
        'source_feasibility_acceptance': binding(ROOT / 'source-feasibility-acceptance-v1.json', REMOTE / 'source-feasibility-acceptance-v1.json'),
        'precision_acceptance': binding(ROOT / 'precision-acceptance-v1.json', REMOTE / 'precision-acceptance-v1.json'),
        'code': {'driver': binding(ROOT / 'fit_probe.py', REMOTE / 'fit_probe.py'),
                 'launcher': binding(ROOT / 'launch_probe.py', REMOTE / 'launch_probe.py')},
        'cuda': base['cuda'], 'lock': base['lock'],
        'output_root': str(REMOTE_ROOT / 'attempt-v1'), 'timeout_seconds': 1200,
        'models': {'source': {'alias': 'olmo2', 'load_dtype': 'float16', 'execution_dtype': 'float32',
                             'identity': 'allenai/OLMo-2-1124-7B-Instruct@470b1fba1ae01581f270116362ee4aa1b97f4c84',
                             'artifact_manifest_sha256': '450cd11eddc2eaf4285a0b89c58f5588bd348bef68ea0c53aef4c8f69e023400'},
                   'target': {'alias': 'granite', 'load_dtype': 'bfloat16', 'execution_dtype': 'float32',
                             'identity': 'ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b',
                             'artifact_manifest_sha256': '696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a'}},
        'dimensions': {'source_layers': 32, 'source_width': 8192, 'target_layers': 40,
                       'target_width': 2048, 'rank': 256, 'residual_rank': 64},
        'training': {'updates': 64, 'epochs': 16, 'cases': 4, 'objective': 'pure_kl'},
        'parity': {'kl_maximum': 1e-5, 'nll_delta_maximum': 1e-4, 'argmax_matches': 64},
        'fit_gate': {'numerical_floor': 1e-7, 'minimum_valid_kl': -1e-5, 'relative_endpoint_maximum': .90, 'positive_cases_minimum': 3},
        'tensor_budget': {'new_tensor_bytes_maximum': 30 << 30, 'disk_reserve_bytes': 30 << 30},
        'flags': flags,
    }


def build() -> dict[str, Any]:
    if (ROOT / 'upload-v1').exists():
        raise FileExistsError('immutable bundle already exists')
    config = protocol()
    path = ROOT / 'protocol-h100-v1.json'
    write(path, config)
    stage = ROOT / 'upload-v1'
    stage.mkdir(exist_ok=False)
    names = [*EVIDENCE_PINS, 'fit_probe.py', 'launch_probe.py', path.name]
    for name in names:
        shutil.copyfile(ROOT / name, stage / name)
    manifest = {'schema': 'selected-layer-upload/v1', 'remote_directory': str(REMOTE),
                'contains_tensors': False,
                'files': {n: binding(stage / n, REMOTE / n) for n in names}}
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
