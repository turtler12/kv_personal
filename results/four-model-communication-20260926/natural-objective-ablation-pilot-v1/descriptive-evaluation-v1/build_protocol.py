"""Build the evaluation-only descriptive bundle; never dispatch it."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
REMOTE_STUDY = Path('/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1')
REMOTE_CODE = REMOTE_STUDY / 'descriptive-evaluation-v1/code-v1'
REMOTE_OUTPUT = REMOTE_STUDY / 'descriptive-evaluation-v1/attempt-v1/gh200'
REMOTE_OLD_CODE = REMOTE_STUDY / 'code-v1'
REMOTE_OLD_RUN = REMOTE_STUDY / 'attempt-v1/gh200/run-v1'
LOCAL_RUN = STUDY / 'retrieved-v1/gh200/run-v1'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind(local: Path, remote: Path) -> dict[str, Any]:
    return {'path': str(remote), 'bytes': local.stat().st_size, 'sha256': sha(local)}


def main() -> None:
    old = json.loads((STUDY / 'protocol-gh200-v1.json').read_text())
    endpoints = json.loads((LOCAL_RUN / 'recipient/ENDPOINTS-FROZEN.json').read_text())
    stage = ROOT / 'upload-v1'
    stage.mkdir(exist_ok=False)
    for name in ('evaluation_driver.py', 'descriptive_base.py', 'compare_descriptive.py', 'PLAN.md'):
        shutil.copyfile(ROOT / name, stage / name)
    shutil.copyfile(STUDY / 'failure-independent-acceptance-v1.json', stage / 'failure-independent-acceptance-v1.json')
    protocol = {
        'schema': 'natural-objective-ablation-descriptive-evaluation-protocol/v1',
        'seed': 2026100105, 'case_count': 64, 'scored_tokens': 64,
        'candidates': ['starting_checkpoint', 'unchanged_objective', 'kl_cache_ablation'],
        'arms': ['native_cached', 'mapped_correct_source', 'physical_source_zero', 'shuffled_source', 'frozen_untrained_mapper'],
        'timeout_seconds': 1800, 'parity': old['parity'], 'cuda': old['cuda'],
        'lock': old['lock'], 'runtime_versions': old['runtime_versions'],
        'output_root': str(REMOTE_OUTPUT),
        'code': {
            'driver': bind(stage / 'evaluation_driver.py', REMOTE_CODE / 'evaluation_driver.py'),
            'descriptive_base': bind(stage / 'descriptive_base.py', REMOTE_CODE / 'descriptive_base.py'),
            'comparator': bind(stage / 'compare_descriptive.py', REMOTE_CODE / 'compare_descriptive.py'),
        },
        'original_protocol': bind(STUDY / 'protocol-gh200-v1.json', REMOTE_OLD_CODE / 'protocol-gh200-v1.json'),
        'original_driver': old['code']['driver'], 'data': old['data'], 'manifest': old['manifest'],
        'captures': bind(LOCAL_RUN / 'source/captures.json', REMOTE_OLD_RUN / 'source/captures.json'),
        'checkpoints': {
            'starting_checkpoint': endpoints['starting_checkpoint'],
            **endpoints['endpoints'],
        },
        'endpoints_frozen': bind(LOCAL_RUN / 'recipient/ENDPOINTS-FROZEN.json', REMOTE_OLD_RUN / 'recipient/ENDPOINTS-FROZEN.json'),
        'source_parameter_before': bind(LOCAL_RUN / 'source/parameter-before.json', REMOTE_OLD_RUN / 'source/parameter-before.json'),
        'source_parameter_after': bind(LOCAL_RUN / 'source/parameter-after.json', REMOTE_OLD_RUN / 'source/parameter-after.json'),
        'failure_acceptance': bind(stage / 'failure-independent-acceptance-v1.json', REMOTE_CODE / 'failure-independent-acceptance-v1.json'),
        'cohort_exposed': True, 'training_authorized': False, 'descriptive_only': True,
        'qualification_allowed': False, 'quality_certified': False, 'promotion_allowed': False,
    }
    protocol_path = stage / 'descriptive-protocol-v1.json'
    protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + '\n')
    shutil.copyfile(protocol_path, ROOT / protocol_path.name)
    files = [bind(path, REMOTE_CODE / path.name) for path in sorted(stage.iterdir())]
    (ROOT / 'upload-manifest-v1.json').write_text(json.dumps({
        'schema': 'natural-objective-ablation-descriptive-bundle/v1', 'files': files,
        'tensor_upload': False, 'training_code_executed': False,
        'quality_certified': False, 'promotion_allowed': False,
    }, indent=2, sort_keys=True) + '\n')
    archive = ROOT / 'code-config-evaluation-v1.tar.gz'
    with tarfile.open(archive, 'w:gz') as stream:
        for path in sorted(stage.iterdir()):
            stream.add(path, arcname=path.name, recursive=False)
    print(json.dumps({'protocol': bind(protocol_path, REMOTE_CODE / protocol_path.name),
                      'archive': bind(archive, REMOTE_STUDY / 'descriptive-evaluation-v1' / archive.name),
                      'files': len(files)}, indent=2))


if __name__ == '__main__':
    main()
