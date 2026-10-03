"""Bind both matched arms before either arm trains."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REMOTE = Path('/home/ubuntu/model-mesh-20260926/paired-source-coverage-v1')


def record(path: Path, remote: Path) -> dict:
    return {'path': str(remote), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'bytes': path.stat().st_size}


def build() -> None:
    capture = json.loads((HERE / 'capture-protocol-v1.json').read_text())
    pilot = json.loads((HERE.parent / 'cuda-training-pilot-v1/protocol-candidate-v7.json').read_text())
    retrieved = HERE / 'retrieved-capture-v1'
    payload = []

    def add(local: Path, remote: Path) -> dict:
        binding = record(local, remote)
        payload.append({'local': str(local.resolve()), **binding})
        return binding

    code = {name: capture['code'][name] for name in ('capture_driver', 'pair_prepare', 'pair_capture')}
    code.update({name: add(HERE / f'{name}.py', REMOTE / 'training-code-v1' / f'{name}.py')
                 for name in ('study_driver', 'pair_train', 'pair_training_stage')})
    code['launch'] = add(HERE / 'launch_study.py', REMOTE / 'training-code-v1/launch_study.py')
    code['pilot_runtime'] = pilot['code_files']['pilot_runtime.py']
    inputs = {'prepared': capture['inputs']['prepared'],
              'capture_protocol': record(HERE / 'capture-protocol-v1.json', REMOTE / 'plan-v1/protocol.json'),
              'decision_contract': add(HERE / 'development-decision-contract-v2.json', REMOTE / 'training-inputs-v1/development-decision-contract-v2.json'),
              'study_plan': capture['inputs']['study_plan'],
              'parent_checkpoint': {'path': pilot['arguments']['checkpoint'],
                  'bytes': 392225205, 'sha256': '222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137'}}
    locations = {'capture_done': 'capture-v1/DONE.json', 'capture_result': 'capture-v1/result.json',
        'capture_exit': 'capture-v1.exit.json', 'capture_release': 'capture-release-v1.json',
        'capture_manifest': 'capture-v1/source/capture-manifest.json',
        'capture_verification': 'capture-artifact-verification-v1.json'}
    for name, location in locations.items():
        inputs[name] = record(retrieved / location, REMOTE / location)
    for arm in ('broad', 'repetition'):
        value = {'schema': 'paired-source-coverage-training-protocol/v1', 'arm': arm,
            'updates': 116, 'epochs': 4, 'case_count': 29, 'timeout_seconds': 1800,
            'quality_certified': False, 'promotion_allowed': False,
            'output': str(REMOTE / f'train-{arm}-v1'), 'code': code, 'inputs': inputs,
            'base': capture['base'], 'both_arms_predeclared_before_training': True,
            'capture_protocol_sha256': inputs['capture_protocol']['sha256']}
        local = HERE / f'training-protocol-{arm}-v1.json'
        with local.open('x') as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write('\n')
        add(local, REMOTE / 'training-plan-v1' / f'{arm}.json')
    with (HERE / 'training-upload-manifest-v1.json').open('x') as stream:
        json.dump({'files': payload, 'host': 'ubuntu@192.222.58.253',
                   'private_derived_tensors': False}, stream, indent=2, sort_keys=True)
        stream.write('\n')


if __name__ == '__main__':
    build()
