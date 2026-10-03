"""Freeze an exact code/metadata payload for the authorized GH200 source stage."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REMOTE = Path('/home/ubuntu/model-mesh-20260926/paired-source-objective-v1')


def binding(local: Path, remote: Path) -> dict:
    return {'path': str(remote), 'sha256': hashlib.sha256(local.read_bytes()).hexdigest(),
            'bytes': local.stat().st_size}


def build(prepared_path: Path, destination: Path) -> dict:
    prepared = json.loads(prepared_path.read_text())
    pilot = json.loads((HERE.parent / 'cuda-training-pilot-v1/protocol-candidate-v7.json').read_text())
    payload = []

    def add(local: Path, remote: Path) -> dict:
        record = binding(local, remote)
        payload.append({'local': str(local.resolve()), **record})
        return record

    code = {name: add(HERE / f'{name}.py', REMOTE / 'code-v1' / f'{name}.py')
            for name in ('capture_driver', 'pair_prepare', 'pair_capture', 'launch')}
    relocated = {}
    for name, record in prepared['bindings'].items():
        if name in code:
            relocated[name] = code[name]
        elif name == 'train_cases':
            relocated[name] = pilot['bindings']['train_cases']
        else:
            local = Path(record['path'])
            relocated[name] = add(local, REMOTE / 'inputs-v1' / name / local.name)
        if any(relocated[name][k] != record[k] for k in ('sha256', 'bytes')):
            raise ValueError(f'preparation is stale: {name}')
    protocol = {
        'schema': 'paired-source-capture-protocol/v1',
        'quality_certified': False, 'training_allowed': False,
        'case_count': 16, 'capture_count': 32, 'timeout_seconds': 1200,
        'output': str(REMOTE / 'capture-v1'), 'code': code,
        'inputs': {'prepared': add(prepared_path, REMOTE / 'inputs-v1' / prepared_path.name),
                   'study_plan': add(HERE / 'PLAN.md', REMOTE / 'inputs-v1/PLAN.md')},
        'prepared_bindings': relocated,
        'base': {name: pilot['bindings'][f'base_{name}'] for name in ('plan', 'review', 'driver')},
        'inherited_resource_limits_unchanged': True,
        'claimed_quality_improvement': False,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x') as stream:
        json.dump(protocol, stream, indent=2, sort_keys=True)
        stream.write('\n')
    add(destination, REMOTE / 'plan-v1/protocol.json')
    result = {'schema': 'paired-capture-code-upload/v1', 'host': 'ubuntu@192.222.58.253',
              'files': payload, 'private_derived_tensors': False}
    with destination.with_name('capture-upload-manifest-v1.json').open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write('\n')
    return protocol


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.prepared, args.output)
