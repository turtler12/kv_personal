"""Build the exact GH200 broader-coverage capture protocol and staging inventory."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
REMOTE = Path('/home/ubuntu/model-mesh-20260926/paired-source-coverage-v1')
OLD = RESULTS / 'paired-source-objective-v1'
CAPTURE_STORAGE_BUDGET = {
    'free_disk_reserve_bytes': 30 * 1024**3,
    'raw_capture_bytes': 8_977_121_280,
    'serialization_metadata_journal_reserve_bytes': 512 * 1024**2,
    'serialization_metadata_journal_reserve_basis': 'conservative_unmeasured_upper_bound',
    'endpoint_file_reserve_bytes_each': 392 * 1024**2,
    'endpoint_count': 2,
    'atomic_checkpoint_peak_bytes': 392 * 1024**2,
    'phase_peak_bytes': 42_959_372_288,
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(local: Path, remote: Path) -> dict[str, Any]:
    return {'path': str(remote), 'sha256': sha(local), 'bytes': local.stat().st_size}


def build(
    prepared_path: Path,
    selection_path: Path,
    schedules_path: Path,
    destination: Path,
) -> dict[str, Any]:
    prepared = json.loads(prepared_path.read_text())
    selection = json.loads(selection_path.read_text())
    schedules = json.loads(schedules_path.read_text())
    old_protocol = json.loads((OLD / 'capture-protocol-v1.json').read_text())
    pilot = json.loads((RESULTS / 'cuda-training-pilot-v1/protocol-candidate-v7.json').read_text())
    payload: list[dict[str, Any]] = []

    def add(local: Path, remote: Path) -> dict[str, Any]:
        record = binding(local, remote)
        payload.append({'local': str(local.resolve()), **record})
        return record

    code = {
        name: add(HERE / f'{name}.py', REMOTE / 'code-v1' / f'{name}.py')
        for name in ('capture_driver', 'pair_prepare', 'pair_capture', 'launch')
    }
    reused: dict[str, dict[str, Any]] = {}
    old_prepared = old_protocol['inputs']['prepared']
    for name, record in prepared['bindings'].items():
        if name in code:
            actual = code[name]
        elif name == 'train_cases':
            actual = pilot['bindings']['train_cases']
        elif name == 'previous_prepared':
            actual = old_prepared
        elif name in {'study_plan', 'decision_contract'}:
            local = HERE / ('PLAN.md' if name == 'study_plan' else 'development-decision-contract-v2.json')
            actual = add(local, REMOTE / 'inputs-v1' / local.name)
        else:
            actual = old_protocol['prepared_bindings'].get(name)
            if actual is None:
                raise ValueError(f'no reviewed immutable remote binding for {name}')
        if any(actual[key] != record[key] for key in ('sha256', 'bytes')):
            raise ValueError(f'preparation binding is stale: {name}')
        reused[name] = actual

    inputs = {
        'prepared': add(prepared_path, REMOTE / 'inputs-v1/prepared-pairs-v1.json'),
        'selection': add(selection_path, REMOTE / 'inputs-v1/selection-v1.json'),
        'schedules': add(schedules_path, REMOTE / 'inputs-v1/schedules-v1.json'),
        'study_plan': reused['study_plan'],
        'decision_contract': reused['decision_contract'],
    }
    if selection.get('broad_case_ids') != prepared['selection']['broad_case_ids']:
        raise ValueError('selection artifact differs from prepared inventory')
    if any(schedules.get(key) != prepared['schedules'][key] for key in prepared['schedules']):
        raise ValueError('schedule artifact differs from prepared schedules')
    protocol = {
        'schema': 'paired-source-coverage-capture-protocol/v1',
        'quality_certified': False,
        'training_allowed': False,
        'case_count': 29,
        'capture_count': 58,
        'raw_content_bytes': 8_977_121_280,
        'capture_storage_budget': CAPTURE_STORAGE_BUDGET,
        'timeout_seconds': 1800,
        'output': str(REMOTE / 'capture-v1'),
        'code': code,
        'inputs': inputs,
        'prepared_bindings': reused,
        'base': old_protocol['base'],
        'inherited_resource_limits_unchanged': True,
        'claimed_quality_improvement': False,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x') as stream:
        json.dump(protocol, stream, indent=2, sort_keys=True)
        stream.write('\n')
    add(destination, REMOTE / 'plan-v1/protocol.json')
    manifest = {
        'schema': 'paired-source-coverage-capture-upload/v1',
        'host': 'ubuntu@192.222.58.253',
        'remote_root': str(REMOTE),
        'files': payload,
        'reused_remote_bindings': {
            name: record for name, record in reused.items()
            if name not in {'study_plan', 'decision_contract'}
        },
        'private_derived_tensors': False,
    }
    with destination.with_name('capture-upload-manifest-v1.json').open('x') as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write('\n')
    return protocol


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--schedules', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.prepared, args.selection, args.schedules, args.output)
