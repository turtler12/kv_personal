"""Build the recipient protocol from exact reviewed files and completed capture."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REMOTE = Path('/home/ubuntu/model-mesh-20260926/learned-source-layer-routing-v1')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(retrieved: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    capture = json.loads((HERE / 'capture-protocol-v2.json').read_text())
    prior = json.loads((HERE.parent / 'paired-source-ranking-strength-v1/mechanism-protocol-v2.json').read_text())
    payload: list[dict[str, Any]] = []

    def add(local: Path, remote: Path, *, upload: bool = False) -> dict[str, Any]:
        record = {'path': str(remote), 'bytes': local.stat().st_size, 'sha256': sha(local)}
        if upload:
            payload.append({'local': str(local.resolve()), **record})
        return record

    names = ['routing_execution', 'routing_recipient', 'routing_stage', 'routing_adapter',
             'routing_train', 'routing_diagnostic', 'routing']
    code = {key: add(HERE / f'{key}.py', REMOTE / 'training-code-v3' / f'{key}.py', upload=True)
            for key in names}
    code['study_driver'] = add(HERE / 'routing_driver.py', REMOTE / 'training-code-v3/routing_driver.py', upload=True)
    for key, old in [('launch', 'launch'), ('base_capture_driver', 'capture_driver'),
                     ('coverage_stage', 'coverage_training_stage'), ('pair_train', 'coverage_pair_train'),
                     ('pair_capture', 'pair_capture'), ('pilot_runtime', 'pilot_runtime')]:
        code[key] = prior['code'][old]
    code['routing_capture'] = capture['code']['routing_capture']
    code['runtime_stages'] = capture['code']['runtime_stages']
    inputs = {
        'prepared': capture['inputs']['prepared'],
        'capture_protocol': add(HERE / 'capture-protocol-v2.json', REMOTE / 'capture-plan-v2/protocol.json'),
        'parent_checkpoint': prior['inputs']['rank1_endpoint'],
        'study_plan': add(HERE / 'PLAN.md', REMOTE / 'training-inputs-v3/PLAN.md', upload=True),
        'decision_contract': add(HERE / 'decision-contract-v1.json', REMOTE / 'training-inputs-v3/decision-contract-v1.json', upload=True),
    }
    for key, name in [('capture_manifest', 'capture-v2/source/capture-manifest.json'),
                      ('capture_result', 'capture-v2/result.json'), ('capture_done', 'capture-v2/DONE.json'),
                      ('capture_exit', 'capture-v2.exit.json'), ('capture_release', 'capture-release-v2.json')]:
        inputs[key] = add(retrieved / name, REMOTE / name)
    protocol = {
        'schema': 'learned-source-layer-routing-training-protocol/v1',
        'output': str(REMOTE / 'newrun-v3'), 'seed': 2026093001,
        'timeout_seconds': 3600, 'expected_recipient_forwards': 2832,
        'quality_certified': False, 'promotion_allowed': False, 'training_allowed': True,
        'resource_limits': {'minimum_free_bytes': 64 * 1024**3, 'allocator_limit_bytes': 52 * 1024**3,
                            'observed_process_ceiling_bytes': 60 * 1024**3, 'disk_free_reserve_bytes': 30 * 1024**3},
        'storage': {'captures_already_on_disk': True, 'endpoint_allowance_bytes_each': 392 * 1024**2,
                    'endpoint_count': 2, 'atomic_checkpoint_allowance_bytes': 392 * 1024**2,
                    'metadata_and_journal_allowance_bytes': 512 * 1024**2,
                    'teacher_reference_allowance_bytes': 256 * 1024**2},
        'code': code, 'inputs': inputs, 'base': capture['base'],
    }
    return protocol, payload
