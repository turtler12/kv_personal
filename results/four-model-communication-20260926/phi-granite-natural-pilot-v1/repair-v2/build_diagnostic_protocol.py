"""Freeze the no-update initializer diagnostic without altering attempt-v1."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
REMOTE = Path('/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1')


def binding(local, remote):
    return {'path': str(remote), 'bytes': local.stat().st_size,
            'sha256': hashlib.sha256(local.read_bytes()).hexdigest()}


def main():
    v1 = json.loads((STUDY / 'protocol-h100-v1.json').read_text())
    data = json.loads((STUDY / 'cases-v1.json').read_text())
    retrieved = STUDY / 'retrieved-v1/h100/run-v1'
    failed_run = REMOTE / 'attempt-v1/h100/run-v1'
    protocol = {
        'schema': 'phi-granite-initializer-diagnostic/v1', 'seed': 2026100103,
        'timeout_seconds': 600,
        'v1_protocol': binding(STUDY / 'protocol-h100-v1.json', REMOTE / 'code-v1/protocol-h100-v1.json'),
        'source_captures_index': binding(retrieved / 'source/captures.json', failed_run / 'source/captures.json'),
        'failed_run_root': str(failed_run),
        'output_root': str(REMOTE / 'repair-v2/diagnostic-v1'),
        'code': {'diagnose_initializer': binding(HERE / 'diagnose_initializer.py', REMOTE / 'repair-v2/code-v1/diagnose_initializer.py')},
        'cuda': v1['cuda'], 'lock': v1['lock'], 'runtime_versions': v1['runtime_versions'],
        'initialization_ids_sha256': data['initialization_ids_sha256'],
        'data_sha256': v1['data']['sha256'],
        'source_manifest_sha256': json.loads((retrieved / 'source/parameter-before.json').read_text())['manifest_sha256'],
        'training_authorized': False, 'dev_access_allowed': False,
        'quality_certified': False, 'promotion_allowed': False,
    }
    for key, name in {'v1_run_record': 'RUN.json', 'source_parameter_before': 'source/parameter-before.json',
                      'source_parameter_after': 'source/parameter-after.json', 'source_cleanup': 'source/cleanup.json',
                      'v1_failed_record': 'FAILED.json', 'initialization_stage_error': 'initialization_scratch/stage-error.json'}.items():
        protocol[key] = binding(retrieved / name, failed_run / name)
    path = HERE / 'diagnostic-protocol-v1.json'
    with path.open('x') as stream:
        json.dump(protocol, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(binding(path, REMOTE / 'repair-v2/code-v1/diagnostic-protocol-v1.json')))


if __name__ == '__main__':
    main()
