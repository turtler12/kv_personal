"""Freeze an exact-input backend comparison without recapturing model state."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
REMOTE = Path('/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/repair-v2/solver-backend-v1')


def main():
    source = HERE.parent / 'solver-probe-v2'
    prior = json.loads((source / 'solver-protocol-v2.json').read_text())
    report_path = source / 'retrieved-v2/run-v2/solver-probe-report.json'
    report = json.loads(report_path.read_text())
    old = json.loads((HERE.parent.parent / 'protocol-h100-v1.json').read_text())
    script = HERE / 'solver_backend.py'
    protocol = {
        'schema': 'phi-granite-solver-backend-protocol/v1',
        'output_root': str(REMOTE / 'run-v1'),
        'code': {
            'solver_backend': {'path': str(REMOTE / 'code-v1/solver_backend.py'),
                               'bytes': script.stat().st_size,
                               'sha256': hashlib.sha256(script.read_bytes()).hexdigest()},
            'resource_guard': old['code']['resource_guard'],
        },
        'source_report': {'path': str(REMOTE.parent / 'solver-probe-v2/run-v2/solver-probe-report.json'),
                          'bytes': report_path.stat().st_size,
                          'sha256': hashlib.sha256(report_path.read_bytes()).hexdigest()},
        'inputs': {key: report['captured_tensor_files'][label] for key, label in {
            'matrix': 'captured-matrix-before', 'rhs': 'captured-rhs-before',
            'original_solution': 'original-solution'}.items()},
        'cuda': prior['cuda'], 'runtime_versions': prior['runtime_versions'],
        'lock': prior['lock'], 'runtime': {'cpu_threads': [8, 1], 'timeout_seconds': 120},
        'thresholds': {'valid_backward_error_max': 1e-10,
                       'failed_backward_error_min': 1e-6,
                       'solution_relative_difference_max': 1e-10},
        'training_authorized': False, 'dev_access_allowed': False,
        'quality_certified': False, 'promotion_allowed': False,
    }
    output = HERE / 'backend-protocol-v1.json'
    with output.open('x') as stream:
        json.dump(protocol, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps({'sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
                      'bytes': output.stat().st_size}))


if __name__ == '__main__':
    main()
