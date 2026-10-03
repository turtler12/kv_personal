"""Bind the solver probe to the already verified failed TRAIN initializer."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
REMOTE = Path('/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/repair-v2/solver-probe-v2')


def main():
    protocol = json.loads((HERE.parent / 'diagnostic-protocol-v1.json').read_text())
    script = HERE / 'solver_probe.py'
    protocol.update(schema='phi-granite-initializer-solver-probe/v2',
                    output_root=str(REMOTE / 'run-v2'))
    protocol['code']['solver_probe'] = {
        'path': str(REMOTE / 'code-v1/solver_probe.py'),
        'bytes': script.stat().st_size,
        'sha256': hashlib.sha256(script.read_bytes()).hexdigest(),
    }
    output = HERE / 'solver-protocol-v2.json'
    with output.open('x') as stream:
        json.dump(protocol, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps({'path': str(output), 'bytes': output.stat().st_size,
                      'sha256': hashlib.sha256(output.read_bytes()).hexdigest()}))


if __name__ == '__main__':
    main()
