"""Run a frozen sequence under gpu_job's lease, stopping at the first failure."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time


def save(path: Path, value: dict) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def run(spec_path: Path, output: Path) -> int:
    payload = spec_path.read_bytes()
    spec = json.loads(payload)
    phases = spec['phases']
    if not phases or len({phase['name'] for phase in phases}) != len(phases):
        raise ValueError('pipeline needs uniquely named phases')
    output.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(payload).hexdigest()
    state = {'spec_sha256': identity, 'started': time.time(), 'phases': []}
    for phase in phases:
        command = phase['command']
        if not command or not all(isinstance(part, str) for part in command):
            raise ValueError('phase commands must be nonempty string arrays')
        record = {'name': phase['name'], 'command': command, 'started': time.time()}
        state['phases'].append(record)
        save(output / 'pipeline.json', state)
        print(json.dumps({'phase_started': phase['name']}), flush=True)
        result = subprocess.run(command, check=False)
        record['finished'] = time.time()
        record['exit_code'] = result.returncode
        missing = [path for path in phase.get('required_outputs', []) if not Path(path).is_file()]
        record['missing_outputs'] = missing
        save(output / 'pipeline.json', state)
        if result.returncode or missing:
            return result.returncode or 1
    state['finished'] = time.time()
    state['complete'] = True
    save(output / 'pipeline.json', state)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(args.spec, args.output))


if __name__ == '__main__':
    main()
