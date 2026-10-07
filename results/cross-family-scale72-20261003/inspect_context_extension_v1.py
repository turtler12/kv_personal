"""Read aggregate extension progress without exporting cases, tensors or logs."""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import time
from typing import Any

HERE = Path(__file__).resolve().parent


def remote_snapshot() -> dict[str, Any]:
    import hashlib
    import os
    import subprocess

    root = Path('/home/ubuntu/cross-family-scale72-20261003')
    output = root / 'context-extension-v1'
    if hashlib.sha256(Path('/etc/machine-id').read_bytes()).hexdigest() != (
            '02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251'):
        raise RuntimeError('wrong machine')
    result: dict[str, Any] = {'campaign': output.name, 'time': time.time(),
                              'output_exists': output.is_dir()}
    status = output / 'supervisor.json'
    if status.is_file():
        value = json.loads(status.read_bytes())
        result['supervisor'] = {key: value.get(key) for key in
            ('status', 'pid', 'worker_pid', 'started', 'finished', 'stage', 'stage_started',
             'source_manifest_sha256', 'lock_inode', 'error_type', 'error_sha256')}
        for key in ('pid', 'worker_pid'):
            pid = value.get(key)
            result[key + '_present'] = type(pid) is int and Path(f'/proc/{pid}').is_dir()
    result['artifacts'] = {}
    for name in ['DONE.json', 'FAILED.json', *(f'{stage}/DONE.json' for stage in
                 ('prepare', 'smoke', 'measured', 'audit'))]:
        path = output / name
        if path.is_file():
            result['artifacts'][name] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                        'bytes': path.stat().st_size}
    result['rows'] = {}
    for stage in ('smoke', 'measured'):
        path = output / stage / 'rows.jsonl'
        if path.is_file():
            with path.open('rb') as stream:
                count = sum(1 for line in stream if line.endswith(b'\n'))
            result['rows'][stage] = {'complete_lines': count, 'bytes': path.stat().st_size}
    result['gpu_compute'] = subprocess.run(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True).stdout
    result['inspector_pid'] = os.getpid()
    return result


def main() -> None:
    from deploy_expanded_facts_fresh_final_v1 import ssh_transport
    script = ('import json,time\nfrom pathlib import Path\nfrom typing import Any\n'
              + inspect.getsource(remote_snapshot)
              + '\nprint(json.dumps(remote_snapshot(),allow_nan=False))\n')
    value = ssh_transport(script, 90)
    destination = HERE / 'remote-evidence/snapshots'
    destination.mkdir(exist_ok=True)
    path = destination / f'context-extension-v1-status-{time.time_ns()}.json'
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps(value, indent=2))


if __name__ == '__main__':
    main()
