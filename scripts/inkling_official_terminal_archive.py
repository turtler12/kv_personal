"""Archive completed and partial answer evidence after the owned GPU cutoff.

This CPU-only snapshot never marks an incomplete chunk scored or complete.
Tensor scratch files are excluded; their existing hash receipts are retained.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import subprocess
import time
from collections import Counter
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def evidence_paths(root):
    """Select recorded text evidence, never weights, caches or credentials."""
    root = Path(root)
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if (path.is_file() and path.suffix in {'.json', '.jsonl'}
                and (len(relative.parts) == 1 or relative.parts[0] == 'tasks')):
            yield path


def stable_bytes(path):
    for _ in range(3):
        first = path.read_bytes()
        if first != path.read_bytes():
            continue
        if path.suffix == '.json':
            json.loads(first)
        else:
            for line in first.splitlines():
                if line.strip():
                    json.loads(line)
        return first
    raise ValueError(f'answer evidence changed while snapshotting: {path}')


def snapshot(manifest, output, terminal_path):
    terminal = read(terminal_path)
    if terminal.get('stage') != 'cutoff_complete' or terminal.get('owned_gpu_remaining'):
        raise ValueError('owned GPU cutoff has not completed')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    files, errors, progress = [], [], {}
    for source, expected_config in manifest['root_configs'].items():
        root = Path(source)
        if sha(root / 'config.json') != expected_config:
            raise ValueError('registered official configuration changed')
        counts = Counter()
        for path in evidence_paths(root):
            relative = Path(root.name) / path.relative_to(root)
            target = output / relative
            try:
                data = stable_bytes(path)
            except (OSError, ValueError) as error:
                errors.append(dict(path=str(path), error=repr(error)))
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            files.append(dict(source=str(path), path=str(relative), size=len(data),
                              sha256=hashlib.sha256(data).hexdigest()))
            if path.suffix == '.json' and ('responses' in path.parts or 'choice' in path.parts):
                record = json.loads(data)
                if isinstance(record, dict) and 'status' in record:
                    counts[record['status']] += 1
        progress[str(root)] = dict(raw_answer_status=dict(counts),
                                  archived_chunks=len(list(root.glob('tasks/*/chunks/*/backed-up.json'))))
    terminal_bytes = Path(terminal_path).read_bytes()
    (output / 'gpu-cutoff-terminal.json').write_bytes(terminal_bytes)
    receipt = dict(utc=time.time(), kind='raw-evidence-snapshot-not-a-scored-population',
                   deadline_epoch=manifest['deadline_epoch'], source_progress=progress,
                   gpu_cutoff_sha256=hashlib.sha256(terminal_bytes).hexdigest(),
                   files=files, errors=errors, all_selected_files_copied=not errors)
    save(output / 'snapshot.json', receipt)
    return receipt


def run(manifest_path, output):
    manifest_path, output = Path(manifest_path), Path(output)
    manifest = read(manifest_path)
    expected_manifest = sha(manifest_path)
    if (socket.gethostname() != manifest['hostname']
            or sha('/etc/machine-id') != manifest['machine_id_sha256']):
        raise ValueError('terminal archive belongs to a different host')
    terminal = manifest_path.with_name('terminal-status.json')
    # No GPU calls, container changes, scorer changes or lease writes.
    while time.time() < manifest['deadline_epoch'] + 600:
        if time.time() >= manifest['deadline_epoch'] and terminal.exists():
            status = read(terminal)
            if status.get('stage') == 'cutoff_complete':
                break
        time.sleep(5)
    else:
        raise RuntimeError('no verified GPU cutoff within ten minutes')
    if sha(manifest_path) != expected_manifest or read(terminal)['manifest_sha256'] != expected_manifest:
        raise ValueError('cutoff manifest changed or terminal receipt belongs to another guard')
    snapshot(manifest, output, terminal)
    remote = manifest['remote'].rstrip('/') + '/answer-snapshot'
    for action in ('copy', 'check'):
        subprocess.run([manifest['rclone'], action, str(output), remote,
                        *(['--download', '--one-way'] if action == 'check' else [])],
                       check=True, timeout=900)
    save(output / 'readback-verified.json', dict(utc=time.time(), remote=remote,
         snapshot_sha256=sha(output / 'snapshot.json'), readback_verified=True))
    subprocess.run([manifest['rclone'], 'copyto', str(output / 'readback-verified.json'),
                    remote + '/readback-verified.json'], check=True, timeout=120)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.manifest, args.output)
