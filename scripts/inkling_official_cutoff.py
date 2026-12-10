"""Stop only explicitly registered experiment GPU containers at a fixed cutoff."""
from __future__ import annotations

import argparse
import collections
import fcntl
import hashlib
import json
import socket
import subprocess
import time
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def owned_gpu(container, manifest):
    labels = container.get('Config', {}).get('Labels') or {}
    matched = any(labels.get(item['key']) == item['value'] for item in manifest['selectors'])
    requests = container.get('HostConfig', {}).get('DeviceRequests') or []
    gpu = any('gpu' in capability for request in requests
              for capability in request.get('Capabilities', []))
    return matched and gpu and container.get('Image') == manifest['image_sha256']


def inventory():
    ids = subprocess.check_output(['sudo', '-n', 'docker', 'ps', '-q'], text=True).split()
    if not ids:
        return []
    return json.loads(subprocess.check_output(['sudo', '-n', 'docker', 'inspect', *ids], text=True))


def brief(container):
    return dict(id=container['Id'], name=container['Name'], image=container['Image'],
                labels=container['Config'].get('Labels'),
                device_requests=container['HostConfig'].get('DeviceRequests'),
                init_pid=container['State']['Pid'], created=container['Created'])


def validate_host(manifest):
    if (socket.gethostname() != manifest['hostname']
            or sha('/etc/machine-id') != manifest['machine_id_sha256']):
        raise ValueError('cutoff manifest belongs to a different host')
    for root, expected in manifest['root_configs'].items():
        if sha(Path(root)/'config.json') != expected:
            raise ValueError('registered official run configuration changed')


def expire_own_leases(manifest):
    receipts = []
    for root, expected in manifest['root_configs'].items():
        config = read(Path(root)/'config.json')
        path = Path(config['official_gpu_lease'])
        if not path.exists():
            continue
        lease = read(path)
        if (lease.get('owner') != 'floor_timing'
                or lease.get('scope') != 'inkling-official-batch8'
                or lease.get('config_sha256') != expected):
            receipts.append(dict(path=str(path), action='left_foreign_lease_untouched'))
            continue
        previous = sha(path)
        lease['expires_at'] = min(lease['expires_at'], manifest['deadline_epoch'])
        lease['cutoff_guard'] = 'official-host-cutoff-v1'
        save(path, lease)
        receipts.append(dict(path=str(path), previous_sha256=previous, current_sha256=sha(path)))
    return receipts


def run(path, inspect_only=False):
    path = Path(path)
    manifest = read(path)
    manifest_sha, source_sha = sha(path), sha(__file__)
    validate_host(manifest)
    initial = inventory()
    observation = dict(utc=time.time(), manifest_sha256=sha(path),
                       guard_source_sha256=sha(__file__),
                       matched_gpu=[brief(c) for c in initial if owned_gpu(c, manifest)],
                       excluded=[brief(c) for c in initial if not owned_gpu(c, manifest)])
    save(path.with_name('scope-inspection.json'), observation)
    if inspect_only:
        print(json.dumps(observation))
        return
    with path.with_name('guard.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(path.with_name('guard-ready.json'), dict(**observation, pid=__import__('os').getpid(),
                                                   deadline_epoch=manifest['deadline_epoch']))
        while time.time() < manifest['deadline_epoch']:
            time.sleep(max(0, min(30, manifest['deadline_epoch']-time.time())))
        if sha(path) != manifest_sha or sha(__file__) != source_sha:
            raise ValueError('immutable cutoff manifest or guard source changed')
        validate_host(manifest)
        terminal = dict(stage='cutoff_started', utc=time.time(), deadline_epoch=manifest['deadline_epoch'],
                        manifest_sha256=sha(path), source_sha256=sha(__file__),
                        policy='Exact labels + exact image + explicit GPU device requests; CPU finalizers preserved')
        save(path.with_name('terminal-status.json'), terminal)
        terminal['leases'] = expire_own_leases(manifest)
        stopped = []
        for item in inventory():
            if not owned_gpu(item, manifest):
                continue
            # Recheck immutable container ID and complete launch identity immediately before stopping it.
            result = subprocess.run(['sudo', '-n', 'docker', 'inspect', item['Id']],
                                    capture_output=True, text=True)
            if result.returncode:
                stopped.append(dict(id=item['Id'], status='already_removed_or_inspect_failed',
                                    stderr=result.stderr))
                continue
            now = json.loads(result.stdout)[0]
            if now['Id'] != item['Id'] or not owned_gpu(now, manifest):
                raise ValueError('container identity changed before cutoff')
            result = subprocess.run(['sudo', '-n', 'docker', 'stop', '-t', '5', item['Id']],
                                    capture_output=True, text=True, timeout=30)
            stopped.append(dict(**brief(now), returncode=result.returncode, stderr=result.stderr))
        remaining = inventory()
        terminal.update(stage='cutoff_complete', ended=time.time(), stopped=stopped,
                        owned_gpu_remaining=[brief(c) for c in remaining if owned_gpu(c, manifest)],
                        preserved_containers=[brief(c) for c in remaining if not owned_gpu(c, manifest)])
        if terminal['owned_gpu_remaining']:
            terminal['stage'] = 'cutoff_incomplete_requires_audit'
        terminal['answer_progress'] = {}
        for root in manifest['root_configs']:
            root = Path(root)
            counts = collections.Counter()
            for response in root.glob('tasks/*/chunks/*/responses/mapped/*.json'):
                try:
                    counts[read(response).get('status', 'missing_status')] += 1
                except (OSError, ValueError):
                    counts['temporarily_unreadable'] += 1
            terminal['answer_progress'][str(root)] = dict(
                generated_response_status=dict(counts),
                archived_chunks=len(list(root.glob('tasks/*/chunks/*/backed-up.json'))),
                scored_rows_present=sum(len(p.read_text().splitlines()) for p in
                                        root.glob('tasks/*/chunks/*/scored/questions-and-answers.jsonl')))
        save(path.with_name('terminal-status.json'), terminal)
        # Existing CPU scorers and read-back jobs are deliberately allowed to finish.
        for action in ['copy', 'check']:
            subprocess.run([manifest['rclone'], action, str(path.parent), manifest['remote'],
                            '--exclude', '*.log', '--exclude', '*.lock',
                            *(['--download', '--one-way'] if action == 'check' else [])],
                           check=True, timeout=180)
        save(path.with_name('terminal-readback.json'), dict(utc=time.time(),
             terminal_sha256=sha(path.with_name('terminal-status.json')), remote=manifest['remote']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--inspect-only', action='store_true')
    args = parser.parse_args()
    run(args.manifest, args.inspect_only)
