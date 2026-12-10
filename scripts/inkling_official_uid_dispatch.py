"""Preserve frozen official execution while adding a separately audited name fix."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--poll-seconds', type=float, default=10)
    args = parser.parse_args()
    config = json.loads((args.root/'config.json').read_text())
    patch = Path(__file__).with_name('inkling_official_uid_artifacts.py')
    archive = args.root/'execution-patches'/hashlib.sha256(patch.read_bytes()).hexdigest()[:16]
    archive.mkdir(parents=True, exist_ok=True)
    for source in [Path(__file__), patch]:
        destination = archive/source.name
        data = source.read_bytes()
        if destination.exists() and destination.read_bytes() != data:
            raise ValueError('immutable execution patch changed')
        destination.write_bytes(data)
    receipt = dict(format='inkling-artifact-name-execution-patch-v1',
                   files={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [Path(__file__), patch]})
    (archive/'manifest.json').write_text(json.dumps(receipt, indent=2)+'\n')
    sys.path.insert(0, config['code'])
    from scripts import inkling_fixed_tail_chart as chart
    from scripts import inkling_official_dispatch as dispatcher

    original_execute, original_docker = chart.execute, chart.docker

    def execute(config, root, label, command, gpu=None):
        if command[:3] == ['-m', 'kvt_vllm.inkling_official_auxiliary', 'map']:
            # Mutate the same command list so map.done.json records what executed.
            command[:] = ['/runtime/inkling_official_uid_artifacts.py', *command[2:]]
        return original_execute(config, root, label, command, gpu)

    def docker(config, root, command, gpu=None):
        result = original_docker(config, root, command, gpu)
        if command[0] == '/runtime/inkling_official_uid_artifacts.py':
            location = result.index('--entrypoint')
            result[location:location] = ['-v', str(patch)+':/runtime/inkling_official_uid_artifacts.py:ro']
        return result

    chart.execute, chart.docker = execute, docker
    dispatcher.run(args.root, poll_seconds=args.poll_seconds)


if __name__ == '__main__':
    main()
