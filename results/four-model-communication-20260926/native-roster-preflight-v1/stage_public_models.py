"""Fetch only pinned public model files and verify the existing artifact manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time


BASE = Path('/home/ubuntu/model-mesh-20260926')


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--aliases', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if sha(args.manifest) != args.manifest_sha256:
        raise ValueError('public manifest changed')
    manifest = json.loads(args.manifest.read_text())
    if len(set(args.aliases)) != len(args.aliases) or not set(args.aliases) <= set(manifest['models']):
        raise ValueError('public model aliases changed')
    if not args.output.resolve().is_relative_to(BASE) or args.output.exists():
        raise ValueError('staging output must be new and inside the task root')
    if shutil.disk_usage(BASE).free < 60 << 30:
        raise ValueError('public staging disk reserve unavailable')
    args.output.mkdir()
    with (args.output / 'RUN.json').open('x') as stream:
        json.dump({'pid': os.getpid(), 'started_unix': time.time(),
                   'manifest_sha256': args.manifest_sha256, 'aliases': args.aliases}, stream)
    try:
        from huggingface_hub import snapshot_download

        records = {}
        for alias in args.aliases:
            spec = manifest['models'][alias]
            expected = spec['artifact_manifest']['files']
            snapshot = Path(snapshot_download(
                repo_id=spec['repo'], revision=spec['revision'],
                cache_dir=BASE / 'models', token=False, max_workers=4,
                allow_patterns=[item['path'] for item in expected],
            ))
            if snapshot != Path(spec['path']) or snapshot.name != spec['revision']:
                raise ValueError('public snapshot path differs from manifest')
            verified = []
            for item in expected:
                file = snapshot / item['path']
                if (not file.is_file() or file.stat().st_size != item['bytes']
                        or sha(file) != item['sha256']):
                    raise ValueError(f'public model integrity failure: {alias}/{item["path"]}')
                verified.append(item)
            records[alias] = {'identity': spec['identity'], 'snapshot': str(snapshot),
                              'files': verified, 'bytes': sum(x['bytes'] for x in verified)}
        with (args.output / 'DONE.json').open('x') as stream:
            json.dump({'completed_unix': time.time(), 'models': records,
                       'manifest_sha256': args.manifest_sha256, 'public_download_only': True,
                       'gpu_initialized': False, 'quality_certified': False}, stream, indent=2)
            stream.write('\n')
    except BaseException as error:
        with (args.output / 'FAILED.json').open('x') as stream:
            json.dump({'unix': time.time(), 'type': type(error).__name__, 'error': str(error)}, stream)
        raise


if __name__ == '__main__':
    main()
