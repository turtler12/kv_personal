"""Reproduce/audit a pilot manifest from its frozen curated pools, entirely offline.

  python -m scripts.inkling_pilot_manifest compose --pools merged_pools.json \
      --n 64 --seed 42 --output replay.json --expect-sha EXPECTED_MANIFEST_SHA
  python -m scripts.inkling_pilot_manifest audit --manifest replay.json \
      --pools merged_pools.json --verify-sources

This replays exact curated records and provenance through the quality harness's
deterministic selection; it does not claim to replay the one-time normalization
of the original public source files. Preserve merged_pools.json alongside the
manifest and the source files identified by its provenance. Full question,
context/history, options, gold/reference and scoring metadata remain in these
local artifacts; none of the raw benchmark data needs committing to git.

--verify-sources hashes original files and tokenizer bytes at recorded paths.
--source-root optionally relocates the common original input folder to another
folder; references outside that root (e.g. the historical RULER archive) still
need their recorded paths. Code-hash drift is reported separately from data
identity, never silently made part of the recorded experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.inkling_quality import freeze_manifest, input_payload, validate_manifest


def file_sha(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def validate_pools(bundle):
    pools, provenance = bundle['pools'], bundle['provenance']
    if not pools or set(pools) != set(provenance['evals']):
        raise ValueError('pool names must match frozen evaluation provenance')
    for name, items in pools.items():
        spec = provenance['evals'][name]['spec']
        if spec['id'] != name or spec['mode'] != 'generate':
            raise ValueError(f'{name}: requires its frozen generation protocol')
        if not items or len({item['id'] for item in items}) != len(items):
            raise ValueError(f'{name}: empty pool or duplicate item IDs')
        for item in items:
            for field in ('id', 'doc', 'context', 'question', 'gold'):
                if not isinstance(item.get(field), str):
                    raise ValueError(f'{name}: item needs full string {field}')
            if not isinstance(item.get('options'), list) or not all(isinstance(v, str) for v in item['options']):
                raise ValueError(f'{name}: options must be a string list')
            if not isinstance(item.get('meta'), dict) or not isinstance(item.get('history'), list):
                raise ValueError(f'{name}: metadata and recoverable history required')
            # Validate frozen prompt rendering and safe inference field separation too.
            public = input_payload({**item, 'input_sha256': ''}, spec)
            if set(public['meta']) - {'rendered'} or 'gold' in public:
                raise ValueError('input contract leaked scorer metadata')


def compose(bundle, n, seed):
    validate_pools(bundle)
    if n > sum(map(len, bundle['pools'].values())):
        raise ValueError('requested n exceeds available frozen items')
    result = freeze_manifest(bundle['pools'], n, seed, bundle['provenance'])
    validate_manifest(result)
    return result


def source_records(provenance):
    records = []
    for name, info in provenance['evals'].items():
        if not info.get('sources'):
            raise ValueError(f'{name}: no original source provenance')
        for source in info['sources']:
            path = source.get('local_path', source.get('path'))
            sha = source.get('sha256')
            if not isinstance(path, str) or not isinstance(sha, str) or len(sha) != 64:
                raise ValueError(f'{name}: source needs local path and SHA256')
            records.append((name, path, sha))
    tokenizer = provenance.get('tokenizer_context_count')
    if tokenizer:
        records.append(('tokenizer_context_count', tokenizer['path'], tokenizer['sha256']))
    return records


def audit(manifest, bundle=None, *, verify_sources=False, source_root=None):
    validate_manifest(manifest)
    if bundle is not None:
        replay = compose(bundle, manifest['requested_n'], manifest['seed'])
        if replay != manifest:
            raise ValueError('manifest differs from exact frozen-pool replay (including provenance)')
    checked = {}
    if verify_sources:
        for name, recorded, expected in source_records(manifest['provenance']):
            path = Path(recorded)
            if source_root:
                original, replacement = source_root
                try:
                    path = replacement / path.relative_to(original)
                except ValueError:
                    pass
            if path in checked and checked[path] != expected:
                raise ValueError(f'inconsistent source hashes for {path}')
            if path not in checked and file_sha(path) != expected:
                raise ValueError(f'{name}: source hash mismatch at {path}')
            checked[path] = expected
    counts = {}
    for item in manifest['items']:
        counts[item['eval_id']] = counts.get(item['eval_id'], 0) + 1
    recorded_code = manifest['provenance'].get('quality_harness_sha256')
    current_code = file_sha(Path(__file__).with_name('inkling_quality.py'))
    return dict(manifest_sha256=manifest['manifest_sha256'], n=manifest['n'], seed=manifest['seed'],
                counts=counts, exact_pool_replay=bundle is not None, source_files_verified=len(checked),
                quality_harness_sha256_recorded=recorded_code,
                quality_harness_sha256_current=current_code,
                quality_harness_code_matches=recorded_code == current_code if recorded_code else None,
                scope='frozen curated-pool composition; not raw-source normalization replay')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('compose')
    build.add_argument('--pools', type=Path, required=True)
    build.add_argument('--n', type=int, required=True)
    build.add_argument('--seed', type=int, default=42)
    build.add_argument('--output', type=Path, required=True)
    build.add_argument('--expect-sha')
    check = commands.add_parser('audit')
    check.add_argument('--manifest', type=Path, required=True)
    check.add_argument('--pools', type=Path)
    check.add_argument('--verify-sources', action='store_true')
    check.add_argument('--source-root', nargs=2, type=Path, metavar=('ORIGINAL', 'REPLACEMENT'))
    args = parser.parse_args()
    bundle = json.loads(args.pools.read_text()) if args.pools else None
    if args.command == 'compose':
        manifest = compose(bundle, args.n, args.seed)
        if args.expect_sha and manifest['manifest_sha256'] != args.expect_sha:
            raise ValueError('reproduced manifest does not have the expected SHA256')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
        report = audit(manifest, bundle)
    else:
        report = audit(json.loads(args.manifest.read_text()), bundle, verify_sources=args.verify_sources,
                       source_root=args.source_root)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
